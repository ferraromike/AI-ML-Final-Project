"""AI Referee Studio Web App: Broadcast VAR Play Review, Instant Calibration & Live Model Fine-Tuner."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import json
import logging
import socket
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ai_ref.constants import (
    ANNOTATED_DIR,
    CLASS_HEX_COLORS,
    CLASS_NAMES,
    DEFAULT_WHISTLE_SENSITIVITY,
    MAX_WHISTLE_SENSITIVITY,
    MIN_WHISTLE_SENSITIVITY,
    PROJECT_ROOT,
    RAW_DIR,
    TEST_DIR,
    TUBES_DIR,
    WEIGHTS_DIR,
    ensure_data_directories,
    list_available_checkpoints,
)
from ai_ref.data.preprocess import (
    add_labeled_clip_for_tuning,
    generate_synthetic_demo_tubes,
    get_tubes_dataset_stats,
    prepare_base_tuning_dataset,
)
from ai_ref.inference.referee import AIRefereeEngine, select_default_checkpoint
from ai_ref.profiles import configure_runtime_environment, get_hardware_profile, is_running_in_colab
from ai_ref.scrapers.unified_builder import ensure_demo_test_clip
from ai_ref.training.trainer import train_ai_referee

logger = logging.getLogger("ai_ref.ui")

_ENGINE_CACHE: Dict[str, AIRefereeEngine] = {}
_ENGINE_LOCK = threading.Lock()

_UPLOAD_DIR = Path(tempfile.gettempdir()) / "ai_ref_studio_uploads"
_UPLOAD_CACHE: OrderedDict[str, Tuple[Path, str]] = OrderedDict()
_UPLOAD_LOCK = threading.Lock()

_CKPT_META_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

_EVAL_PROGRESS_LOCK = threading.Lock()
_EVAL_PROGRESS: OrderedDict[str, Dict[str, Any]] = OrderedDict()

_TUNE_LOCK = threading.Lock()
_TUNE_STATE: Dict[str, Any] = {
    "running": False,
    "message": "Idle — ready to fine-tune.",
    "current_epoch": 0,
    "total_epochs": 0,
    "history": [],
    "last_result": None,
    "saved_name": None,
    "error": None,
    "elapsed_sec": 0.0,
}

_BASE_DATA_LOCK = threading.Lock()
_BASE_DATA_STATE: Dict[str, Any] = {
    "running": False,
    "progress": 0.0,
    "message": "Ready to expand real NBA base dataset.",
    "error": None,
    "last_result": None,
}

_BG_SERVER_LOCK = threading.Lock()
_BG_SERVER_INFO: Optional[Dict[str, Any]] = None


def _get_or_store_uploaded_clip(filename: str, body: bytes) -> Tuple[str, Path, str]:
    """Persist up to 8 recent uploaded clips by content hash so re-renders & tuning need zero re-uploads."""
    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    clean_label = Path(filename or "clip.mp4").name
    suffix = Path(clean_label).suffix.lower() or ".mp4"
    if suffix not in (".mp4", ".mov", ".webm", ".avi", ".mkv"):
        suffix = ".mp4"
    digest = hashlib.blake2b(body, digest_size=12).hexdigest()
    with _UPLOAD_LOCK:
        cached_item = _UPLOAD_CACHE.get(digest)
        if cached_item is not None and cached_item[0].exists() and cached_item[0].stat().st_size == len(body):
            _UPLOAD_CACHE.move_to_end(digest)
            return digest, cached_item[0], clean_label
        dest = _UPLOAD_DIR / f"clip_{digest}{suffix}"
        dest.write_bytes(body)
        _UPLOAD_CACHE[digest] = (dest, clean_label)
        while len(_UPLOAD_CACHE) > 8:
            _, (old_p, _) = _UPLOAD_CACHE.popitem(last=False)
            old_p.unlink(missing_ok=True)
        return digest, dest, clean_label


def _resolve_cached_upload(clip_id: str) -> Optional[Tuple[Path, str]]:
    cid = (clip_id or "").strip()
    if not cid:
        return None
    with _UPLOAD_LOCK:
        item = _UPLOAD_CACHE.get(cid)
        if item is not None and item[0].exists():
            _UPLOAD_CACHE.move_to_end(cid)
            return item
    for cand in _UPLOAD_DIR.glob(f"clip_{cid}.*"):
        if cand.is_file():
            return cand, cand.name
    return None


def _discover_sample_clips() -> Dict[str, Dict[str, Any]]:
    """Discover ready-to-play basketball clips in `data/test/`, project root, and `data/raw/`."""
    samples: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def _register(path: Path, category: str, pretty_prefix: str = "") -> None:
        if not path.is_file() or path.stat().st_size < 10_240:
            return
        key = hashlib.blake2b(str(path.resolve()).encode("utf-8"), digest_size=8).hexdigest()
        stem = path.stem
        pretty = stem.replace("_approved_1280x720", "").replace("_", " ")
        if len(pretty) > 34:
            pretty = pretty[:32] + "…"
        label = f"{pretty_prefix}{pretty}" if pretty_prefix else pretty
        samples[key] = {
            "key": key,
            "filename": path.name,
            "label": label,
            "category": category,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "path": path.resolve(),
            "url": f"/samples/{key}",
        }

    root_demo = PROJECT_ROOT / "off_foul_cavsheat.mp4"
    if root_demo.exists():
        _register(root_demo, "Featured", "★ ")

    if TEST_DIR.exists():
        for ext in ("*.mp4", "*.mov", "*.webm"):
            for f in sorted(TEST_DIR.glob(ext)):
                _register(f, "Held-Out Test")

    if len(samples) < 8 and RAW_DIR.exists():
        cls_tags = {"offensive_foul": "Off Foul • ", "defensive_foul": "Def Foul • ", "no_foul": "No Foul • "}
        for cls_name in ("offensive_foul", "defensive_foul", "no_foul"):
            cls_dir = RAW_DIR / cls_name
            if cls_dir.exists():
                for f in sorted(cls_dir.glob("*.mp4"))[:2]:
                    _register(f, cls_name, cls_tags.get(cls_name, ""))

    return samples


def _set_eval_progress(job_id: str, progress: float, message: str, running: bool = True) -> None:
    if not job_id:
        return
    with _EVAL_PROGRESS_LOCK:
        entry = _EVAL_PROGRESS.get(job_id)
        t0 = entry["t0"] if entry is not None else time.perf_counter()
        _EVAL_PROGRESS[job_id] = {
            "job_id": job_id,
            "running": running,
            "progress": round(float(max(0.0, min(1.0, progress))), 3),
            "message": message,
            "t0": t0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        while len(_EVAL_PROGRESS) > 24:
            _EVAL_PROGRESS.popitem(last=False)


def _get_eval_progress(job_id: str) -> Dict[str, Any]:
    with _EVAL_PROGRESS_LOCK:
        entry = _EVAL_PROGRESS.get(job_id)
        if entry is None:
            return {"job_id": job_id, "running": False, "progress": 0.0, "message": "Waiting...", "elapsed_sec": 0.0}
        out = dict(entry)
        if out["running"]:
            out["elapsed_sec"] = round(time.perf_counter() - out["t0"], 2)
        out.pop("t0", None)
        return out


def _find_available_port(host: str, preferred_port: int, max_tries: int = 15) -> int:
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    for offset in range(max_tries):
        cand = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((bind_host, cand))
                return cand
            except OSError:
                continue
    return preferred_port


def _checkpoint_choices(default_checkpoint: Optional[str] = None) -> List[str]:
    names = ["auto"] + [p.name for p in list_available_checkpoints()]
    if default_checkpoint and default_checkpoint not in names:
        names.insert(1, default_checkpoint)
    return list(dict.fromkeys(names))


def _inspect_checkpoint_summaries() -> List[Dict[str, Any]]:
    """Return lightweight metadata summaries for all `.pt` checkpoints in `weights/` (cached by mtime)."""
    summaries: List[Dict[str, Any]] = []
    for p in list_available_checkpoints():
        try:
            st = p.stat()
            cache_k = (str(p), int(st.st_size), int(st.st_mtime_ns))
            if cache_k not in _CKPT_META_CACHE:
                info: Dict[str, Any] = {
                    "name": p.name,
                    "size_mb": round(st.st_size / (1024 * 1024), 1),
                    "backbone_arch": "swin3d_s",
                    "temperature": 1.0,
                    "val_acc": None,
                    "val_macro_f1": None,
                    "epochs": None,
                }
                try:
                    ckpt = torch.load(p, map_location="cpu", weights_only=False)
                    if isinstance(ckpt, dict):
                        info["backbone_arch"] = str(ckpt.get("backbone_arch") or "swin3d_s")
                        info["temperature"] = round(float(ckpt.get("temperature", 1.0)), 3)
                        meta = ckpt.get("metadata") or {}
                        bm = meta.get("best_metrics") or {}
                        if "val_acc" in bm:
                            info["val_acc"] = round(float(bm["val_acc"]), 4)
                        if "val_macro_f1" in bm:
                            info["val_macro_f1"] = round(float(bm["val_macro_f1"]), 4)
                        if "epochs_completed" in meta:
                            info["epochs"] = int(meta["epochs_completed"])
                    del ckpt
                except Exception:
                    pass
                _CKPT_META_CACHE[cache_k] = info
            summaries.append(_CKPT_META_CACHE[cache_k])
        except OSError:
            continue
    return summaries


def _get_cached_engine(
    profile_name: str,
    detector_mode: str = "basketball_yolo11s",
    checkpoint_choice: Optional[str] = None,
) -> AIRefereeEngine:
    ckpt_str = (checkpoint_choice or "auto").strip()
    key = f"{profile_name}::{detector_mode}::{ckpt_str}"
    with _ENGINE_LOCK:
        if key not in _ENGINE_CACHE:
            prof = get_hardware_profile(profile_name, detector_mode=detector_mode)
            configure_runtime_environment(prof)
            ckpt_arg: Optional[Path | str] = None if ckpt_str in ("", "auto") else ckpt_str
            _ENGINE_CACHE[key] = AIRefereeEngine(profile=prof, checkpoint_path=ckpt_arg)
        return _ENGINE_CACHE[key]


def _invalidate_engine_cache() -> None:
    with _ENGINE_LOCK:
        _ENGINE_CACHE.clear()
    _CKPT_META_CACHE.clear()


def _format_ruling_markdown(ruling_dict: Dict[str, Any]) -> str:
    cls_id = int(ruling_dict["predicted_class_id"])
    color = CLASS_HEX_COLORS.get(cls_id, "#41d250")
    ckpt_note = (
        f"Active Weights: <b>{ruling_dict.get('checkpoint_name')}</b> "
        f"({ruling_dict.get('backbone_arch', 'swin3d_s').upper()} &bull; Detector: {ruling_dict.get('detector_used')})"
        if ruling_dict.get("checkpoint_loaded")
        else f"Pretrained Baseline ({ruling_dict.get('backbone_arch', 'swin3d_s').upper()} — train on Colab or Tab 2 for tuned foul weights)"
    )
    probs = ruling_dict.get("probabilities", {})
    p_no = float(probs.get("no_foul", 0.0)) * 100.0
    p_def = float(probs.get("defensive_foul", 0.0)) * 100.0
    p_off = float(probs.get("offensive_foul", 0.0)) * 100.0
    v_attn = ruling_dict.get("view_attention_weights") or []
    attn_str = (
        f" &bull; VARS View Attn: <b>[{' / '.join(f'{w * 100:.0f}%' for w in v_attn)}]</b>"
        if len(v_attn) > 1
        else ""
    )

    return (
        f"<div style='padding:16px 20px;border-radius:14px;border-left:6px solid {color};"
        f"background:linear-gradient(135deg,#121827 0%,#0d121d 100%);border-top:1px solid #232f48;"
        f"border-right:1px solid #232f48;border-bottom:1px solid #232f48;color:#f2f4f8;font-family:system-ui,sans-serif;'>"
        f"<div style='font-size:11px;text-transform:uppercase;letter-spacing:0.10em;color:#93a3bc;font-weight:700;'>"
        f"Official VAR Ball-Box Ruling &bull; {ruling_dict['profile_used'].upper()} ({ruling_dict['device_used']})"
        f"</div>"
        f"<div style='font-size:23px;font-weight:800;color:{color};margin:6px 0;letter-spacing:-0.01em;'>"
        f"{ruling_dict['predicted_display_call']} ({ruling_dict['confidence'] * 100:.1f}%)"
        f"</div>"
        f"<div style='font-size:13px;color:#5eead4;margin-bottom:6px;'>"
        f"Single Ball Watch Box: <b>{ruling_dict.get('ball_box_side', 0)}px</b> &nbsp;|&nbsp; "
        f"<span style='color:#fcd34d;'>Players Inside Box @ Whistle: <b>{ruling_dict.get('bodies_in_ball_box', 0)}</b></span>"
        f"{attn_str}"
        f"</div>"
        f"<div style='font-size:13px;color:#d6deeb;margin-bottom:8px;'>"
        f"No Foul: <b>{p_no:.1f}%</b> &bull; Defensive Foul: <b>{p_def:.1f}%</b> &bull; Offensive Foul: <b>{p_off:.1f}%</b>"
        f"</div>"
        f"<div style='font-size:12px;color:#b2bfd4;'>"
        f"Whistle Peak @ <b>{ruling_dict['whistle_timestamp_sec']:.2f}s</b> "
        f"(Frame {ruling_dict['whistle_frame_idx']}) &bull; "
        f"In-Box Contact: <b>{ruling_dict['peak_contact_score']:.2f}</b> &bull; "
        f"Ball Lock: <b>{ruling_dict['ball_detection_rate'] * 100:.0f}%</b> &bull; "
        f"Latency: <b>{ruling_dict['latency_sec']:.2f}s</b><br/>"
        f"<span style='font-size:11px;color:#8291aa;'>{ckpt_note}</span>"
        f"</div></div>"
    )


def build_gradio_interface(default_checkpoint: Optional[str] = None) -> Any:
    """Build the 2-Tab Gradio `Blocks` application (used when `--share` or `--gradio` is requested)."""
    import gradio as gr

    samples = list(_discover_sample_clips().values())
    sample_paths = [[str(s["path"])] for s in samples[:6]]

    def _run_gradio_eval(
        video_file: Any,
        ckpt_choice: str,
        profile_choice: str,
        detector_choice: str,
        start_s: float,
        end_s: float,
        sensitivity: float,
        cb_bias: float,
        temp_val: float,
        box_scale: float,
        ball_box_on: bool,
        spot_on: bool,
        hud_on: bool,
        speed_val: float,
    ) -> Tuple[Optional[str], str, Dict[str, float], Dict[str, Any]]:
        if isinstance(video_file, dict):
            video_file = video_file.get("name") or video_file.get("video") or video_file.get("path")
        if not video_file:
            return None, "Please upload or select a basketball video clip first.", {}, {}

        engine = _get_cached_engine(profile_choice, detector_choice, ckpt_choice or default_checkpoint)
        out_name = f"ui_{Path(video_file).stem}_{uuid.uuid4().hex[:6]}_ai_ref.mp4"
        out_path = ANNOTATED_DIR / out_name
        t_override = float(temp_val) if float(temp_val) > 0.05 else None
        ruling = engine.evaluate_video(
            video_path=video_file,
            render_annotated=True,
            output_video_path=out_path,
            foul_sensitivity=float(sensitivity),
            charge_block_bias=float(cb_bias),
            temperature_override=t_override,
            start_sec=float(start_s or 0.0),
            end_sec=float(end_s or 0.0),
            ball_box_scale=float(box_scale),
            show_ball_box=bool(ball_box_on),
            show_ball_spotlight=bool(spot_on),
            show_hud=bool(hud_on),
            playback_speed=float(speed_val),
        )
        r_dict = ruling.to_dict()
        probs_pretty = {
            "No Foul (Legal Guarding)": r_dict["probabilities"]["no_foul"],
            "Defensive On-Ball Foul": r_dict["probabilities"]["defensive_foul"],
            "Offensive On-Ball Foul": r_dict["probabilities"]["offensive_foul"],
        }
        return r_dict["annotated_video_path"], _format_ruling_markdown(r_dict), probs_pretty, r_dict

    def _gradio_add_sample(
        video_file: Any,
        cls_choice: str,
        start_s: float,
        end_s: float,
        box_scale: float,
        foul_f: float,
        nofoul_f: float,
    ) -> str:
        if isinstance(video_file, dict):
            video_file = video_file.get("name") or video_file.get("video") or video_file.get("path")
        if not video_file:
            return "Upload a video clip in the player first before adding it to the tuning set."
        cls_map = {"0: No Foul": 0, "1: Defensive Foul": 1, "2: Offensive Foul": 2}
        engine = _get_cached_engine("auto", "basketball_yolo11s", default_checkpoint)
        s_val, e_val, bs_val = float(start_s or 0.0), float(end_s or 0.0), float(box_scale)
        cached_tr = engine.get_cached_tracking(video_file, s_val, e_val, bs_val)
        cached_tt = engine.get_cached_track_and_peak_tube(video_file, s_val, e_val, bs_val)
        f_idx = int(round(foul_f)) if (foul_f is not None and int(round(foul_f)) >= 0) else None
        nf_idx = int(round(nofoul_f)) if (nofoul_f is not None and int(round(nofoul_f)) >= 0) else None
        res = add_labeled_clip_for_tuning(
            video_path=video_file,
            class_id=cls_map.get(cls_choice, 0),
            profile=engine.profile,
            start_sec=s_val,
            end_sec=e_val,
            ball_box_scale=bs_val,
            foul_frame_idx=f_idx,
            no_foul_frame_idx=nf_idx,
            shared_tracker=engine.tracker,
            cached_tracking=cached_tr,
            cached_track_and_tube=cached_tt,
        )
        st_cnt = res.get("saved_tubes", 1)
        n_saved = int(st_cnt) if isinstance(st_cnt, int) else len(st_cnt)
        return (
            f"Saved `{res['play_id']}` ({res['class_name']}, +{n_saved} tubes; "
            f"whistle frame={res.get('foul_frame_idx')}). Dataset now has {res['stats']['total_tubes']} tubes: {res['stats']['by_class']}"
        )

    def _gradio_tune(
        init_mode: str,
        arch_choice: str,
        bmode_choice: str,
        ep: int,
        lr_val: float,
        gamma_val: float,
        drop_val: float,
        save_name: str,
    ) -> Tuple[Dict[str, Any], Any]:
        stats = get_tubes_dataset_stats(TUBES_DIR)
        if stats["total_tubes"] < 3:
            generate_synthetic_demo_tubes(num_samples_per_class=8, output_dir=TUBES_DIR)

        prof = get_hardware_profile("auto", backbone_arch=arch_choice)
        configure_runtime_environment(prof)
        init_ckpt = select_default_checkpoint(prof) if init_mode.startswith("Warm") else None
        clean_name = Path(save_name.strip() or "tuned_ai_ref.pt").name
        if not clean_name.endswith(".pt"):
            clean_name += ".pt"
        dest_ckpt = WEIGHTS_DIR / clean_name

        out = train_ai_referee(
            profile=prof,
            tubes_dir=TUBES_DIR,
            checkpoint_path=dest_ckpt,
            local_lite_path=None,
            init_from_checkpoint=init_ckpt,
            epochs=int(ep),
            learning_rate=float(lr_val),
            backbone_arch=arch_choice,
            backbone_mode=bmode_choice,
            focal_gamma=float(gamma_val),
            dropout=float(drop_val),
        )
        _invalidate_engine_cache()
        return out["best_metrics"], gr.update(choices=_checkpoint_choices(), value=clean_name)

    with gr.Blocks(title="AI Referee Studio — VAR & Model Tuner") as demo:
        gr.Markdown(
            "# AI Referee Studio: Single Ball-Box VAR Officiating & Model Tuner\n"
            "Powered by **`Basketball-YOLO11s`** + **`Swin3D-S` (49.8M)** + **`YOLOv11-Pose`** + **VARS Multi-View Attention**."
        )
        with gr.Tabs():
            with gr.TabItem("1. Live Play Review & VAR Desk"):
                with gr.Row():
                    with gr.Column(scale=5):
                        video_in = gr.Video(label="Basketball Video Clip")
                        if sample_paths:
                            gr.Examples(examples=sample_paths, inputs=[video_in], label="Built-In Sample Plays")
                        run_btn = gr.Button("⚡ Review Play with AI Referee", variant="primary")
                        with gr.Row():
                            ckpt_dd = gr.Dropdown(
                                choices=_checkpoint_choices(default_checkpoint),
                                value=default_checkpoint or "auto",
                                label="Model Checkpoint (.pt)",
                            )
                            prof_dd = gr.Dropdown(["auto", "local-lite", "colab-t4"], value="auto", label="Profile")
                            det_dd = gr.Dropdown(
                                ["basketball_yolo11s", "yolo11n"],
                                value="basketball_yolo11s",
                                label="Ball Detector",
                            )
                        with gr.Row():
                            start_num = gr.Number(value=0.0, label="Trim Start (sec)")
                            end_num = gr.Number(value=0.0, label="Trim End (sec, 0=full)")
                            speed_dd = gr.Dropdown(
                                choices=[("1.0x Normal", 1.0), ("0.5x Slow-Mo Replay", 0.5)],
                                value=1.0,
                                label="Export Speed",
                            )
                        sens_sl = gr.Slider(
                            MIN_WHISTLE_SENSITIVITY,
                            MAX_WHISTLE_SENSITIVITY,
                            value=DEFAULT_WHISTLE_SENSITIVITY,
                            step=0.01,
                            label="Whistle Sensitivity",
                        )
                        bias_sl = gr.Slider(-0.35, 0.35, value=0.0, step=0.05, label="Charge <-> Block Balance (-Def / +Off)")
                        temp_sl = gr.Slider(0.0, 2.50, value=0.0, step=0.10, label="Temperature Override (0 = Calibrated)")
                        box_scale_sl = gr.Slider(0.70, 1.40, value=1.00, step=0.05, label="Ball Box Size Multiplier")
                        with gr.Row():
                            ball_box_cb = gr.Checkbox(True, label="Show Ball Box")
                            spot_cb = gr.Checkbox(True, label="Ball Spotlight & Trail")
                            hud_cb = gr.Checkbox(True, label="Scoreboard HUD")

                        with gr.Accordion("Teach Referee: Add Clip & Whistle Timing to Tuning Dataset", open=False):
                            lbl_dd = gr.Dropdown(
                                ["0: No Foul", "1: Defensive Foul", "2: Offensive Foul"],
                                value="1: Defensive Foul",
                                label="True On-Ball Ruling",
                            )
                            with gr.Row():
                                foul_f_num = gr.Number(value=-1, precision=0, label="Foul / Whistle Frame (-1 = auto)")
                                nofoul_f_num = gr.Number(value=-1, precision=0, label="No-Foul Window Frame (-1 = none)")
                            add_btn = gr.Button("Save Clip to Tuning Set")
                            add_msg = gr.Markdown()

                    with gr.Column(scale=6):
                        banner_html = gr.HTML()
                        video_out = gr.Video(label="Annotated Single Ball-Box Broadcast HUD")
                        probs_label = gr.Label(num_top_classes=3, label="3-Class Referee Probabilities")
                        with gr.Accordion("Raw Frame & Ball Telemetry JSON", open=False):
                            telemetry_json = gr.JSON(label="Telemetry")

            with gr.TabItem("2. Model Studio & Fine-Tuner"):
                gr.Markdown(
                    "Fine-tune the AI Referee on tubes in `data/tubes/` and hot-reload the `.pt` checkpoint into Tab 1."
                )
                with gr.Row():
                    init_dd = gr.Dropdown(
                        ["Warm-Start from Current Checkpoint", "Fresh Pretrained Backbone"],
                        value="Warm-Start from Current Checkpoint",
                        label="Initialization",
                    )
                    arch_dd = gr.Dropdown(["swin3d_s", "r2plus1d_18"], value="swin3d_s", label="Video Backbone")
                    bmode_dd = gr.Dropdown(
                        ["frozen_cached", "partial_finetune", "full_finetune"],
                        value="frozen_cached",
                        label="Tuning Scope ('frozen_cached' runs in seconds locally!)",
                    )
                with gr.Row():
                    ep_sl = gr.Slider(1, 30, value=14, step=1, label="Epochs")
                    lr_num = gr.Number(value=0.00028, label="Learning Rate")
                    gamma_sl = gr.Slider(0.5, 3.0, value=1.35, step=0.05, label="Focal Loss Gamma")
                    drop_sl = gr.Slider(0.10, 0.60, value=0.40, step=0.05, label="Head Dropout")
                save_txt = gr.Textbox(value="tuned_ai_ref.pt", label="Output Checkpoint Filename (in weights/)")
                tune_btn = gr.Button("🚀 Start Model Fine-Tuning", variant="primary")
                tune_json = gr.JSON(label="Best Validation Metrics & Confusion Matrix")

        run_btn.click(
            fn=_run_gradio_eval,
            inputs=[
                video_in,
                ckpt_dd,
                prof_dd,
                det_dd,
                start_num,
                end_num,
                sens_sl,
                bias_sl,
                temp_sl,
                box_scale_sl,
                ball_box_cb,
                spot_cb,
                hud_cb,
                speed_dd,
            ],
            outputs=[video_out, banner_html, probs_label, telemetry_json],
        )
        add_btn.click(
            fn=_gradio_add_sample,
            inputs=[video_in, lbl_dd, start_num, end_num, box_scale_sl, foul_f_num, nofoul_f_num],
            outputs=[add_msg],
        )
        tune_btn.click(
            fn=_gradio_tune,
            inputs=[init_dd, arch_dd, bmode_dd, ep_sl, lr_num, gamma_sl, drop_sl, save_txt],
            outputs=[tune_json, ckpt_dd],
        )

    return demo


_LOCAL_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AI Referee Studio — Official VAR Play Review &amp; Model Tuner</title>
<style>
  :root {
    --bg: #070a10;
    --bg-grad: radial-gradient(1100px 540px at 12% -8%, rgba(37,99,235,0.16), transparent 60%),
               radial-gradient(900px 460px at 88% -12%, rgba(245,158,11,0.11), transparent 55%),
               #070a10;
    --panel: rgba(16, 22, 35, 0.92);
    --panel-alt: #131b2c;
    --surface: #0b101b;
    --border: #23304a;
    --border-hi: #364b74;
    --accent: #3b82f6;
    --accent-hi: #2563eb;
    --cyan: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    background: var(--bg-grad);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    margin: 0;
    padding: 0 0 36px 0;
    min-height: 100vh;
    line-height: 1.45;
  }
  .topbar {
    position: sticky; top: 0; z-index: 40;
    backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    background: rgba(7, 10, 16, 0.84);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
  }
  .topbar-inner {
    max-width: 1400px; margin: 0 auto;
    display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-logo {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, #f97316 0%, #ef4444 55%, #2563eb 100%);
    display: flex; align-items: center; justify-content: center;
    font-weight: 900; font-size: 15px; color: #fff;
    box-shadow: 0 4px 16px rgba(239, 68, 68, 0.28);
  }
  .brand-title { font-size: 18px; font-weight: 800; letter-spacing: -0.02em; margin: 0; display:flex; align-items:center; gap:8px; }
  .var-tag {
    font-size: 10px; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase;
    padding: 2px 7px; border-radius: 5px; background: rgba(56,189,248,0.14); color: var(--cyan); border: 1px solid rgba(56,189,248,0.3);
  }
  .brand-sub { font-size: 12px; color: var(--muted); margin-top: 1px; }

  .top-right { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .nav-tabs {
    display: flex; background: var(--surface); padding: 4px; border-radius: 10px; border: 1px solid var(--border); gap: 4px;
  }
  .tab-btn {
    background: transparent; color: var(--muted); border: none; padding: 7px 15px;
    border-radius: 7px; cursor: pointer; font-weight: 700; font-size: 13px; transition: all 0.16s ease;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { background: var(--accent); color: #fff; box-shadow: 0 2px 10px rgba(59,130,246,0.35); }
  .status-pill {
    display: flex; align-items: center; gap: 7px;
    background: #10192b; border: 1px solid #263a5e; color: #cbd5e1;
    padding: 6px 13px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }
  .dot-live { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }

  .wrap { max-width: 1400px; margin: 20px auto 0 auto; padding: 0 24px; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .studio-grid { display: grid; grid-template-columns: 410px 1fr; gap: 20px; align-items: start; }
  @media (max-width: 1040px) { .studio-grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px 18px; box-shadow: 0 10px 28px rgba(0,0,0,0.28);
  }
  .card + .card { margin-top: 14px; }
  .card-hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 10px;
  }
  .sec-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.09em;
    color: #7dd3fc; font-weight: 800; margin: 0;
  }
  .badge-mini {
    font-size: 11px; color: var(--muted); background: var(--surface);
    padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border);
  }

  /* Dropzone & Sample Chips */
  .dropzone {
    border: 1.5px dashed #35496e; border-radius: 11px; background: rgba(11, 16, 27, 0.75);
    padding: 14px 12px; text-align: center; cursor: pointer; transition: all 0.16s ease;
    position: relative;
  }
  .dropzone:hover, .dropzone.dragover { border-color: var(--cyan); background: rgba(56, 189, 248, 0.07); }
  .dropzone input[type=file] {
    position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%; height: 100%;
  }
  .dz-title { font-size: 13px; font-weight: 700; color: #e2e8f0; }
  .dz-sub { font-size: 11.5px; color: var(--muted); margin-top: 3px; }
  .active-clip-bar {
    display: none; align-items: center; justify-content: space-between; gap: 8px;
    margin-top: 9px; padding: 7px 10px; border-radius: 8px;
    background: rgba(37, 99, 235, 0.14); border: 1px solid rgba(59, 130, 246, 0.35);
    font-size: 12px; color: #bfdbfe;
  }
  .active-clip-bar.show { display: flex; }
  .clip-name-trunc { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 700; }

  .samples-wrap { margin-top: 10px; }
  .samples-lbl { font-size: 11px; color: var(--muted); font-weight: 600; margin-bottom: 6px; display:flex; justify-content:space-between; align-items:center; }
  .sample-chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    background: #131c2e; color: #cbd5e1; border: 1px solid #293856;
    padding: 5px 10px; border-radius: 7px; font-size: 11.5px; font-weight: 600;
    cursor: pointer; transition: all 0.14s ease;
  }
  .chip:hover { border-color: var(--cyan); color: #fff; background: #192640; }
  .chip.selected { background: rgba(59,130,246,0.24); border-color: var(--accent); color: #fff; }

  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
  label {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: #cbd5e1; margin-top: 9px; margin-bottom: 4px; font-weight: 600;
  }
  .val-pill { font-family: var(--mono); font-size: 11.5px; color: var(--cyan); font-weight: 700; }
  input[type=number], input[type=text], select {
    width: 100%; background: var(--surface); color: #f8fafc;
    border: 1px solid #2d3c59; border-radius: 8px; padding: 7px 9px; font-size: 12.5px;
    outline: none; transition: border-color 0.15s;
  }
  input[type=number]:focus, input[type=text]:focus, select:focus { border-color: var(--cyan); }
  input[type=range] { width: 100%; accent-color: var(--accent); margin: 3px 0; cursor: pointer; }

  .trim-helpers { display: flex; gap: 6px; margin-top: 6px; }
  .mini-btn {
    flex: 1; background: #151f33; color: #93c5fd; border: 1px solid #283a5e;
    border-radius: 6px; padding: 4px 7px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .mini-btn:hover { background: #1d2b47; color: #fff; }

  .btn-primary {
    width: 100%; padding: 12px 16px;
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 55%, #0284c7 100%);
    color: #fff; font-weight: 800; font-size: 14px; letter-spacing: 0.01em;
    border: 1px solid rgba(96, 165, 250, 0.35); border-radius: 10px;
    cursor: pointer; box-shadow: 0 6px 20px rgba(37, 99, 235, 0.32);
    transition: transform 0.12s ease, box-shadow 0.15s ease, opacity 0.15s;
    display: flex; align-items: center; justify-content: center; gap: 8px;
  }
  .btn-primary:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 8px 24px rgba(37,99,235,0.45); }
  .btn-primary:disabled { opacity: 0.55; cursor: wait; }

  .btn-secondary {
    width: 100%; padding: 9px 12px; background: #172238; color: #dbeafe;
    border: 1px solid #2e436e; border-radius: 9px; font-weight: 700; font-size: 12.5px;
    cursor: pointer; transition: all 0.14s;
  }
  .btn-secondary:hover:not(:disabled) { background: #1f2e4d; border-color: #4b6cb7; color: #fff; }
  .btn-rerender {
    display: none; margin-top: 10px; background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(245, 158, 11, 0.5); color: #fde68a;
  }
  .btn-rerender.show { display: block; }

  .toggle-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .tpill {
    display: flex; align-items: center; gap: 6px; background: var(--surface);
    border: 1px solid var(--border); padding: 5px 10px; border-radius: 8px;
    font-size: 12px; color: #cbd5e1; cursor: pointer; user-select: none; font-weight: 600;
  }
  .tpill input { margin: 0; accent-color: var(--accent); }

  /* Progress Stepper */
  .progress-card {
    display: none; margin-bottom: 14px; padding: 14px 16px; border-radius: 12px;
    background: linear-gradient(135deg, #111b30 0%, #0d1322 100%);
    border: 1px solid #2b4470;
  }
  .progress-card.show { display: block; }
  .prog-top { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; font-weight: 700; color: #e2e8f0; }
  .prog-track { height: 7px; background: #090d16; border-radius: 999px; overflow: hidden; margin: 9px 0; border: 1px solid #1e293b; }
  .prog-fill {
    height: 100%; width: 8%; border-radius: 999px;
    background: linear-gradient(90deg, #3b82f6, #38bdf8, #22c55e);
    transition: width 0.28s ease;
  }
  .prog-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; font-size: 11px; color: var(--muted); }
  .pstep { padding: 4px 7px; border-radius: 6px; background: rgba(11,16,27,0.7); border: 1px solid #1e293b; text-align: center; font-weight: 600; }
  .pstep.active { border-color: var(--cyan); color: #e0f2fe; background: rgba(56,189,248,0.12); }
  .pstep.done { border-color: rgba(34,197,94,0.4); color: #86efac; }

  /* Hero Ruling Banner & Live 3-Class Meters */
  .ruling-hero {
    border-radius: 14px; padding: 18px 20px;
    background: linear-gradient(135deg, #12192b 0%, #0c111d 100%);
    border: 1px solid var(--border); border-left: 6px solid #3b82f6;
    transition: border-color 0.2s ease;
  }
  .hero-eyebrow {
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.09em; color: var(--muted); font-weight: 700;
  }
  .live-cal-tag {
    display: none; font-size: 10.5px; padding: 2px 8px; border-radius: 999px;
    background: rgba(245,158,11,0.16); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4);
  }
  .live-cal-tag.show { display: inline-block; }
  .hero-main { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin: 6px 0 12px 0; }
  .hero-call { font-size: 24px; font-weight: 900; letter-spacing: -0.02em; }
  .hero-conf { font-family: var(--mono); font-size: 18px; font-weight: 800; padding: 3px 11px; border-radius: 8px; background: rgba(255,255,255,0.06); }

  .prob-bars { display: grid; gap: 8px; margin-top: 8px; }
  .pbar-row { display: grid; grid-template-columns: 168px 1fr 56px; align-items: center; gap: 10px; font-size: 12.5px; }
  @media (max-width: 600px) { .pbar-row { grid-template-columns: 120px 1fr 48px; } }
  .pbar-lbl { font-weight: 700; color: #cbd5e1; }
  .pbar-track { height: 10px; background: #090d16; border-radius: 999px; overflow: hidden; border: 1px solid #1f2a40; }
  .pbar-fill { height: 100%; border-radius: 999px; transition: width 0.18s ease; }
  .pbar-pct { font-family: var(--mono); font-size: 12px; font-weight: 700; text-align: right; }

  .vars-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,0.06); font-size: 11.5px; color: var(--muted); align-items: center; }
  .vpill { background: #0b101b; border: 1px solid #24324d; padding: 3px 9px; border-radius: 6px; color: #bae6fd; font-family: var(--mono); font-size: 11px; }

  /* Broadcast Video Stage */
  .stage-bar {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-bottom: 10px;
  }
  .view-modes { display: flex; background: var(--surface); padding: 3px; border-radius: 8px; border: 1px solid var(--border); gap: 3px; }
  .vm-btn {
    background: transparent; color: var(--muted); border: none; padding: 5px 11px;
    border-radius: 6px; font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .vm-btn.active { background: #1e2d4a; color: #fff; }

  .video-grid { display: grid; grid-template-columns: 1fr; gap: 10px; }
  .video-grid.dual { grid-template-columns: 1fr 1fr; }
  @media (max-width: 780px) { .video-grid.dual { grid-template-columns: 1fr; } }
  .vid-box { position: relative; background: #000; border-radius: 11px; overflow: hidden; border: 1px solid #263450; min-height: 240px; display:flex; align-items:center; justify-content:center; }
  .vid-tag {
    position: absolute; top: 9px; right: 9px; z-index: 5;
    background: rgba(7,10,16,0.78); border: 1px solid rgba(255,255,255,0.15);
    color: #e2e8f0; padding: 3px 8px; border-radius: 6px; font-size: 10.5px; font-weight: 700; pointer-events: none;
  }
  video { width: 100%; max-height: 520px; display: block; background: #000; }
  .empty-stage { padding: 48px 20px; text-align: center; color: var(--muted); font-size: 13.5px; }

  /* Transport & Whistle Bar */
  .transport-bar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    margin-top: 10px; padding: 9px 11px; border-radius: 10px; background: var(--surface); border: 1px solid var(--border);
  }
  .t-group { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .t-btn {
    background: #151f33; color: #e2e8f0; border: 1px solid #2a3b5c;
    padding: 5px 10px; border-radius: 7px; font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .t-btn:hover { background: #1f2e4c; border-color: var(--cyan); }
  .t-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .t-btn.whistle-btn {
    background: rgba(239, 68, 68, 0.18); border-color: rgba(239, 68, 68, 0.55); color: #fecaca;
  }
  .t-btn.whistle-btn:hover { background: rgba(239, 68, 68, 0.32); color: #fff; }
  .time-readout { font-family: var(--mono); font-size: 11.5px; color: #93c5fd; padding: 0 6px; }

  /* Frame-by-Frame Scrubber & Whistle / No-Foul Pinning Bar */
  .frame-scrub-bar {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(11, 16, 27, 0.96));
    border: 1px solid #2b3f66;
  }
  .fs-hdr {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    margin-bottom: 6px;
  }
  .fs-title { font-size: 11.5px; font-weight: 700; color: #dbeafe; display: flex; align-items: center; gap: 8px; }
  .fs-readout {
    font-family: var(--mono); font-size: 11.5px; font-weight: 800; color: var(--cyan);
    background: #0b101b; border: 1px solid #243554; padding: 2px 8px; border-radius: 6px;
  }
  .pin-btn-foul {
    background: rgba(244, 63, 94, 0.16); color: #fecdd3; border: 1px solid rgba(244, 63, 94, 0.52);
    padding: 5px 10px; border-radius: 7px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    transition: all 0.14s ease;
  }
  .pin-btn-foul:hover { background: rgba(244, 63, 94, 0.32); color: #fff; }
  .pin-btn-nofoul {
    background: rgba(34, 197, 94, 0.15); color: #bbf7d0; border: 1px solid rgba(34, 197, 94, 0.50);
    padding: 5px 10px; border-radius: 7px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    transition: all 0.14s ease;
  }
  .pin-btn-nofoul:hover { background: rgba(34, 197, 94, 0.30); color: #fff; }
  .pin-chips-wrap { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 7px; }
  .pin-chip {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 9px; border-radius: 7px;
    font-size: 11px; font-family: var(--mono); font-weight: 700;
  }
  .pin-chip-foul { background: rgba(244, 63, 94, 0.16); border: 1px solid rgba(244, 63, 94, 0.45); color: #fda4af; }
  .pin-chip-nofoul { background: rgba(34, 197, 94, 0.15); border: 1px solid rgba(34, 197, 94, 0.45); color: #86efac; }
  .pin-chip-muted { background: var(--surface); border: 1px solid var(--border); color: var(--muted); font-family: inherit; font-weight: 600; }
  .pin-act {
    background: transparent; border: none; color: inherit; cursor: pointer; font-weight: 800; padding: 0 3px; opacity: 0.85;
  }
  .pin-act:hover { opacity: 1; color: #fff; }

  /* Interactive Contact Timeline */
  .timeline-wrap { margin-top: 12px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .tl-hdr { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: var(--muted); margin-bottom: 6px; flex-wrap: wrap; gap: 8px; }
  .tl-legend { display: flex; gap: 12px; align-items: center; }
  .leg-item { display: flex; align-items: center; gap: 5px; }
  .leg-swatch { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }
  canvas#timelineCanvas { width: 100%; height: 86px; display: block; cursor: crosshair; border-radius: 6px; }

  /* KPI Grid & History */
  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 14px; }
  @media (max-width: 720px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi-tile { background: var(--panel); border: 1px solid var(--border); border-radius: 11px; padding: 11px 13px; }
  .kpi-lbl { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); font-weight: 700; }
  .kpi-val { font-family: var(--mono); font-size: 19px; font-weight: 800; color: #f8fafc; margin-top: 3px; }
  .kpi-sub { font-size: 11px; color: #64748b; margin-top: 1px; }

  details.telem-drawer {
    margin-top: 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 11px 15px;
  }
  details.telem-drawer summary { cursor: pointer; font-size: 12px; font-weight: 700; color: #93c5fd; user-select: none; }
  pre.code-box {
    background: var(--surface); padding: 12px; border-radius: 8px; border: 1px solid #1e293b;
    overflow: auto; font-family: var(--mono); font-size: 11.5px; color: #cbd5e1; max-height: 260px; margin: 10px 0 0 0;
  }

  /* Tab 2: Model Studio Charts & Confusion Matrix */
  .dist-bar { display: flex; height: 11px; border-radius: 999px; overflow: hidden; background: var(--surface); border: 1px solid var(--border); margin: 10px 0; }
  .charts-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
  @media (max-width: 780px) { .charts-row { grid-template-columns: 1fr; } }
  .chart-box { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .chart-title { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px; }
  canvas.train-canvas { width: 100%; height: 165px; display: block; }

  .cm-table { width: 100%; border-collapse: separate; border-spacing: 5px; margin-top: 8px; font-size: 12px; }
  .cm-table th { color: var(--muted); font-size: 11px; font-weight: 700; padding: 4px; text-align: center; }
  .cm-cell {
    border-radius: 8px; padding: 10px 6px; text-align: center; font-family: var(--mono);
    font-weight: 800; border: 1px solid rgba(255,255,255,0.07);
  }
  .ckpt-list { display: grid; gap: 7px; margin-top: 8px; }
  .ckpt-item {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 8px 11px; border-radius: 9px; background: var(--surface); border: 1px solid var(--border); font-size: 12px;
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-logo">VAR</div>
      <div>
        <h1 class="brand-title">AI Referee Studio <span class="var-tag">VAR Co-Pilot v2</span></h1>
        <div class="brand-sub">Human-in-the-Loop VAR Assist &bull; Basketball-YOLO11s &bull; Swin3D-S &bull; YOLOv11-Pose &bull; VARS Multi-View</div>
      </div>
    </div>
    <div class="top-right">
      <nav class="nav-tabs">
        <button class="tab-btn active" id="tabBtnReview" onclick="switchTab('review')">1. Live Play Review &amp; VAR Desk</button>
        <button class="tab-btn" id="tabBtnTune" onclick="switchTab('tune')">2. Model Studio &amp; Fine-Tuner</button>
      </nav>
      <div class="status-pill"><span class="dot-live"></span><span id="statusPill">Connecting...</span></div>
    </div>
  </div>
</header>

<main class="wrap">
  <!-- ================= TAB 1: REVIEW PLAY & VAR DESK ================= -->
  <section id="tab-review" class="tab-pane active">
    <div class="studio-grid">
      <!-- LEFT CONTROL RAIL -->
      <div>
        <form id="refForm">
          <div class="card">
            <div class="card-hdr">
              <h2 class="sec-title">1. Play Source &amp; Trim</h2>
              <span class="badge-mini" id="clipDurBadge">No clip loaded</span>
            </div>

            <div class="dropzone" id="dropZone">
              <input type="file" id="videoFile" accept="video/*" />
              <div class="dz-title">Drop Basketball Video Here or Click to Browse</div>
              <div class="dz-sub">Supports .mp4, .mov, .webm broadcast or replay clips</div>
            </div>

            <div class="active-clip-bar" id="activeClipBar">
              <span class="clip-name-trunc" id="activeClipName">clip.mp4</span>
              <span id="activeClipMeta" style="font-family:var(--mono);font-size:11px;white-space:nowrap;"></span>
            </div>

            <div class="samples-wrap">
              <div class="samples-lbl">
                <span>Quick-Load Sample Plays:</span>
                <button type="button" class="mini-btn" style="flex:0;white-space:nowrap;padding:2px 8px;" onclick="fetchNbaDemoClip()" id="fetchDemoBtn">+ Fetch NBA Clip</button>
              </div>
              <div class="sample-chips" id="sampleChips">
                <span style="font-size:11.5px;color:var(--muted);">Scanning local clips...</span>
              </div>
            </div>

            <div class="row2" style="margin-top:8px;">
              <div>
                <label>Start Trim (s)</label>
                <input type="number" id="startSec" value="0" min="0" step="0.25" />
              </div>
              <div>
                <label>End Trim (0 = full)</label>
                <input type="number" id="endSec" value="0" min="0" step="0.25" />
              </div>
            </div>
            <div class="trim-helpers">
              <button type="button" class="mini-btn" onclick="setTrimFromPlayer('start')">Set Start = Playhead</button>
              <button type="button" class="mini-btn" onclick="setTrimFromPlayer('end')">Set End = Playhead</button>
              <button type="button" class="mini-btn" style="flex:0.55;" onclick="resetTrim()">Full</button>
            </div>

            <div style="margin-top:14px;">
              <button type="submit" class="btn-primary" id="submitBtn">
                <span>&#9889; Review Play with AI Referee</span>
              </button>
            </div>
          </div>

          <div class="card">
            <div class="card-hdr">
              <h2 class="sec-title">2. Live Decision Calibration</h2>
              <button type="button" class="mini-btn" style="flex:0;padding:2px 8px;" onclick="resetCalibration()">Reset</button>
            </div>
            <div style="font-size:11.5px;color:var(--muted);margin-bottom:6px;">
              Sliders recalibrate the ruling &amp; 3-class probabilities <b>instantly in real time</b>.
            </div>

            <label>Whistle Sensitivity <span class="val-pill" id="sVal">0.65</span></label>
            <input type="range" id="sensitivity" min="0.25" max="0.95" step="0.01" value="0.65" oninput="onLiveCalibrationInput()" />

            <label>Charge &harr; Block Balance (-Def / +Off) <span class="val-pill" id="bVal">0.00</span></label>
            <input type="range" id="cbBias" min="-0.35" max="0.35" step="0.01" value="0.00" oninput="onLiveCalibrationInput()" />

            <label>Temperature Override (0 = Calibrated) <span class="val-pill" id="tVal">0.00</span></label>
            <input type="range" id="tempOvr" min="0.00" max="2.50" step="0.05" value="0.00" oninput="onLiveCalibrationInput()" />

            <button type="button" class="btn-secondary btn-rerender" id="rerenderBtn" onclick="triggerEvaluation(true)">
              &#8635; Apply Calibration &amp; Re-Render HUD Video (Cached)
            </button>
          </div>

          <div class="card">
            <div class="card-hdr">
              <h2 class="sec-title">3. Model, Ball Box &amp; Overlays</h2>
            </div>
            <label>Active Checkpoint (.pt)</label>
            <select id="ckptSelect"><option value="auto">auto (Best Available)</option></select>

            <div class="row2">
              <div>
                <label>Hardware Profile</label>
                <select id="profile">
                  <option value="auto" selected>auto</option>
                  <option value="local-lite">local-lite (112px Fast)</option>
                  <option value="colab-t4">colab-t4 (224px TTA)</option>
                </select>
              </div>
              <div>
                <label>Ball Detector</label>
                <select id="detector">
                  <option value="basketball_yolo11s" selected>Basketball-YOLO11s</option>
                  <option value="yolo11n">YOLOv11n (Lite)</option>
                </select>
              </div>
            </div>

            <div class="row2">
              <div>
                <label>Ball Box Scale <span class="val-pill" id="bbVal">1.00x</span></label>
                <input type="range" id="ballBoxScale" min="0.70" max="1.40" step="0.05" value="1.00"
                       oninput="document.getElementById('bbVal').innerText=Number(this.value).toFixed(2)+'x'" />
              </div>
              <div>
                <label>Export Speed</label>
                <select id="playSpeed">
                  <option value="1.0" selected>1.0x Broadcast</option>
                  <option value="0.5">0.5x Slow-Mo MP4</option>
                </select>
              </div>
            </div>

            <div class="toggle-pills">
              <label class="tpill"><input type="checkbox" id="ballBoxOn" checked /> Single Ball Box</label>
              <label class="tpill"><input type="checkbox" id="spotOn" checked /> Spotlight &amp; Trail</label>
              <label class="tpill"><input type="checkbox" id="hudOn" checked /> Scoreboard HUD</label>
            </div>
          </div>
        </form>

        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">4. Teach Referee &amp; Whistle Timing</h2>
          </div>
          <div style="font-size:11.5px;color:var(--muted);margin-bottom:8px;">
            Use the <b>Frame-by-Frame Slider</b> under the video to pin the exact frame where a foul <b>DID</b> or <b>DID NOT</b> occur so fine-tuning learns accurate whistle timing.
          </div>
          <div class="row2" style="margin-bottom:8px;">
            <button type="button" class="pin-btn-foul" onclick="pinFoulAtPlayhead()">&#128308; Pin Foul Frame Here</button>
            <button type="button" class="pin-btn-nofoul" onclick="pinNoFoulAtPlayhead()">&#128994; Pin No-Foul Frame</button>
          </div>
          <div class="pin-chips-wrap" id="pinChipsCard" style="margin-bottom:8px;">
            <span class="pin-chip pin-chip-muted">No whistle/non-foul frames pinned yet (uses peak contact if unpinned)</span>
          </div>
          <label class="tpill" id="autoNegWhistleRow" style="display:none;margin-bottom:8px;font-size:11.5px;border-color:rgba(245,158,11,0.45);color:#fde68a;">
            <input type="checkbox" id="autoNegWhistleCb" checked />
            <span id="autoNegWhistleLbl">Also mark AI's mistimed whistle as No-Foul</span>
          </label>
          <div class="row2">
            <select id="trueLabel" onchange="renderPinChips()">
              <option value="0">0: No Foul (Legal)</option>
              <option value="1" selected>1: Defensive Foul</option>
              <option value="2">2: Offensive Foul</option>
            </select>
            <button type="button" class="btn-secondary" onclick="addClipToTuning()">+ Save to Tuning Set</button>
          </div>
          <div id="teachMsg" style="font-size:12px;color:#7dd3fc;margin-top:8px;"></div>
        </div>
      </div>

      <!-- RIGHT BROADCAST VAR DESK -->
      <div>
        <!-- Live Multi-Stage Evaluation Progress -->
        <div class="progress-card" id="progressCard">
          <div class="prog-top">
            <span id="progMsg">Initializing AI Referee pipeline...</span>
            <span id="progElapsed" style="font-family:var(--mono);color:var(--cyan);">0.0s</span>
          </div>
          <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
          <div class="prog-steps">
            <div class="pstep" id="pstep1">1. Ball-Box Lock</div>
            <div class="pstep" id="pstep2">2. 16-D Pose Crop</div>
            <div class="pstep" id="pstep3">3. Swin3D-S VARS</div>
            <div class="pstep" id="pstep4">4. H.264 VAR HUD</div>
          </div>
        </div>

        <!-- Official Ruling Hero Card -->
        <div class="ruling-hero" id="rulingHero">
          <div class="hero-eyebrow">
            <span id="heroMeta">AI Referee VAR Desk &bull; Ready for Play Review</span>
            <span class="live-cal-tag" id="liveCalTag">Live Recalibrated Preview</span>
          </div>
          <div class="hero-main">
            <div class="hero-call" id="heroCall" style="color:#93c5fd;">Select or Drop a Basketball Clip to Begin</div>
            <div class="hero-conf" id="heroConf">--%</div>
          </div>
          <div class="prob-bars">
            <div class="pbar-row">
              <span class="pbar-lbl">No Foul (Legal)</span>
              <div class="pbar-track"><div class="pbar-fill" id="barNo" style="width:0%;background:var(--green);"></div></div>
              <span class="pbar-pct" id="pctNo">0.0%</span>
            </div>
            <div class="pbar-row">
              <span class="pbar-lbl">Defensive On-Ball Foul</span>
              <div class="pbar-track"><div class="pbar-fill" id="barDef" style="width:0%;background:var(--red);"></div></div>
              <span class="pbar-pct" id="pctDef">0.0%</span>
            </div>
            <div class="pbar-row">
              <span class="pbar-lbl">Offensive On-Ball Foul</span>
              <div class="pbar-track"><div class="pbar-fill" id="barOff" style="width:0%;background:var(--amber);"></div></div>
              <span class="pbar-pct" id="pctOff">0.0%</span>
            </div>
          </div>
          <div class="vars-pills" id="heroFooter">
            <span>Renders <b>ONLY ONE</b> clean Kalman-smoothed bounding box around the basketball &mdash; zero cluttered player boxes.</span>
          </div>
        </div>

        <!-- Video Stage & Pro Replay Transport -->
        <div class="card" style="margin-top:14px;">
          <div class="stage-bar">
            <div class="view-modes">
              <button type="button" class="vm-btn active" id="vmHud" onclick="setViewMode('hud')">AI Referee HUD</button>
              <button type="button" class="vm-btn" id="vmDual" onclick="setViewMode('dual')">Side-by-Side Sync</button>
              <button type="button" class="vm-btn" id="vmSrc" onclick="setViewMode('src')">Original Source</button>
            </div>
            <div style="display:flex;gap:8px;align-items:center;">
              <a id="downloadLink" href="#" download style="display:none;text-decoration:none;" class="t-btn">&#11015; Download HUD MP4</a>
            </div>
          </div>

          <div class="video-grid" id="videoGrid">
            <div class="vid-box" id="hudVidBox">
              <span class="vid-tag" id="hudVidTag" style="display:none;">AI REFEREE BALL-BOX HUD</span>
              <div class="empty-stage" id="emptyStage">
                Click one of the <b>Quick-Load Sample Plays</b> on the left or drop any basketball clip, then press <b>Review Play with AI Referee</b>.
              </div>
              <video id="outVideo" controls playsinline preload="metadata" style="display:none;"></video>
            </div>
            <div class="vid-box" id="srcVidBox" style="display:none;">
              <span class="vid-tag">ORIGINAL BROADCAST</span>
              <video id="srcVideo" controls playsinline preload="metadata" muted></video>
            </div>
          </div>

          <div class="transport-bar" id="transportBar" style="display:none;">
            <div class="t-group">
              <button type="button" class="t-btn whistle-btn" id="jumpWhistleBtn" onclick="jumpToWhistle()">&#127919; Whistle @ 0.00s</button>
              <button type="button" class="t-btn" onclick="stepFrames(-5)" title="Back 5 frames">&laquo; -5f</button>
              <button type="button" class="t-btn" onclick="stepFrames(-1)" title="Back 1 frame">&lsaquo; -1f</button>
              <button type="button" class="t-btn" onclick="togglePlayPause()" id="playPauseBtn">&#9654; / &#10074;&#10074;</button>
              <button type="button" class="t-btn" onclick="stepFrames(1)" title="Forward 1 frame">+1f &rsaquo;</button>
              <button type="button" class="t-btn" onclick="stepFrames(5)" title="Forward 5 frames">+5f &raquo;</button>
              <span class="time-readout" id="timeReadout">0.00s / 0.00s</span>
            </div>
            <div class="t-group">
              <span style="font-size:11px;color:var(--muted);font-weight:700;">Live Rate:</span>
              <button type="button" class="t-btn rate-btn" onclick="setPlaybackRate(0.25, this)">0.25x</button>
              <button type="button" class="t-btn rate-btn" onclick="setPlaybackRate(0.5, this)">0.5x</button>
              <button type="button" class="t-btn rate-btn" onclick="setPlaybackRate(0.75, this)">0.75x</button>
              <button type="button" class="t-btn rate-btn active" onclick="setPlaybackRate(1.0, this)">1.0x</button>
            </div>
          </div>

          <!-- Frame-by-Frame Slider for Whistle & No-Foul Fine-Tuning -->
          <div class="frame-scrub-bar" id="frameScrubberBar" style="display:none;">
            <div class="fs-hdr">
              <div class="fs-title">
                <span>Frame-by-Frame Whistle &amp; No-Foul Scrubber</span>
                <span class="fs-readout" id="frameSliderReadout">Frame 0 / 0 (0.00s)</span>
              </div>
              <div class="t-group">
                <button type="button" class="t-btn" style="padding:4px 8px;font-size:11px;" onclick="stepFrames(-1)">&lsaquo; -1f</button>
                <button type="button" class="t-btn" style="padding:4px 8px;font-size:11px;" onclick="stepFrames(1)">+1f &rsaquo;</button>
                <button type="button" class="pin-btn-foul" onclick="pinFoulAtPlayhead()">&#128308; Mark Foul Here</button>
                <button type="button" class="pin-btn-nofoul" onclick="pinNoFoulAtPlayhead()">&#128994; Mark No-Foul Here</button>
              </div>
            </div>
            <input type="range" id="frameSlider" min="0" max="150" step="1" value="0" oninput="onFrameSliderScrub(this.value)" />
            <div class="pin-chips-wrap" id="pinChipsStage"></div>
          </div>

          <!-- Interactive Contact & Kinematics Timeline -->
          <div class="timeline-wrap" id="timelineWrap" style="display:none;">
            <div class="tl-hdr">
              <span style="font-weight:700;color:#cbd5e1;">In-Box Contact, Neural Whistle &amp; Role Velocity Timeline (click or drag to scrub)</span>
              <div class="tl-legend">
                <span class="leg-item"><span class="leg-swatch" style="background:#38bdf8;"></span>In-Box Contact</span>
                <span class="leg-item"><span class="leg-swatch" style="background:#c084fc;"></span>Whistle Likelihood</span>
                <span class="leg-item"><span class="leg-swatch" style="background:#f59e0b;"></span>Offense Speed</span>
                <span class="leg-item"><span class="leg-swatch" style="background:#ef4444;"></span>Whistle / Foul Pin</span>
                <span class="leg-item"><span class="leg-swatch" style="background:#22c55e;"></span>No-Foul Pin</span>
              </div>
            </div>
            <canvas id="timelineCanvas" width="900" height="86"></canvas>
          </div>
        </div>

        <!-- 4 KPI Telemetry Tiles -->
        <div class="kpi-grid">
          <div class="kpi-tile">
            <div class="kpi-lbl">Whistle Timestamp</div>
            <div class="kpi-val" id="kpiWhistle">--</div>
            <div class="kpi-sub" id="kpiWhistleSub">Peak collision frame</div>
          </div>
          <div class="kpi-tile">
            <div class="kpi-lbl">Peak In-Box Contact</div>
            <div class="kpi-val" id="kpiContact">--</div>
            <div class="kpi-sub" id="kpiBodies">Players inside Ball Box</div>
          </div>
          <div class="kpi-tile">
            <div class="kpi-lbl">Basketball Lock Rate</div>
            <div class="kpi-val" id="kpiLock">--</div>
            <div class="kpi-sub" id="kpiBoxSide">RTS Kalman + Occlusion Bridge</div>
          </div>
          <div class="kpi-tile">
            <div class="kpi-lbl">Evaluation Latency</div>
            <div class="kpi-val" id="kpiLatency">--</div>
            <div class="kpi-sub" id="kpiWindows">VARS multi-window views</div>
          </div>
        </div>

        <!-- Recent Session Reviews -->
        <div class="card" id="historyCard" style="display:none;margin-top:14px;">
          <div class="card-hdr" style="margin-bottom:6px;">
            <h2 class="sec-title">Recent Session Reviews</h2>
            <span class="badge-mini" id="historyCount">0 plays</span>
          </div>
          <div class="sample-chips" id="historyChips"></div>
        </div>

        <!-- Collapsible Raw JSON Drawer -->
        <details class="telem-drawer" id="telemDrawer" style="display:none;">
          <summary>Inspect Raw Referee Ruling &amp; 16-D Kinematic Telemetry JSON</summary>
          <pre class="code-box" id="jsonOut"></pre>
        </details>
      </div>
    </div>
  </section>

  <!-- ================= TAB 2: MODEL STUDIO & FINE-TUNER ================= -->
  <section id="tab-tune" class="tab-pane">
    <div class="studio-grid">
      <div>
        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">Base + User Action-Tube Dataset (data/tubes/)</h2>
            <button type="button" class="mini-btn" style="flex:0;padding:3px 9px;" onclick="refreshStatus()">Refresh</button>
          </div>
          <div class="row3" style="text-align:center;margin-top:6px;">
            <div style="background:var(--surface);padding:9px;border-radius:9px;border:1px solid var(--border);">
              <div style="font-size:10.5px;color:var(--muted);font-weight:700;">NO FOUL</div>
              <div id="cntNo" style="font-family:var(--mono);font-size:18px;font-weight:800;color:var(--green);">0</div>
            </div>
            <div style="background:var(--surface);padding:9px;border-radius:9px;border:1px solid var(--border);">
              <div style="font-size:10.5px;color:var(--muted);font-weight:700;">DEF FOUL</div>
              <div id="cntDef" style="font-family:var(--mono);font-size:18px;font-weight:800;color:var(--red);">0</div>
            </div>
            <div style="background:var(--surface);padding:9px;border-radius:9px;border:1px solid var(--border);">
              <div style="font-size:10.5px;color:var(--muted);font-weight:700;">OFF FOUL</div>
              <div id="cntOff" style="font-family:var(--mono);font-size:18px;font-weight:800;color:var(--amber);">0</div>
            </div>
          </div>
          <div class="dist-bar">
            <div id="distNo" style="width:33.3%;background:var(--green);"></div>
            <div id="distDef" style="width:33.3%;background:var(--red);"></div>
            <div id="distOff" style="width:33.4%;background:var(--amber);"></div>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;font-size:12px;color:var(--muted);margin-bottom:10px;">
            <span>Active Tubes: <b id="cntTotal" style="color:#fff;">0</b> (<span id="cntUniquePlays">0</span> plays)</span>
            <span>NBA Base: <b id="cntRealBase" style="color:#7dd3fc;">0</b> &bull; User Taught: <b id="cntUserTubes" style="color:#fcd34d;">0</b></span>
          </div>

          <div style="padding:10px 11px;border-radius:9px;background:var(--surface);border:1px solid var(--border);margin-bottom:8px;">
            <div style="font-size:11.5px;font-weight:700;color:#dbeafe;margin-bottom:5px;">
              Real NBA Base Dataset Builder (Prevents Small-Sample Overfitting)
            </div>
            <div style="font-size:11px;color:var(--muted);margin-bottom:7px;">
              Builds a balanced 3-class real NBA action-tube base from <code>onball_plays.csv</code> + <code>data/raw/</code> so fine-tuned models generalize cleanly while up-weighting your user-labeled plays (2.5&times;) &amp; L2-SP warm-start anchor.
            </div>
            <div class="row2" style="align-items:center;">
              <select id="baseTargetClips">
                <option value="240">240 Real NBA Clips (Fast Base)</option>
                <option value="360" selected>360 Real NBA Clips (Recommended)</option>
                <option value="600">600 Real NBA Clips (Large Base)</option>
              </select>
              <button type="button" class="btn-secondary" id="buildBaseBtn" onclick="buildBaseDataset()">&#128229; Expand NBA Base</button>
            </div>
            <div id="baseBuildStatus" style="display:none;font-size:11.5px;color:#7dd3fc;margin-top:7px;"></div>
          </div>

          <button type="button" class="mini-btn" style="width:100%;padding:5px 8px;color:var(--muted);" onclick="seedDemoTubes()">Offline Fallback: Seed 24 Synthetic Demo Tubes</button>
        </div>

        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">Fine-Tuning Hyperparameters</h2>
          </div>
          <label>Weight Initialization</label>
          <select id="tuneInit">
            <option value="warm" selected>Warm-Start from Active Checkpoint in weights/</option>
            <option value="fresh">Fresh Kinetics-400 Pretrained Backbone</option>
          </select>

          <div class="row2">
            <div>
              <label>3D Video Backbone</label>
              <select id="tuneArch">
                <option value="swin3d_s" selected>Swin3D-S (49.8M)</option>
                <option value="r2plus1d_18">R(2+1)D-18 (31.5M)</option>
              </select>
            </div>
            <div>
              <label>Tuning Depth</label>
              <select id="tuneMode">
                <option value="frozen_cached" selected>Fast Head + Pose (Seconds!)</option>
                <option value="partial_finetune">Partial 3D Stage + Head</option>
                <option value="full_finetune">Full End-to-End 3D</option>
              </select>
            </div>
          </div>

          <div class="row2">
            <div><label>Epochs</label><input type="number" id="tuneEpochs" value="14" min="1" max="50" /></div>
            <div><label>Learning Rate</label><input type="number" id="tuneLr" value="0.00028" step="0.00002" /></div>
          </div>
          <div class="row2">
            <div><label>Focal Loss Gamma</label><input type="number" id="tuneGamma" value="1.35" min="0.5" max="3.5" step="0.05" /></div>
            <div><label>Head Dropout</label><input type="number" id="tuneDropout" value="0.40" min="0.05" max="0.65" step="0.05" /></div>
          </div>
          <label>Output Checkpoint Filename (in weights/)</label>
          <input type="text" id="tuneSaveName" value="tuned_ai_ref.pt" />

          <div style="margin-top:14px;">
            <button type="button" class="btn-primary" id="tuneBtn" onclick="startModelTuning()">
              <span>&#128640; Run Model Fine-Tuning</span>
            </button>
          </div>
        </div>
      </div>

      <!-- RIGHT TRAINING DASHBOARD -->
      <div>
        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">Live Convergence &amp; Validation Telemetry</h2>
            <span class="badge-mini" id="tuneEpochBadge">Idle</span>
          </div>
          <div id="tuneStatus" style="font-size:13px;color:#cbd5e1;padding:11px 13px;border-radius:9px;background:var(--surface);border:1px solid var(--border);">
            Configure hyperparameters on the left and click <b>Run Model Fine-Tuning</b>. Newly saved checkpoints hot-reload directly into Tab 1.
          </div>
          <div class="prog-track" style="margin-top:10px;"><div class="prog-fill" id="tuneProgFill" style="width:0%;"></div></div>

          <div class="charts-row">
            <div class="chart-box">
              <div class="chart-title">Class-Balanced Focal Loss (Train vs Val)</div>
              <canvas id="lossCanvas" class="train-canvas" width="460" height="165"></canvas>
            </div>
            <div class="chart-box">
              <div class="chart-title">Validation Macro-F1 &amp; Balanced Accuracy</div>
              <canvas id="f1Canvas" class="train-canvas" width="460" height="165"></canvas>
            </div>
          </div>

          <div class="row2" style="margin-top:14px;align-items:start;">
            <div class="chart-box">
              <div class="chart-title">3-Class Validation Confusion Matrix</div>
              <div id="cmContainer" style="font-size:12px;color:var(--muted);padding:12px 4px;text-align:center;">
                Confusion matrix appears after epoch 1 completes.
              </div>
            </div>
            <div class="chart-box">
              <div class="chart-title">Available Checkpoints in weights/</div>
              <div class="ckpt-list" id="ckptTable"></div>
            </div>
          </div>

          <details class="telem-drawer" id="tuneJsonDrawer" style="display:none;margin-top:12px;">
            <summary>Inspect Full Training Metrics JSON</summary>
            <pre class="code-box" id="tuneJson"></pre>
          </details>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const CLASS_COLORS = { 0: '#22c55e', 1: '#ef4444', 2: '#f59e0b' };
const CLASS_CALLS = {
  0: 'NO FOUL (Legal On-Ball Guarding)',
  1: 'DEFENSIVE ON-BALL FOUL',
  2: 'OFFENSIVE ON-BALL FOUL'
};

let currentSource = { mode: null, file: null, clipId: null, sampleKey: null, label: '', localObjectUrl: null };
let currentRuling = null;
let renderedSettingsSig = '';
let currentViewMode = 'hud';
let sessionHistory = [];
let syncingVideos = false;
let pinnedFoulFrame = null;
let pinnedNoFoulFrame = null;
let isSliderScrubbing = false;

function switchTab(name) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  document.getElementById(name === 'review' ? 'tabBtnReview' : 'tabBtnTune').classList.add('active');
  if (name === 'tune') refreshStatus();
}

function updateActiveClipBar(label, metaText) {
  const bar = document.getElementById('activeClipBar');
  document.getElementById('activeClipName').innerText = label;
  document.getElementById('activeClipMeta').innerText = metaText || '';
  bar.classList.add('show');
}

function resetPinnedFrames() {
  pinnedFoulFrame = null;
  pinnedNoFoulFrame = null;
  renderPinChips();
}

function previewSourceUrl(url) {
  const srcVid = document.getElementById('srcVideo');
  srcVid.src = url;
  srcVid.onloadedmetadata = () => {
    if (isFinite(srcVid.duration) && srcVid.duration > 0) {
      document.getElementById('clipDurBadge').innerText = `Duration: ${srcVid.duration.toFixed(2)}s`;
    }
    syncFrameSliderBounds();
  };
  if (!currentRuling) {
    setViewMode('src');
    document.getElementById('frameScrubberBar').style.display = 'block';
  }
}

/* Drag & drop + File input */
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('videoFile');
['dragenter', 'dragover'].forEach(ev => dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.add('dragover'); }));
['dragleave', 'drop'].forEach(ev => dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.remove('dragover'); }));
dropZone.addEventListener('drop', e => {
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    onFileSelected(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) onFileSelected(fileInput.files[0]);
});

function onFileSelected(file) {
  if (currentSource.localObjectUrl) URL.revokeObjectURL(currentSource.localObjectUrl);
  const objUrl = URL.createObjectURL(file);
  currentRuling = null;
  resetPinnedFrames();
  currentSource = {
    mode: 'upload',
    file: file,
    clipId: null,
    sampleKey: null,
    label: file.name,
    localObjectUrl: objUrl
  };
  document.querySelectorAll('#sampleChips .chip').forEach(c => c.classList.remove('selected'));
  const mb = (file.size / (1024 * 1024)).toFixed(1) + ' MB';
  updateActiveClipBar(file.name, mb);
  previewSourceUrl(objUrl);
}

function selectSampleClip(sample, chipEl) {
  fileInput.value = '';
  currentRuling = null;
  resetPinnedFrames();
  currentSource = {
    mode: 'sample',
    file: null,
    clipId: null,
    sampleKey: sample.key,
    label: sample.filename,
    localObjectUrl: null
  };
  document.querySelectorAll('#sampleChips .chip').forEach(c => c.classList.remove('selected'));
  if (chipEl) chipEl.classList.add('selected');
  updateActiveClipBar(sample.filename, `${sample.category} • ${sample.size_mb} MB`);
  previewSourceUrl(sample.url);
}

async function fetchNbaDemoClip() {
  const btn = document.getElementById('fetchDemoBtn');
  btn.disabled = true; btn.innerText = 'Fetching...';
  try {
    const r = await fetch('/api/fetch_demo_clip', { method: 'POST' });
    const d = await r.json();
    await refreshStatus();
    if (d.sample) {
      const chip = document.querySelector(`[data-sample-key="${d.sample.key}"]`);
      selectSampleClip(d.sample, chip);
    }
  } catch (e) {}
  btn.disabled = false; btn.innerText = '+ Fetch NBA Clip';
}

function getActivePlayer() {
  const outVid = document.getElementById('outVideo');
  const srcVid = document.getElementById('srcVideo');
  return (currentViewMode === 'src' || outVid.style.display === 'none') ? srcVid : outVid;
}

function getClipFrameContext() {
  const outVid = document.getElementById('outVideo');
  const srcVid = document.getElementById('srcVideo');
  if (currentRuling) {
    const fps = Math.max(1.0, Number(currentRuling.fps || 30.0));
    const tl = currentRuling.timeline || {};
    const startFrame = (typeof tl.start_source_frame === 'number')
      ? tl.start_source_frame
      : Math.max(0, Math.round(Number(document.getElementById('startSec').value || 0) * fps));
    const totalF = Math.max(startFrame + 1, Number(currentRuling.total_frames || Math.round((srcVid.duration || 5.0) * fps)));
    const endFrame = (typeof tl.end_source_frame === 'number') ? Math.max(startFrame + 1, tl.end_source_frame) : totalF;
    const isHud = (getActivePlayer() === outVid);
    const spd = isHud ? Number(tl.playback_speed || 1.0) : 1.0;
    return { fps, startFrame, endFrame, totalFrames: totalF, playbackSpeed: spd, isHudActive: isHud };
  }
  const fps = 30.0;
  const dur = (isFinite(srcVid.duration) && srcVid.duration > 0) ? srcVid.duration : 5.0;
  const totalF = Math.max(1, Math.round(dur * fps));
  return { fps, startFrame: 0, endFrame: totalF, totalFrames: totalF, playbackSpeed: 1.0, isHudActive: false };
}

function getCurrentSourceFrame() {
  const v = getActivePlayer();
  const ctx = getClipFrameContext();
  if (!v || !isFinite(v.currentTime)) return ctx.startFrame;
  if (ctx.isHudActive) {
    const f = Math.round(ctx.startFrame + v.currentTime * ctx.fps * ctx.playbackSpeed);
    return Math.max(ctx.startFrame, Math.min(ctx.endFrame - 1, f));
  }
  const f = Math.round(v.currentTime * ctx.fps);
  return Math.max(0, Math.min(ctx.totalFrames - 1, f));
}

function sourceFrameToRenderedTime(srcFrame) {
  const ctx = getClipFrameContext();
  if (ctx.isHudActive) {
    return Math.max(0, (srcFrame - ctx.startFrame) / (ctx.fps * ctx.playbackSpeed));
  }
  return Math.max(0, srcFrame / ctx.fps);
}

function syncFrameSliderBounds() {
  const slider = document.getElementById('frameSlider');
  if (!slider) return;
  const ctx = getClipFrameContext();
  const lo = ctx.isHudActive ? ctx.startFrame : 0;
  const hi = Math.max(lo, (ctx.isHudActive ? ctx.endFrame : ctx.totalFrames) - 1);
  slider.min = String(lo);
  slider.max = String(hi);
  const curF = getCurrentSourceFrame();
  if (!isSliderScrubbing) slider.value = String(Math.max(lo, Math.min(hi, curF)));
  document.getElementById('frameSliderReadout').innerText =
    `Frame ${curF} / ${hi} (${(curF / ctx.fps).toFixed(2)}s)`;
  document.getElementById('frameScrubberBar').style.display = 'block';
}

function seekToSourceFrame(srcFrame) {
  const v = getActivePlayer();
  if (!v) return;
  v.pause();
  const ctx = getClipFrameContext();
  const clamped = Math.max(0, Math.min(ctx.totalFrames - 1, Math.round(Number(srcFrame))));
  const targetT = sourceFrameToRenderedTime(clamped);
  try {
    v.currentTime = Math.max(0, Math.min(isFinite(v.duration) ? v.duration : 9999, targetT));
  } catch (e) {}
  syncCompanionTime();
  updateTransportReadout();
  drawTimeline();
}

function onFrameSliderScrub(val) {
  isSliderScrubbing = true;
  seekToSourceFrame(Number(val));
  isSliderScrubbing = false;
  syncFrameSliderBounds();
}

function pinFoulAtPlayhead() {
  if (!currentSource.mode) return;
  pinnedFoulFrame = getCurrentSourceFrame();
  const lblSel = document.getElementById('trueLabel');
  if (lblSel && lblSel.value === '0') {
    const sug = (currentRuling && (currentRuling.predicted_class_id === 1 || currentRuling.predicted_class_id === 2))
      ? String(currentRuling.predicted_class_id)
      : '1';
    lblSel.value = sug;
  }
  renderPinChips();
  drawTimeline();
}

function pinNoFoulAtPlayhead() {
  if (!currentSource.mode) return;
  pinnedNoFoulFrame = getCurrentSourceFrame();
  renderPinChips();
  drawTimeline();
}

function clearPinnedFrame(kind) {
  if (kind === 'foul') pinnedFoulFrame = null;
  if (kind === 'nofoul') pinnedNoFoulFrame = null;
  renderPinChips();
  drawTimeline();
}

function renderPinChips() {
  const ctx = getClipFrameContext();
  const chips = [];
  if (pinnedFoulFrame !== null) {
    const sec = (pinnedFoulFrame / ctx.fps).toFixed(2);
    chips.push(
      `<span class="pin-chip pin-chip-foul">&#128308; Foul @ Frame ${pinnedFoulFrame} (${sec}s)` +
      `<button type="button" class="pin-act" title="Jump to frame" onclick="seekToSourceFrame(${pinnedFoulFrame})">&#8617;</button>` +
      `<button type="button" class="pin-act" title="Clear foul pin" onclick="clearPinnedFrame('foul')">&times;</button></span>`
    );
  }
  if (pinnedNoFoulFrame !== null) {
    const sec = (pinnedNoFoulFrame / ctx.fps).toFixed(2);
    chips.push(
      `<span class="pin-chip pin-chip-nofoul">&#128994; No-Foul @ Frame ${pinnedNoFoulFrame} (${sec}s)` +
      `<button type="button" class="pin-act" title="Jump to frame" onclick="seekToSourceFrame(${pinnedNoFoulFrame})">&#8617;</button>` +
      `<button type="button" class="pin-act" title="Clear no-foul pin" onclick="clearPinnedFrame('nofoul')">&times;</button></span>`
    );
  }
  const htmlStage = chips.join('');
  const htmlCard = chips.length
    ? htmlStage
    : '<span class="pin-chip pin-chip-muted">No whistle/non-foul frames pinned yet (uses peak contact if unpinned)</span>';
  const cardEl = document.getElementById('pinChipsCard');
  const stageEl = document.getElementById('pinChipsStage');
  if (cardEl) cardEl.innerHTML = htmlCard;
  if (stageEl) stageEl.innerHTML = htmlStage;

  // Smart auto-assist when user corrects a mistimed AI whistle on a foul play
  const autoRow = document.getElementById('autoNegWhistleRow');
  const clsVal = Number((document.getElementById('trueLabel') || {}).value || 1);
  if (
    autoRow &&
    (clsVal === 1 || clsVal === 2) &&
    pinnedFoulFrame !== null &&
    pinnedNoFoulFrame === null &&
    currentRuling &&
    typeof currentRuling.whistle_frame_idx === 'number' &&
    Math.abs(pinnedFoulFrame - currentRuling.whistle_frame_idx) >= 10
  ) {
    const oldF = currentRuling.whistle_frame_idx;
    const oldS = (oldF / ctx.fps).toFixed(2);
    document.getElementById('autoNegWhistleLbl').innerText =
      `Also mark AI's old whistle @ Frame ${oldF} (${oldS}s) as No-Foul`;
    autoRow.style.display = 'flex';
  } else if (autoRow) {
    autoRow.style.display = 'none';
  }
}

function setTrimFromPlayer(which) {
  const v = getActivePlayer();
  if (!v || !isFinite(v.currentTime)) return;
  const t = Math.max(0, Number(v.currentTime.toFixed(2)));
  document.getElementById(which === 'start' ? 'startSec' : 'endSec').value = t;
}
function resetTrim() {
  document.getElementById('startSec').value = 0;
  document.getElementById('endSec').value = 0;
}

function setViewMode(mode) {
  currentViewMode = mode;
  ['Hud', 'Dual', 'Src'].forEach(m => document.getElementById('vm' + m).classList.remove('active'));
  const grid = document.getElementById('videoGrid');
  const hudBox = document.getElementById('hudVidBox');
  const srcBox = document.getElementById('srcVidBox');
  grid.classList.remove('dual');

  if (mode === 'hud') {
    document.getElementById('vmHud').classList.add('active');
    hudBox.style.display = 'flex'; srcBox.style.display = 'none';
  } else if (mode === 'dual') {
    document.getElementById('vmDual').classList.add('active');
    grid.classList.add('dual');
    hudBox.style.display = 'flex'; srcBox.style.display = 'flex';
    syncCompanionTime(0.03);
  } else {
    document.getElementById('vmSrc').classList.add('active');
    hudBox.style.display = 'none'; srcBox.style.display = 'flex';
    syncSourceFromHud();
  }
  syncFrameSliderBounds();
}

/* Synchronize play/pause/seek in Side-by-Side & View-Switch modes */
const outVidEl = document.getElementById('outVideo');
const srcVidEl = document.getElementById('srcVideo');

function getRenderedTrimOffsetSec() {
  if (currentRuling && currentRuling.timeline && typeof currentRuling.timeline.start_source_frame === 'number') {
    const fps = Math.max(1.0, Number(currentRuling.fps || 30.0));
    return currentRuling.timeline.start_source_frame / fps;
  }
  return Number(document.getElementById('startSec').value || 0);
}

function syncSourceFromHud() {
  if (syncingVideos || !currentRuling || !isFinite(outVidEl.currentTime)) return;
  syncingVideos = true;
  const startOff = getRenderedTrimOffsetSec();
  const spd = (currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0;
  const targetSrcT = Math.max(0, startOff + outVidEl.currentTime * spd);
  if (Math.abs((srcVidEl.currentTime || 0) - targetSrcT) > 0.04) {
    try { srcVidEl.currentTime = targetSrcT; } catch (e) {}
  }
  syncingVideos = false;
}

function syncCompanionTime(tolSec) {
  if (currentViewMode !== 'dual' || syncingVideos || !currentRuling) return;
  const tol = (typeof tolSec === 'number') ? tolSec : 0.06;
  syncingVideos = true;
  const startOff = getRenderedTrimOffsetSec();
  const spd = (currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0;
  const targetSrcT = Math.max(0, startOff + outVidEl.currentTime * spd);
  if (Math.abs((srcVidEl.currentTime || 0) - targetSrcT) > tol) {
    try { srcVidEl.currentTime = targetSrcT; } catch (e) {}
  }
  syncingVideos = false;
}
outVidEl.addEventListener('play', () => { if (currentViewMode === 'dual') { syncCompanionTime(0.04); srcVidEl.play().catch(()=>{}); } });
outVidEl.addEventListener('pause', () => { if (currentViewMode === 'dual') srcVidEl.pause(); });
outVidEl.addEventListener('seeking', () => syncCompanionTime(0.03));
outVidEl.addEventListener('timeupdate', () => {
  if (currentViewMode === 'dual' && !outVidEl.paused) syncCompanionTime(0.14);
  updateTransportReadout();
  drawTimeline();
});
srcVidEl.addEventListener('seeking', () => {
  if (currentViewMode === 'src' && !syncingVideos && currentRuling && isFinite(srcVidEl.currentTime)) {
    syncingVideos = true;
    const startOff = getRenderedTrimOffsetSec();
    const spd = Math.max(0.1, (currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0);
    const targetHudT = Math.max(0, (srcVidEl.currentTime - startOff) / spd);
    try { outVidEl.currentTime = Math.min(isFinite(outVidEl.duration) ? outVidEl.duration : 9999, targetHudT); } catch (e) {}
    syncingVideos = false;
  }
});
srcVidEl.addEventListener('timeupdate', () => {
  if (getActivePlayer() === srcVidEl) {
    updateTransportReadout();
  }
});

function updateTransportReadout() {
  const v = getActivePlayer();
  syncFrameSliderBounds();
  if (!v || !isFinite(v.duration)) return;
  const approxFrame = getCurrentSourceFrame();
  document.getElementById('timeReadout').innerText =
    `${v.currentTime.toFixed(2)}s / ${v.duration.toFixed(2)}s (f=${approxFrame})`;
}

function togglePlayPause() {
  const v = getActivePlayer();
  if (!v) return;
  if (v.paused) v.play(); else v.pause();
}

function stepFrames(deltaFrames) {
  const curF = getCurrentSourceFrame();
  seekToSourceFrame(curF + deltaFrames);
}

function setPlaybackRate(rate, btnEl) {
  outVidEl.playbackRate = rate;
  const spd = (currentRuling && currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0;
  srcVidEl.playbackRate = rate * spd;
  document.querySelectorAll('.rate-btn').forEach(b => b.classList.remove('active'));
  if (btnEl) btnEl.classList.add('active');
}

function jumpToWhistle() {
  if (!currentRuling) return;
  if (currentViewMode === 'src') setViewMode('hud');
  const tl = currentRuling.timeline || {};
  const targetT = (typeof tl.rendered_whistle_sec === 'number')
    ? tl.rendered_whistle_sec
    : currentRuling.whistle_timestamp_sec;
  outVidEl.pause();
  outVidEl.currentTime = Math.max(0, targetT);
  syncCompanionTime();
  updateTransportReadout();
  drawTimeline();
}

/* Instant Client-Side Live Decision Recalibration (< 0.5 ms!) */
function softmax3(logits, temp) {
  const t = Math.max(0.25, Math.min(5.0, temp));
  const s = logits.map(v => v / t);
  const m = Math.max(...s);
  const exps = s.map(v => Math.exp(v - m));
  const sum = exps[0] + exps[1] + exps[2];
  return [exps[0] / sum, exps[1] / sum, exps[2] / sum];
}

function computeRecalibratedDecision(ruling, sens, bias, tempOvr) {
  const effTemp = (tempOvr > 0.05) ? tempOvr : (ruling.calibrated_temperature || 1.0);
  let probs;
  const rawViews = ruling.raw_view_logits || [];
  if (rawViews.length > 0 && ruling.checkpoint_loaded) {
    if (rawViews.length === 2) {
      const p0 = softmax3(rawViews[0], effTemp);
      const p1 = softmax3(rawViews[1], effTemp);
      probs = [0.54 * p0[0] + 0.46 * p1[0], 0.54 * p0[1] + 0.46 * p1[1], 0.54 * p0[2] + 0.46 * p1[2]];
    } else if (rawViews.length === 1) {
      probs = softmax3(rawViews[0], effTemp);
    } else {
      const perView = rawViews.map(l => softmax3(l, effTemp));
      probs = [0, 0, 0];
      perView.forEach(p => { probs[0] += p[0] / perView.length; probs[1] += p[1] / perView.length; probs[2] += p[2] / perView.length; });
    }
  } else {
    const bp = ruling.base_probabilities || ruling.probabilities;
    const baseT = ruling.calibrated_temperature || 1.0;
    const ratio = (tempOvr > 0.05) ? (baseT / Math.max(0.25, tempOvr)) : 1.0;
    const rawP = [
      Math.pow(Math.max(1e-5, bp.no_foul || 0), ratio),
      Math.pow(Math.max(1e-5, bp.defensive_foul || 0), ratio),
      Math.pow(Math.max(1e-5, bp.offensive_foul || 0), ratio)
    ];
    const s = rawP[0] + rawP[1] + rawP[2];
    probs = [rawP[0] / s, rawP[1] / s, rawP[2] / s];
  }

  probs = probs.map(p => Math.max(1e-5, p));
  let pSum = probs[0] + probs[1] + probs[2];
  probs = [probs[0] / pSum, probs[1] / pSum, probs[2] / pSum];

  if (Math.abs(bias) > 1e-4) {
    const shift = Math.max(-0.45, Math.min(0.45, bias)) * (probs[1] + probs[2]) * 0.5;
    probs[2] = Math.max(1e-4, probs[2] + shift);
    probs[1] = Math.max(1e-4, probs[1] - shift);
    pSum = probs[0] + probs[1] + probs[2];
    probs = [probs[0] / pSum, probs[1] / pSum, probs[2] / pSum];
  }

  const sClamped = Math.max(0.20, Math.min(0.95, sens));
  const anchor = 0.65;
  const rawU = (sClamped <= anchor)
    ? ((sClamped - anchor) / 0.40)
    : ((sClamped - anchor) / 0.30);
  const u = Math.max(-1.15, Math.min(1.0, rawU));

  const foulGain = Math.exp(1.35 * u + 0.02);
  probs[1] *= foulGain;
  probs[2] *= foulGain;
  probs = probs.map(p => Math.max(1e-5, p));
  pSum = probs[0] + probs[1] + probs[2];
  probs = [probs[0] / pSum, probs[1] / pSum, probs[2] / pSum];

  const foulTotal = probs[1] + probs[2];
  const topFoulProb = Math.max(probs[1], probs[2]);
  const foulThresh = Math.max(0.30, Math.min(0.74, 0.545 - 0.16 * u));
  const maxNoFoulLead = Math.max(-0.02, Math.min(0.16, 0.075 + 0.08 * u));
  let predId;
  if (foulTotal >= foulThresh && (topFoulProb + maxNoFoulLead) >= probs[0]) {
    predId = probs[1] >= probs[2] ? 1 : 2;
  } else {
    predId = 0;
  }
  return { predId, probs, confidence: probs[predId] };
}

function getCalibrationSignature() {
  return [
    Number(document.getElementById('sensitivity').value).toFixed(2),
    Number(document.getElementById('cbBias').value).toFixed(2),
    Number(document.getElementById('tempOvr').value).toFixed(2)
  ].join('|');
}

function onLiveCalibrationInput() {
  const sens = Number(document.getElementById('sensitivity').value);
  const bias = Number(document.getElementById('cbBias').value);
  const temp = Number(document.getElementById('tempOvr').value);
  document.getElementById('sVal').innerText = sens.toFixed(2);
  document.getElementById('bVal').innerText = (bias > 0 ? '+' : '') + bias.toFixed(2);
  document.getElementById('tVal').innerText = temp.toFixed(2);

  if (!currentRuling) return;
  const recal = computeRecalibratedDecision(currentRuling, sens, bias, temp);
  renderHeroCard(currentRuling, recal.predId, recal.probs, recal.confidence);
  const dirty = getCalibrationSignature() !== renderedSettingsSig;
  document.getElementById('liveCalTag').classList.toggle('show', dirty);
  document.getElementById('rerenderBtn').classList.toggle('show', dirty);
}

function resetCalibration() {
  document.getElementById('sensitivity').value = '0.65';
  document.getElementById('cbBias').value = '0.00';
  document.getElementById('tempOvr').value = '0.00';
  onLiveCalibrationInput();
}

function renderHeroCard(r, predId, probsArr, confVal) {
  const col = CLASS_COLORS[predId] || '#22c55e';
  const hero = document.getElementById('rulingHero');
  hero.style.borderLeftColor = col;

  document.getElementById('heroMeta').innerHTML =
    `OFFICIAL VAR BALL-BOX CALL &bull; <b>${r.profile_used.toUpperCase()}</b> (${r.device_used}) &bull; ` +
    (r.checkpoint_loaded ? `Weights: <b>${r.checkpoint_name}</b>` : `Pretrained ${r.backbone_arch.toUpperCase()} Baseline`);

  const callEl = document.getElementById('heroCall');
  callEl.innerText = CLASS_CALLS[predId];
  callEl.style.color = col;

  const confEl = document.getElementById('heroConf');
  confEl.innerText = `${(confVal * 100).toFixed(1)}%`;
  confEl.style.color = col;

  const [pNo, pDef, pOff] = probsArr.map(v => v * 100);
  document.getElementById('barNo').style.width = `${pNo.toFixed(1)}%`;
  document.getElementById('barDef').style.width = `${pDef.toFixed(1)}%`;
  document.getElementById('barOff').style.width = `${pOff.toFixed(1)}%`;
  document.getElementById('pctNo').innerText = `${pNo.toFixed(1)}%`;
  document.getElementById('pctDef').innerText = `${pDef.toFixed(1)}%`;
  document.getElementById('pctOff').innerText = `${pOff.toFixed(1)}%`;

  const vAttn = r.view_attention_weights || [];
  const attnPills = vAttn.map((w, i) => `<span class="vpill">View ${i + 1}: ${(w * 100).toFixed(0)}%</span>`).join('');
  document.getElementById('heroFooter').innerHTML =
    `<span class="vpill">Ball Box: ${r.ball_box_side}px</span>` +
    `<span class="vpill">Temp T*=${(r.calibrated_temperature || 1.0).toFixed(2)}</span>` +
    `<span class="vpill">Detector: ${r.detector_used}</span>` +
    (attnPills ? `<span style="margin-left:4px;">VARS Attention:</span> ${attnPills}` : '');
}

/* Interactive Contact & Speed Timeline Canvas */
const tlCanvas = document.getElementById('timelineCanvas');
let isScrubbingTl = false;

function scrubTimelineFromEvent(ev) {
  if (!currentRuling || !outVidEl.duration) return;
  const rect = tlCanvas.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
  outVidEl.currentTime = frac * outVidEl.duration;
  syncCompanionTime();
  updateTransportReadout();
  drawTimeline();
}
tlCanvas.addEventListener('mousedown', e => { isScrubbingTl = true; scrubTimelineFromEvent(e); });
window.addEventListener('mousemove', e => { if (isScrubbingTl) scrubTimelineFromEvent(e); });
window.addEventListener('mouseup', () => { isScrubbingTl = false; });

function drawTimeline() {
  if (!currentRuling || !currentRuling.timeline) return;
  const tl = currentRuling.timeline;
  const contact = tl.contact || [];
  if (!contact.length) return;

  const dpr = window.devicePixelRatio || 1;
  const cssW = tlCanvas.clientWidth || 860;
  const cssH = tlCanvas.clientHeight || 86;
  if (tlCanvas.width !== Math.round(cssW * dpr) || tlCanvas.height !== Math.round(cssH * dpr)) {
    tlCanvas.width = Math.round(cssW * dpr);
    tlCanvas.height = Math.round(cssH * dpr);
  }
  const ctx = tlCanvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const padT = 8, padB = 14;
  const plotH = cssH - padT - padB;
  const dur = Math.max(0.05, outVidEl.duration || tl.rendered_duration_sec || 1.0);
  const times = tl.rendered_times || [];

  // Subtle horizontal grid
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach(g => {
    const y = padT + plotH * (1 - g);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cssW, y); ctx.stroke();
  });

  // Shot-cut markers
  (currentRuling.shot_cut_timestamps || []).forEach(scT => {
    const x = (scT / dur) * cssW;
    ctx.strokeStyle = 'rgba(148,163,184,0.35)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH - padB); ctx.stroke();
    ctx.setLineDash([]);
  });

  // Offense speed line
  const offSpd = tl.off_speed || [];
  if (offSpd.length === contact.length) {
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.65)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    offSpd.forEach((v, i) => {
      const x = ((times[i] !== undefined ? times[i] : (i / Math.max(1, offSpd.length - 1)) * dur) / dur) * cssW;
      const y = padT + plotH * (1 - Math.min(1.0, v / 1.4));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Contact score area + line
  const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  grad.addColorStop(0, 'rgba(56, 189, 248, 0.42)');
  grad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');
  ctx.beginPath();
  contact.forEach((c, i) => {
    const x = ((times[i] !== undefined ? times[i] : (i / Math.max(1, contact.length - 1)) * dur) / dur) * cssW;
    const y = padT + plotH * (1 - Math.min(1.0, c));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.lineTo(cssW, padT + plotH);
  ctx.lineTo(0, padT + plotH);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Neural whistle likelihood curve
  const whistleSig = tl.whistle_signal || [];
  if (whistleSig.length === contact.length) {
    ctx.strokeStyle = 'rgba(192, 132, 252, 0.82)';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    whistleSig.forEach((v, i) => {
      const x = ((times[i] !== undefined ? times[i] : (i / Math.max(1, whistleSig.length - 1)) * dur) / dur) * cssW;
      const y = padT + plotH * (1 - Math.min(1.0, v));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // AI Whistle marker
  const wSec = (typeof tl.rendered_whistle_sec === 'number') ? tl.rendered_whistle_sec : currentRuling.whistle_timestamp_sec;
  const wx = Math.max(2, Math.min(cssW - 2, (wSec / dur) * cssW));
  const wCol = CLASS_COLORS[currentRuling.predicted_class_id] || '#ef4444';
  ctx.strokeStyle = wCol;
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(wx, 0); ctx.lineTo(wx, cssH - padB); ctx.stroke();
  ctx.fillStyle = wCol;
  ctx.font = 'bold 10px system-ui, sans-serif';
  ctx.fillText('WHISTLE', Math.min(cssW - 52, wx + 4), 11);

  // User-pinned Foul & No-Foul markers
  if (pinnedFoulFrame !== null) {
    const pfSec = sourceFrameToRenderedTime(pinnedFoulFrame);
    const pfx = Math.max(2, Math.min(cssW - 2, (pfSec / dur) * cssW));
    ctx.strokeStyle = '#fb7185';
    ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(pfx, 0); ctx.lineTo(pfx, cssH - padB); ctx.stroke();
    ctx.fillStyle = '#fb7185';
    ctx.font = 'bold 10px system-ui, sans-serif';
    ctx.fillText(`FOUL f=${pinnedFoulFrame}`, Math.min(cssW - 68, pfx + 4), 22);
  }
  if (pinnedNoFoulFrame !== null) {
    const nfSec = sourceFrameToRenderedTime(pinnedNoFoulFrame);
    const nfx = Math.max(2, Math.min(cssW - 2, (nfSec / dur) * cssW));
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 2.2;
    ctx.setLineDash([3, 2]);
    ctx.beginPath(); ctx.moveTo(nfx, 0); ctx.lineTo(nfx, cssH - padB); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#22c55e';
    ctx.font = 'bold 10px system-ui, sans-serif';
    ctx.fillText(`NO-FOUL f=${pinnedNoFoulFrame}`, Math.min(cssW - 82, nfx + 4), 33);
  }

  // Live Playhead
  const curT = outVidEl.currentTime || 0;
  const px = Math.max(1, Math.min(cssW - 1, (curT / dur) * cssW));
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, cssH - padB); ctx.stroke();
  ctx.fillStyle = '#ffffff';
  ctx.beginPath(); ctx.arc(px, padT + plotH, 4, 0, Math.PI * 2); ctx.fill();

  // Time ticks
  ctx.fillStyle = '#64748b';
  ctx.font = '10px ui-monospace, monospace';
  const nTicks = 5;
  for (let i = 0; i <= nTicks; i++) {
    const f = i / nTicks;
    const tx = f * (cssW - 26);
    ctx.fillText(`${(f * dur).toFixed(1)}s`, tx, cssH - 2);
  }
  ctx.restore();
}

/* Status & Checkpoints Loader */
async function refreshStatus(selectCkpt) {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    document.getElementById('statusPill').innerText =
      (s.checkpoint_loaded ? s.checkpoint_name : 'Baseline') + ' • ' + s.device_label;

    const sel = document.getElementById('ckptSelect');
    const prev = selectCkpt || sel.value;
    sel.innerHTML = '';
    (s.checkpoints || ['auto']).forEach(c => {
      const opt = document.createElement('option');
      opt.value = c;
      opt.innerText = c === 'auto' ? 'auto (Best Available)' : c;
      if (c === prev) opt.selected = true;
      sel.appendChild(opt);
    });

    // Render Sample Chips
    const sampleWrap = document.getElementById('sampleChips');
    const samples = s.samples || [];
    if (samples.length) {
      sampleWrap.innerHTML = '';
      samples.forEach(sp => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'chip' + (currentSource.sampleKey === sp.key ? ' selected' : '');
        btn.dataset.sampleKey = sp.key;
        btn.innerText = sp.label;
        btn.title = `${sp.filename} (${sp.size_mb} MB)`;
        btn.onclick = () => selectSampleClip(sp, btn);
        sampleWrap.appendChild(btn);
      });
    } else {
      sampleWrap.innerHTML = '<span style="font-size:11.5px;color:var(--muted);">No local samples yet — click <b>+ Fetch NBA Clip</b> or drop a file above.</span>';
    }

    // Dataset stats in Tab 2
    if (s.tubes_stats) {
      const bc = s.tubes_stats.by_class || {};
      const n0 = bc.no_foul || 0, n1 = bc.defensive_foul || 0, n2 = bc.offensive_foul || 0;
      const tot = Math.max(1, n0 + n1 + n2);
      document.getElementById('cntNo').innerText = n0;
      document.getElementById('cntDef').innerText = n1;
      document.getElementById('cntOff').innerText = n2;
      document.getElementById('cntTotal').innerText = s.tubes_stats.total_tubes || 0;
      const upEl = document.getElementById('cntUniquePlays');
      const rbEl = document.getElementById('cntRealBase');
      const utEl = document.getElementById('cntUserTubes');
      if (upEl) upEl.innerText = s.tubes_stats.unique_plays ?? s.tubes_stats.total_tubes ?? 0;
      if (rbEl) rbEl.innerText = s.tubes_stats.real_base_tubes ?? 0;
      if (utEl) utEl.innerText = s.tubes_stats.user_tubes ?? 0;
      document.getElementById('distNo').style.width = `${(n0 / tot) * 100}%`;
      document.getElementById('distDef').style.width = `${(n1 / tot) * 100}%`;
      document.getElementById('distOff').style.width = `${(n2 / tot) * 100}%`;
    }

    // Checkpoint table in Tab 2
    const ckptTbl = document.getElementById('ckptTable');
    const details = s.checkpoint_details || [];
    if (details.length) {
      ckptTbl.innerHTML = details.map(ck => {
        const metricsTxt = ck.val_macro_f1 !== null
          ? `F1: <b>${ck.val_macro_f1.toFixed(3)}</b> • Acc: <b>${(ck.val_acc * 100).toFixed(1)}%</b>`
          : `T*=${ck.temperature}`;
        return `<div class="ckpt-item">
          <div>
            <div style="font-weight:700;color:#e2e8f0;">${ck.name}</div>
            <div style="font-size:11px;color:var(--muted);">${ck.backbone_arch.toUpperCase()} • ${ck.size_mb} MB • ${metricsTxt}</div>
          </div>
          <button type="button" class="mini-btn" style="flex:0;white-space:nowrap;padding:5px 10px;" onclick="activateCheckpoint('${ck.name}')">Use in Tab 1</button>
        </div>`;
      }).join('');
    } else {
      ckptTbl.innerHTML = '<div style="font-size:12px;color:var(--muted);">No trained .pt checkpoints in weights/ yet.</div>';
    }
  } catch (e) {}
}

function activateCheckpoint(name) {
  const sel = document.getElementById('ckptSelect');
  sel.value = name;
  switchTab('review');
}

/* Evaluation Submission + Live Progress Polling */
function updateProgressUI(frac, msg, elapsedSec) {
  document.getElementById('progFill').style.width = `${Math.max(6, Math.round(frac * 100))}%`;
  document.getElementById('progMsg').innerText = msg || 'Processing...';
  if (typeof elapsedSec === 'number') {
    document.getElementById('progElapsed').innerText = `${elapsedSec.toFixed(1)}s`;
  }
  const thresholds = [0.10, 0.40, 0.62, 0.75];
  thresholds.forEach((th, idx) => {
    const el = document.getElementById('pstep' + (idx + 1));
    el.classList.remove('active', 'done');
    const nextTh = thresholds[idx + 1] || 0.99;
    if (frac >= nextTh) el.classList.add('done');
    else if (frac >= th) el.classList.add('active');
  });
}

document.getElementById('refForm').addEventListener('submit', e => {
  e.preventDefault();
  triggerEvaluation(false);
});

async function triggerEvaluation(reuseCachedOnly) {
  if (!currentSource.mode) {
    document.getElementById('heroCall').innerText = 'Please choose a sample play or drop a video clip first!';
    return;
  }
  const btn = document.getElementById('submitBtn');
  const progCard = document.getElementById('progressCard');
  const jobId = 'job_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7);

  btn.disabled = true;
  document.getElementById('rerenderBtn').classList.remove('show');
  progCard.classList.add('show');
  updateProgressUI(0.08, reuseCachedOnly ? 'Re-rendering Broadcast HUD from cached trajectory...' : 'Uploading / initializing AI Referee...', 0.0);

  const fd = new FormData();
  fd.append('job_id', jobId);
  if (currentSource.clipId) {
    fd.append('clip_id', currentSource.clipId);
  } else if (currentSource.mode === 'sample' && currentSource.sampleKey) {
    fd.append('sample_key', currentSource.sampleKey);
  } else if (currentSource.file) {
    fd.append('video', currentSource.file);
  }
  fd.append('checkpoint', document.getElementById('ckptSelect').value);
  fd.append('profile', document.getElementById('profile').value);
  fd.append('detector', document.getElementById('detector').value);
  fd.append('start_sec', document.getElementById('startSec').value);
  fd.append('end_sec', document.getElementById('endSec').value);
  fd.append('sensitivity', document.getElementById('sensitivity').value);
  fd.append('charge_block_bias', document.getElementById('cbBias').value);
  fd.append('temperature', document.getElementById('tempOvr').value);
  fd.append('ball_box_scale', document.getElementById('ballBoxScale').value);
  fd.append('ball_box_on', document.getElementById('ballBoxOn').checked ? '1' : '0');
  fd.append('spot_on', document.getElementById('spotOn').checked ? '1' : '0');
  fd.append('hud_on', document.getElementById('hudOn').checked ? '1' : '0');
  fd.append('playback_speed', document.getElementById('playSpeed').value);

  const pollId = setInterval(async () => {
    try {
      const pr = await fetch('/api/eval_progress?job_id=' + encodeURIComponent(jobId));
      const pd = await pr.json();
      if (pd && pd.message) updateProgressUI(pd.progress || 0.1, pd.message, pd.elapsed_sec);
    } catch (e) {}
  }, 320);

  try {
    const resp = await fetch('/api/evaluate', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      document.getElementById('heroCall').innerText = 'Error: ' + (data.error || resp.statusText);
      document.getElementById('heroCall').style.color = '#ef4444';
    } else {
      if (data.clip_id) currentSource.clipId = data.clip_id;
      applyEvaluationResult(data, currentSource.label || data.clip_label || 'Clip');
    }
  } catch (err) {
    document.getElementById('heroCall').innerText = 'Request failed: ' + err;
  } finally {
    clearInterval(pollId);
    progCard.classList.remove('show');
    btn.disabled = false;
  }
}

function applyEvaluationResult(data, clipLabel, skipHistory) {
  const r = data.ruling;
  currentRuling = r;
  renderedSettingsSig = getCalibrationSignature();
  document.getElementById('liveCalTag').classList.remove('show');
  document.getElementById('rerenderBtn').classList.remove('show');

  const probsArr = [
    r.probabilities.no_foul || 0,
    r.probabilities.defensive_foul || 0,
    r.probabilities.offensive_foul || 0
  ];
  renderHeroCard(r, r.predicted_class_id, probsArr, r.confidence);

  // Load Annotated Video
  document.getElementById('emptyStage').style.display = 'none';
  document.getElementById('hudVidTag').style.display = 'block';
  const vUrl = data.video_url + '?t=' + Date.now();
  outVidEl.src = vUrl;
  outVidEl.style.display = 'block';
  outVidEl.load();
  if (data.source_url && !currentSource.localObjectUrl) {
    srcVidEl.src = data.source_url;
  }
  if (currentViewMode === 'src') setViewMode('hud');

  const dl = document.getElementById('downloadLink');
  dl.href = data.video_url;
  dl.style.display = 'inline-block';

  document.getElementById('transportBar').style.display = 'flex';
  document.getElementById('frameScrubberBar').style.display = 'block';
  document.getElementById('jumpWhistleBtn').innerHTML = `&#127919; Whistle @ ${r.whistle_timestamp_sec.toFixed(2)}s`;
  syncFrameSliderBounds();
  renderPinChips();

  // KPIs
  document.getElementById('kpiWhistle').innerText = `${r.whistle_timestamp_sec.toFixed(2)}s`;
  document.getElementById('kpiWhistleSub').innerText = `Frame ${r.whistle_frame_idx} / ${r.total_frames || '--'}`;
  document.getElementById('kpiContact').innerText = r.peak_contact_score.toFixed(2);
  document.getElementById('kpiBodies').innerText = `${r.bodies_in_ball_box} players inside Ball Box`;
  document.getElementById('kpiLock').innerText = `${Math.round(r.ball_detection_rate * 100)}%`;
  document.getElementById('kpiBoxSide').innerText = `Single ${r.ball_box_side}px square lock`;
  document.getElementById('kpiLatency').innerText = `${r.latency_sec.toFixed(2)}s`;
  const decLat = (typeof r.decision_latency_sec === 'number' && r.decision_latency_sec > 0)
    ? `Call in ${r.decision_latency_sec.toFixed(1)}s • `
    : '';
  document.getElementById('kpiWindows').innerText = `${decLat}${r.inference_windows_evaluated} VARS views`;

  // Timeline & JSON drawer
  if (r.timeline && (r.timeline.contact || []).length) {
    document.getElementById('timelineWrap').style.display = 'block';
    setTimeout(drawTimeline, 60);
  }
  document.getElementById('jsonOut').innerText = JSON.stringify(r, null, 2);
  document.getElementById('telemDrawer').style.display = 'block';

  if (!skipHistory) {
    sessionHistory.unshift({ label: clipLabel, data: data });
    if (sessionHistory.length > 8) sessionHistory.pop();
    renderHistoryStrip();
  }
}

function renderHistoryStrip() {
  const card = document.getElementById('historyCard');
  const wrap = document.getElementById('historyChips');
  if (!sessionHistory.length) { card.style.display = 'none'; return; }
  card.style.display = 'block';
  document.getElementById('historyCount').innerText = `${sessionHistory.length} plays`;
  wrap.innerHTML = '';
  sessionHistory.forEach((item) => {
    const r = item.data.ruling;
    const col = CLASS_COLORS[r.predicted_class_id] || '#38bdf8';
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip';
    b.style.borderLeft = `3px solid ${col}`;
    b.innerText = `${item.label} • ${(r.confidence * 100).toFixed(0)}%`;
    b.onclick = () => applyEvaluationResult(item.data, item.label, true);
    wrap.appendChild(b);
  });
}

async function addClipToTuning() {
  const msg = document.getElementById('teachMsg');
  if (!currentSource.mode) { msg.innerText = 'Select or upload a video clip above first.'; return; }
  msg.innerText = 'Saving single Ball-Box tube(s), 16-D Pose kinematics & whistle timing to data/tubes/...';
  const fd = new FormData();
  if (currentSource.clipId) fd.append('clip_id', currentSource.clipId);
  else if (currentSource.mode === 'sample' && currentSource.sampleKey) fd.append('sample_key', currentSource.sampleKey);
  else if (currentSource.file) fd.append('video', currentSource.file);

  const clsVal = Number(document.getElementById('trueLabel').value);
  fd.append('class_id', String(clsVal));
  fd.append('start_sec', document.getElementById('startSec').value);
  fd.append('end_sec', document.getElementById('endSec').value);
  fd.append('ball_box_scale', document.getElementById('ballBoxScale').value);

  let effFoulF = pinnedFoulFrame;
  let effNoFoulF = pinnedNoFoulFrame;
  const autoRow = document.getElementById('autoNegWhistleRow');
  const autoCb = document.getElementById('autoNegWhistleCb');
  if (
    (clsVal === 1 || clsVal === 2) &&
    effFoulF !== null &&
    effNoFoulF === null &&
    autoRow &&
    autoRow.style.display !== 'none' &&
    autoCb &&
    autoCb.checked &&
    currentRuling &&
    typeof currentRuling.whistle_frame_idx === 'number'
  ) {
    effNoFoulF = currentRuling.whistle_frame_idx;
  }

  if (effFoulF !== null) fd.append('foul_frame_idx', String(effFoulF));
  if (effNoFoulF !== null) fd.append('no_foul_frame_idx', String(effNoFoulF));

  try {
    const r = await fetch('/api/add_sample', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.error) {
      msg.innerText = 'Error: ' + d.error;
    } else {
      const nSaved = (typeof d.saved_tubes === 'number') ? d.saved_tubes : ((d.saved_tubes || []).length || 1);
      const wTxt = (d.foul_frame_idx !== null && d.foul_frame_idx !== undefined)
        ? ` | Whistle @ Frame ${d.foul_frame_idx}`
        : '';
      const nfTxt = (d.no_foul_frame_idx !== null && d.no_foul_frame_idx !== undefined)
        ? ` + No-Foul @ Frame ${d.no_foul_frame_idx}`
        : '';
      msg.innerText =
        `Saved ${d.play_id} (${d.class_name}, +${nSaved} tube${nSaved > 1 ? 's' : ''}${wTxt}${nfTxt})! ` +
        `Active dataset: ${d.stats.total_tubes} tubes (${d.stats.real_base_tubes || 0} base + ${d.stats.user_tubes || 0} user).`;
    }
    refreshStatus();
  } catch (err) {
    msg.innerText = 'Failed: ' + err;
  }
}

/* ================= TAB 2: LIVE MODEL FINE-TUNING CHARTS & CONFUSION MATRIX ================= */
let baseDataPollTimer = null;
async function buildBaseDataset() {
  const btn = document.getElementById('buildBaseBtn');
  const stEl = document.getElementById('baseBuildStatus');
  const targetClips = Number(document.getElementById('baseTargetClips').value || 360);
  btn.disabled = true;
  stEl.style.display = 'block';
  stEl.innerText = `Preparing ${targetClips} balanced real NBA base clips...`;

  try {
    const r = await fetch('/api/build_base_dataset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_clips: targetClips, replay_quality: 'sd' })
    });
    const d = await r.json();
    if (d.error) {
      stEl.innerText = 'Error: ' + d.error;
      btn.disabled = false;
      return;
    }
  } catch (err) {
    stEl.innerText = 'Failed: ' + err;
    btn.disabled = false;
    return;
  }

  if (baseDataPollTimer) clearInterval(baseDataPollTimer);
  baseDataPollTimer = setInterval(async () => {
    try {
      const sr = await fetch('/api/base_dataset_status');
      const st = await sr.json();
      const pct = Math.round((st.progress || 0) * 100);
      stEl.innerText = `${st.message} (${pct}%)`;
      await refreshStatus();
      if (!st.running) {
        clearInterval(baseDataPollTimer);
        btn.disabled = false;
      }
    } catch (e) {}
  }, 850);
}

async function seedDemoTubes() {
  document.getElementById('tuneStatus').innerText = 'Generating 24 synthetic 3-class ball-focused tubes...';
  await fetch('/api/seed_demo', { method: 'POST' });
  await refreshStatus();
  document.getElementById('tuneStatus').innerText = 'Synthetic 3-class tubes ready! Click Run Model Fine-Tuning.';
}

function drawLineChart(canvasId, seriesList, yMinFixed, yMaxFixed) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 440, h = cv.clientHeight || 165;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const ctx = cv.getContext('2d');
  ctx.save(); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const ptsCount = Math.max(...seriesList.map(s => s.values.length), 0);
  if (ptsCount === 0) {
    ctx.fillStyle = '#64748b'; ctx.font = '12px system-ui, sans-serif';
    ctx.fillText('Live epoch curves will draw here during training...', 18, h / 2);
    ctx.restore(); return;
  }

  const allVals = seriesList.flatMap(s => s.values);
  const yMin = (yMinFixed !== null) ? yMinFixed : Math.min(...allVals) * 0.92;
  const yMax = (yMaxFixed !== null) ? yMaxFixed : Math.max(yMin + 0.05, Math.max(...allVals) * 1.08);
  const padL = 36, padR = 14, padT = 22, padB = 22;
  const pw = w - padL - padR, ph = h - padT - padB;

  ctx.strokeStyle = 'rgba(148,163,184,0.14)';
  [0, 0.5, 1].forEach(f => {
    const y = padT + ph * (1 - f);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#64748b'; ctx.font = '10px ui-monospace, monospace';
    ctx.fillText((yMin + f * (yMax - yMin)).toFixed(2), 4, y + 3);
  });

  // Legend
  let lx = padL;
  seriesList.forEach(s => {
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, 6, 10, 3);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '10.5px system-ui, sans-serif';
    ctx.fillText(s.label, lx + 14, 11);
    lx += ctx.measureText(s.label).width + 28;
  });

  seriesList.forEach(s => {
    if (!s.values.length) return;
    ctx.strokeStyle = s.color; ctx.lineWidth = 2.2;
    ctx.beginPath();
    s.values.forEach((v, i) => {
      const x = padL + (ptsCount === 1 ? pw / 2 : (i / (ptsCount - 1)) * pw);
      const y = padT + ph * (1 - (v - yMin) / Math.max(1e-6, yMax - yMin));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    s.values.forEach((v, i) => {
      const x = padL + (ptsCount === 1 ? pw / 2 : (i / (ptsCount - 1)) * pw);
      const y = padT + ph * (1 - (v - yMin) / Math.max(1e-6, yMax - yMin));
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
    });
  });
  ctx.restore();
}

function renderConfusionMatrix(cm) {
  if (!Array.isArray(cm) || cm.length !== 3) return;
  const names = ['No Foul', 'Def Foul', 'Off Foul'];
  const maxVal = Math.max(1, ...cm.flat());
  let html = '<table class="cm-table"><thead><tr><th>True \\ Pred</th>' +
    names.map(n => `<th>${n}</th>`).join('') + '</tr></thead><tbody>';
  for (let r = 0; r < 3; r++) {
    const rowSum = Math.max(1, cm[r].reduce((a, b) => a + b, 0));
    html += `<tr><th>${names[r]}</th>`;
    for (let c = 0; c < 3; c++) {
      const val = cm[r][c];
      const pct = Math.round((val / rowSum) * 100);
      const alpha = 0.10 + 0.58 * (val / maxVal);
      const bg = r === c ? `rgba(34, 197, 94, ${alpha.toFixed(2)})` : `rgba(239, 68, 68, ${(alpha * 0.75).toFixed(2)})`;
      html += `<td class="cm-cell" style="background:${bg};">${val}<div style="font-size:10px;color:#cbd5e1;font-weight:500;">${pct}%</div></td>`;
    }
    html += '</tr>';
  }
  html += '</tbody></table>';
  document.getElementById('cmContainer').innerHTML = html;
}

let tunePollTimer = null;
async function startModelTuning() {
  const btn = document.getElementById('tuneBtn');
  btn.disabled = true;
  document.getElementById('tuneProgFill').style.width = '4%';
  const payload = {
    init_mode: document.getElementById('tuneInit').value,
    backbone_arch: document.getElementById('tuneArch').value,
    backbone_mode: document.getElementById('tuneMode').value,
    epochs: Number(document.getElementById('tuneEpochs').value),
    lr: Number(document.getElementById('tuneLr').value),
    focal_gamma: Number(document.getElementById('tuneGamma').value),
    dropout: Number(document.getElementById('tuneDropout').value),
    save_name: document.getElementById('tuneSaveName').value
  };
  const r = await fetch('/api/tune', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
  });
  const d = await r.json();
  if (d.error) {
    document.getElementById('tuneStatus').innerText = 'Error: ' + d.error;
    btn.disabled = false; return;
  }

  tunePollTimer = setInterval(async () => {
    try {
      const sr = await fetch('/api/tune_status');
      const st = await sr.json();
      document.getElementById('tuneStatus').innerText = st.message;
      const totEp = Math.max(1, st.total_epochs || payload.epochs);
      const curEp = st.current_epoch || 0;
      document.getElementById('tuneEpochBadge').innerText = st.running ? `Epoch ${curEp}/${totEp}` : 'Done';
      document.getElementById('tuneProgFill').style.width = `${Math.round((curEp / totEp) * 100)}%`;

      const hist = st.history || [];
      if (hist.length) {
        drawLineChart('lossCanvas', [
          { label: 'Train Loss', color: '#38bdf8', values: hist.map(h => h.train_loss) },
          { label: 'Val Loss', color: '#f59e0b', values: hist.map(h => h.val_loss) }
        ], 0.0, null);
        drawLineChart('f1Canvas', [
          { label: 'Macro F1', color: '#3b82f6', values: hist.map(h => h.val_macro_f1) },
          { label: 'Bal Acc', color: '#a855f7', values: hist.map(h => h.val_balanced_acc ?? h.val_acc) },
          { label: 'Val Acc', color: '#22c55e', values: hist.map(h => h.val_acc) }
        ], 0.0, 1.02);
        const latest = (st.last_result && st.last_result.best_metrics) ? st.last_result.best_metrics : hist[hist.length - 1];
        if (latest && latest.confusion_matrix) renderConfusionMatrix(latest.confusion_matrix);
      }

      if (st.last_result) {
        document.getElementById('tuneJson').innerText = JSON.stringify(st.last_result, null, 2);
        document.getElementById('tuneJsonDrawer').style.display = 'block';
      }
      if (!st.running) {
        clearInterval(tunePollTimer);
        btn.disabled = false;
        document.getElementById('tuneProgFill').style.width = st.error ? '0%' : '100%';
        if (st.saved_name) refreshStatus(st.saved_name);
      }
    } catch (e) {}
  }, 650);
}

window.addEventListener('resize', () => { if (currentRuling) drawTimeline(); });
drawLineChart('lossCanvas', [], 0, 1);
drawLineChart('f1Canvas', [], 0, 1);
refreshStatus();
</script>
</body>
</html>
"""


def _build_tornado_studio_application(default_checkpoint: Optional[str] = None) -> Any:
    import tornado.web

    ensure_data_directories()
    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    prof_preview = get_hardware_profile("auto")

    def _resolve_clip_from_request(handler: Any) -> Tuple[Path, Optional[str], str, str]:
        """Resolve `(video_path, clip_id, clip_label, source_url)` from multipart upload, `clip_id`, or `sample_key`."""
        files = handler.request.files.get("video")
        if files:
            f_info = files[0]
            cid, path, label = _get_or_store_uploaded_clip(f_info["filename"], f_info["body"])
            return path, cid, label, f"/uploads/{path.name}"

        clip_id = handler.get_body_argument("clip_id", "").strip()
        if clip_id:
            found = _resolve_cached_upload(clip_id)
            if found is not None:
                return found[0], clip_id, found[1], f"/uploads/{found[0].name}"

        sample_key = handler.get_body_argument("sample_key", "").strip()
        if sample_key:
            samples = _discover_sample_clips()
            sp = samples.get(sample_key)
            if sp is not None and Path(sp["path"]).exists():
                return Path(sp["path"]), None, str(sp["filename"]), str(sp["url"])

        raise FileNotFoundError("No video file uploaded or valid sample clip selected.")

    class IndexHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.set_header("Cache-Control", "no-store")
            self.write(_LOCAL_STUDIO_HTML)

    class StatusHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            ckpt_p = select_default_checkpoint(
                prof_preview,
                Path(default_checkpoint) if default_checkpoint else None,
            )
            samples_public = [
                {k: v for k, v in item.items() if k != "path"}
                for item in _discover_sample_clips().values()
            ]
            self.write(
                json.dumps(
                    {
                        "status": "ok",
                        "profile": prof_preview.name,
                        "device_label": prof_preview.device_label,
                        "sys_ram_gb": prof_preview.sys_ram_gb,
                        "vram_gb": prof_preview.vram_gb,
                        "checkpoint_loaded": ckpt_p is not None,
                        "checkpoint_name": ckpt_p.name if ckpt_p is not None else "none",
                        "checkpoints": _checkpoint_choices(default_checkpoint),
                        "checkpoint_details": _inspect_checkpoint_summaries(),
                        "tubes_stats": get_tubes_dataset_stats(TUBES_DIR),
                        "samples": samples_public,
                    }
                )
            )

    class SamplesListHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            samples_public = [
                {k: v for k, v in item.items() if k != "path"}
                for item in _discover_sample_clips().values()
            ]
            self.write(json.dumps({"samples": samples_public}))

    class SampleVideoHandler(tornado.web.StaticFileHandler):
        """Byte-range HTTP video streaming for whitelisted sample clips."""

        def initialize(self) -> None:  # type: ignore[override]
            super().initialize(path=str(PROJECT_ROOT))

        @classmethod
        def get_absolute_path(cls, root: str, path: str) -> str:
            key = path.strip("/")
            sp = _discover_sample_clips().get(key)
            if sp is None:
                return str(Path(root) / "__missing_sample__.mp4")
            return str(sp["path"])

        def validate_absolute_path(self, root: str, absolute_path: str) -> Optional[str]:
            target = Path(absolute_path)
            if not target.is_file():
                raise tornado.web.HTTPError(404, "Sample video not found")
            return str(target)

    class FetchDemoClipHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            loop = asyncio.get_running_loop()
            clip_p = await loop.run_in_executor(None, ensure_demo_test_clip)
            if clip_p is None or not clip_p.exists():
                self.set_status(404)
                self.write(json.dumps({"error": "Could not fetch demo clip (offline and no local clips)."}))
                return
            samples = _discover_sample_clips()
            matched = next(
                ({k: v for k, v in s.items() if k != "path"} for s in samples.values() if Path(s["path"]) == clip_p.resolve()),
                None,
            )
            self.write(json.dumps({"ok": True, "sample": matched}))

    class EvalProgressHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            job_id = self.get_query_argument("job_id", "")
            self.write(json.dumps(_get_eval_progress(job_id)))

    class EvaluateHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            job_id = self.get_body_argument("job_id", "").strip()
            try:
                tmp_in, clip_id, clip_label, source_url = _resolve_clip_from_request(self)
            except FileNotFoundError as exc:
                self.set_status(400)
                self.write(json.dumps({"error": str(exc)}))
                return

            ckpt_choice = self.get_body_argument("checkpoint", default_checkpoint or "auto")
            profile_choice = self.get_body_argument("profile", "auto")
            detector_choice = self.get_body_argument("detector", "basketball_yolo11s")
            start_sec = float(self.get_body_argument("start_sec", "0") or 0.0)
            end_sec = float(self.get_body_argument("end_sec", "0") or 0.0)
            sensitivity = float(
                self.get_body_argument("sensitivity", str(DEFAULT_WHISTLE_SENSITIVITY))
                or DEFAULT_WHISTLE_SENSITIVITY
            )
            cb_bias = float(self.get_body_argument("charge_block_bias", "0.0") or 0.0)
            temp_val = float(self.get_body_argument("temperature", "0.0") or 0.0)
            ball_box_scale = float(self.get_body_argument("ball_box_scale", "1.0") or 1.0)
            ball_box_on = self.get_body_argument("ball_box_on", "1") == "1"
            spot_on = self.get_body_argument("spot_on", "1") == "1"
            hud_on = self.get_body_argument("hud_on", "1") == "1"
            play_speed = float(self.get_body_argument("playback_speed", "1.0") or 1.0)

            _set_eval_progress(job_id, 0.06, "Loading AI Referee weights & tracker...", running=True)

            def _run_sync() -> Dict[str, Any]:
                engine = _get_cached_engine(profile_choice, detector_choice, ckpt_choice)
                out_name = f"web_{uuid.uuid4().hex[:8]}_ai_ref.mp4"
                out_path = ANNOTATED_DIR / out_name
                ruling = engine.evaluate_video(
                    video_path=tmp_in,
                    render_annotated=True,
                    output_video_path=out_path,
                    foul_sensitivity=sensitivity,
                    charge_block_bias=cb_bias,
                    temperature_override=(temp_val if temp_val > 0.05 else None),
                    start_sec=start_sec,
                    end_sec=end_sec,
                    ball_box_scale=ball_box_scale,
                    show_ball_box=ball_box_on,
                    show_ball_spotlight=spot_on,
                    show_hud=hud_on,
                    playback_speed=play_speed,
                    progress_callback=(lambda frac, msg: _set_eval_progress(job_id, frac, msg, running=True)),
                )
                return {"out_name": out_name, "ruling": ruling.to_dict()}

            try:
                loop = asyncio.get_running_loop()
                out = await loop.run_in_executor(None, _run_sync)
                _set_eval_progress(job_id, 1.0, "Complete", running=False)
                r_dict = out["ruling"]
                self.write(
                    json.dumps(
                        {
                            "banner_html": _format_ruling_markdown(r_dict),
                            "video_url": f"/annotated/{out['out_name']}",
                            "source_url": source_url,
                            "clip_id": clip_id,
                            "clip_label": clip_label,
                            "ruling": r_dict,
                        }
                    )
                )
            except Exception as exc:
                _set_eval_progress(job_id, 1.0, f"Error: {exc}", running=False)
                logger.exception("Web evaluation failed")
                self.set_status(500)
                self.write(json.dumps({"error": str(exc)}))

    class AddSampleHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            try:
                tmp_in, _, _, _ = _resolve_clip_from_request(self)
            except FileNotFoundError as exc:
                self.set_status(400)
                self.write(json.dumps({"error": str(exc)}))
                return

            cls_id = int(self.get_body_argument("class_id", "1"))
            start_sec = float(self.get_body_argument("start_sec", "0") or 0.0)
            end_sec = float(self.get_body_argument("end_sec", "0") or 0.0)
            ball_box_scale = float(self.get_body_argument("ball_box_scale", "1.0") or 1.0)
            foul_f_raw = self.get_body_argument("foul_frame_idx", "").strip()
            nofoul_f_raw = self.get_body_argument("no_foul_frame_idx", "").strip()
            foul_frame_idx = (
                int(float(foul_f_raw))
                if foul_f_raw not in ("", "null", "none", "undefined") and int(float(foul_f_raw)) >= 0
                else None
            )
            no_foul_frame_idx = (
                int(float(nofoul_f_raw))
                if nofoul_f_raw not in ("", "null", "none", "undefined") and int(float(nofoul_f_raw)) >= 0
                else None
            )

            def _add_sync() -> Dict[str, Any]:
                engine = _get_cached_engine("auto", "basketball_yolo11s", default_checkpoint)
                cached_tr = engine.get_cached_tracking(tmp_in, start_sec, end_sec, ball_box_scale)
                cached_tt = engine.get_cached_track_and_peak_tube(tmp_in, start_sec, end_sec, ball_box_scale)
                return add_labeled_clip_for_tuning(
                    video_path=tmp_in,
                    class_id=cls_id,
                    profile=engine.profile,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    ball_box_scale=ball_box_scale,
                    foul_frame_idx=foul_frame_idx,
                    no_foul_frame_idx=no_foul_frame_idx,
                    shared_tracker=engine.tracker,
                    cached_tracking=cached_tr,
                    cached_track_and_tube=cached_tt,
                )

            try:
                loop = asyncio.get_running_loop()
                res = await loop.run_in_executor(None, _add_sync)
                self.write(json.dumps(res))
            except Exception as exc:
                self.set_status(500)
                self.write(json.dumps({"error": str(exc)}))

    class BuildBaseDatasetHandler(tornado.web.RequestHandler):
        def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            with _BASE_DATA_LOCK:
                if _BASE_DATA_STATE["running"]:
                    self.set_status(409)
                    self.write(json.dumps({"error": "Base dataset build is already running."}))
                    return
                body_params = json.loads(self.request.body.decode("utf-8") or "{}")
                target_clips = int(body_params.get("target_clips") or 360)
                replay_quality = str(body_params.get("replay_quality") or "sd")
                _BASE_DATA_STATE["running"] = True
                _BASE_DATA_STATE["progress"] = 0.03
                _BASE_DATA_STATE["error"] = None
                _BASE_DATA_STATE["message"] = f"Initializing balanced real NBA base dataset ({target_clips} clips)..."

            def _bg_build() -> None:
                try:
                    prof = get_hardware_profile("auto")
                    configure_runtime_environment(prof)

                    def _on_prog(frac: float, msg: str) -> None:
                        _BASE_DATA_STATE["progress"] = round(float(frac), 3)
                        _BASE_DATA_STATE["message"] = msg

                    res = prepare_base_tuning_dataset(
                        profile=prof,
                        target_clips=target_clips,
                        replay_quality=replay_quality,
                        tubes_dir=TUBES_DIR,
                        raw_dir=RAW_DIR,
                        progress_callback=_on_prog,
                    )
                    _BASE_DATA_STATE["last_result"] = res
                    _BASE_DATA_STATE["progress"] = 1.0
                    st = res["stats"]
                    _BASE_DATA_STATE["message"] = (
                        f"Base NBA dataset ready! {st['total_tubes']} active tubes "
                        f"({st['real_base_tubes']} real NBA base + {st['user_tubes']} user-taught)."
                    )
                except Exception as exc:
                    logger.exception("Base dataset build failed")
                    _BASE_DATA_STATE["error"] = str(exc)
                    _BASE_DATA_STATE["message"] = f"Base dataset error: {exc}"
                finally:
                    with _BASE_DATA_LOCK:
                        _BASE_DATA_STATE["running"] = False

            threading.Thread(target=_bg_build, daemon=True).start()
            self.write(json.dumps({"started": True}))

    class BaseDatasetStatusHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            self.write(json.dumps(_BASE_DATA_STATE))

    class SeedDemoHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            loop = asyncio.get_running_loop()
            cnt = await loop.run_in_executor(
                None,
                lambda: generate_synthetic_demo_tubes(num_samples_per_class=8, output_dir=TUBES_DIR),
            )
            self.write(json.dumps({"created": cnt, "stats": get_tubes_dataset_stats(TUBES_DIR)}))

    class TuneHandler(tornado.web.RequestHandler):
        def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            with _TUNE_LOCK:
                if _TUNE_STATE["running"]:
                    self.set_status(409)
                    self.write(json.dumps({"error": "A tuning run is already in progress."}))
                    return
                params = json.loads(self.request.body.decode("utf-8") or "{}")
                epochs_req = int(params.get("epochs") or 8)
                _TUNE_STATE["running"] = True
                _TUNE_STATE["error"] = None
                _TUNE_STATE["current_epoch"] = 0
                _TUNE_STATE["total_epochs"] = epochs_req
                _TUNE_STATE["history"] = []
                _TUNE_STATE["last_result"] = None
                _TUNE_STATE["saved_name"] = None
                _TUNE_STATE["elapsed_sec"] = 0.0
                _TUNE_STATE["message"] = "Initializing model & action-tube dataset..."

            def _bg_train() -> None:
                t_start = time.perf_counter()
                try:
                    arch = str(params.get("backbone_arch") or "swin3d_s")
                    bmode = str(params.get("backbone_mode") or "frozen_cached")
                    epochs = int(params.get("epochs") or 14)
                    lr = float(params.get("lr") or 2.8e-4)
                    gamma = float(params.get("focal_gamma") or 1.35)
                    drop = float(params.get("dropout") or 0.40)
                    max_samples = int(params.get("max_samples") or 0)
                    raw_name = Path(str(params.get("save_name") or "tuned_ai_ref.pt").strip()).name
                    if not raw_name.endswith(".pt"):
                        raw_name += ".pt"

                    prof = get_hardware_profile("auto", backbone_arch=arch)
                    configure_runtime_environment(prof)

                    stats = get_tubes_dataset_stats(TUBES_DIR)
                    if max_samples == 0 and stats.get("real_base_tubes", 0) < 60 and RAW_DIR.exists():
                        local_mp4s = list(RAW_DIR.rglob("*.mp4"))
                        if len(local_mp4s) >= 12:
                            _TUNE_STATE["message"] = "Expanding real NBA base dataset from local data/raw/ clips..."
                            prepare_base_tuning_dataset(
                                profile=prof,
                                target_clips=180,
                                tubes_dir=TUBES_DIR,
                                raw_dir=RAW_DIR,
                                download_missing=False,
                                progress_callback=lambda _f, m: _TUNE_STATE.update({"message": m}),
                            )
                            stats = get_tubes_dataset_stats(TUBES_DIR)

                    if stats["total_tubes"] < 3:
                        _TUNE_STATE["message"] = "No tubes found — generating synthetic 3-class tubes first..."
                        generate_synthetic_demo_tubes(num_samples_per_class=8, output_dir=TUBES_DIR)

                    init_ckpt = select_default_checkpoint(prof) if params.get("init_mode") == "warm" else None

                    def _on_epoch(rec: Dict[str, Any]) -> None:
                        _TUNE_STATE["current_epoch"] = int(rec["epoch"])
                        _TUNE_STATE["total_epochs"] = int(rec["total_epochs"])
                        _TUNE_STATE["history"] = [*_TUNE_STATE["history"], rec]
                        _TUNE_STATE["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
                        _TUNE_STATE["message"] = (
                            f"Epoch {rec['epoch']}/{rec['total_epochs']} | "
                            f"Train Loss: {rec['train_loss']:.4f} | Val Acc: {rec['val_acc'] * 100:.1f}% | "
                            f"Val Macro-F1: {rec['val_macro_f1']:.3f}"
                        )
                        _TUNE_STATE["last_result"] = rec

                    out = train_ai_referee(
                        profile=prof,
                        tubes_dir=TUBES_DIR,
                        checkpoint_path=WEIGHTS_DIR / raw_name,
                        local_lite_path=None,
                        init_from_checkpoint=init_ckpt,
                        epochs=epochs,
                        learning_rate=lr,
                        backbone_arch=arch,
                        backbone_mode=bmode,
                        focal_gamma=gamma,
                        dropout=drop,
                        max_samples=max_samples,
                        progress_callback=_on_epoch,
                    )
                    _invalidate_engine_cache()
                    bm = out["best_metrics"]
                    _TUNE_STATE["last_result"] = out
                    _TUNE_STATE["history"] = out.get("history", _TUNE_STATE["history"])
                    _TUNE_STATE["saved_name"] = raw_name
                    _TUNE_STATE["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
                    _TUNE_STATE["message"] = (
                        f"Completed in {_TUNE_STATE['elapsed_sec']:.1f}s! Saved weights/{raw_name} "
                        f"(Best Acc: {bm.get('val_acc', 0) * 100:.1f}%, Macro-F1: {bm.get('val_macro_f1', 0):.3f}) — active in Tab 1!"
                    )
                except Exception as exc:
                    logger.exception("Background tuning failed")
                    _TUNE_STATE["error"] = str(exc)
                    _TUNE_STATE["message"] = f"Tuning error: {exc}"
                finally:
                    with _TUNE_LOCK:
                        _TUNE_STATE["running"] = False

            threading.Thread(target=_bg_train, daemon=True).start()
            self.write(json.dumps({"started": True}))

    class TuneStatusHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            self.write(json.dumps(_TUNE_STATE))

    return tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/status", StatusHandler),
            (r"/api/samples", SamplesListHandler),
            (r"/api/fetch_demo_clip", FetchDemoClipHandler),
            (r"/api/eval_progress", EvalProgressHandler),
            (r"/api/evaluate", EvaluateHandler),
            (r"/api/add_sample", AddSampleHandler),
            (r"/api/build_base_dataset", BuildBaseDatasetHandler),
            (r"/api/base_dataset_status", BaseDatasetStatusHandler),
            (r"/api/seed_demo", SeedDemoHandler),
            (r"/api/tune", TuneHandler),
            (r"/api/tune_status", TuneStatusHandler),
            (r"/samples/(.*)", SampleVideoHandler),
            (r"/uploads/(.*)", tornado.web.StaticFileHandler, {"path": str(_UPLOAD_DIR)}),
            (r"/annotated/(.*)", tornado.web.StaticFileHandler, {"path": str(ANNOTATED_DIR)}),
        ]
    )


def _launch_studio_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    default_checkpoint: Optional[str] = None,
    open_browser: bool = True,
    non_blocking: bool = False,
) -> str:
    """Launch the AI Referee Studio Tornado server (blocking on CLI, background daemon in Colab/Jupyter)."""
    global _BG_SERVER_INFO
    import tornado.httpserver

    app = _build_tornado_studio_application(default_checkpoint=default_checkpoint)
    prof_preview = get_hardware_profile("auto")
    ckpt_p = select_default_checkpoint(prof_preview)
    ckpt_msg = ckpt_p.name if ckpt_p is not None else "Pretrained Baseline"

    if non_blocking:
        with _BG_SERVER_LOCK:
            if _BG_SERVER_INFO is not None:
                url = str(_BG_SERVER_INFO["url"])
                actual_port = int(_BG_SERVER_INFO["port"])
            else:
                actual_port = _find_available_port(host, port)
                url_host = "127.0.0.1" if host == "0.0.0.0" else host
                url = f"http://{url_host}:{actual_port}"
                ready_evt = threading.Event()

                def _bg_loop() -> None:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    server = tornado.httpserver.HTTPServer(app, max_buffer_size=512 * 1024 * 1024)
                    server.listen(actual_port, address=host)
                    ready_evt.set()
                    loop.run_forever()

                t = threading.Thread(target=_bg_loop, daemon=True, name="ai-ref-studio-server")
                t.start()
                ready_evt.wait(timeout=5.0)
                _BG_SERVER_INFO = {"port": actual_port, "url": url, "thread": t}

        logger.info("AI Referee Studio running in background at %s | Model: %s | Device: %s", url, ckpt_msg, prof_preview.device_label)
        if is_running_in_colab():
            try:
                from google.colab import output as colab_output  # type: ignore[import-not-found]
                from IPython.display import HTML, display

                proxy_url = colab_output.eval_js(f"google.colab.kernel.proxyPort({actual_port})")
                display(
                    HTML(
                        f"<div style='margin:8px 0 12px 0;padding:12px 16px;border-radius:10px;"
                        f"background:#101829;border:1px solid #2b4470;color:#e2e8f0;font-family:system-ui,sans-serif;'>"
                        f"<b>AI Referee Studio Live on Colab:</b> "
                        f"<a href='{proxy_url}' target='_blank' style='color:#38bdf8;font-weight:700;'>"
                        f"Open Full-Screen Studio in New Tab &rarr;</a></div>"
                    )
                )
                colab_output.serve_kernel_port_as_iframe(actual_port, height=860)
                return str(proxy_url)
            except Exception as exc:
                logger.debug("Colab iframe proxy fallback (%s)", exc)
        return url

    actual_port = _find_available_port(host, port)
    url_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{url_host}:{actual_port}"

    async def _serve_forever() -> None:
        server = tornado.httpserver.HTTPServer(app, max_buffer_size=512 * 1024 * 1024)
        server.listen(actual_port, address=host)
        logger.info("AI Referee Studio live at %s | Model: %s | Device: %s", url, ckpt_msg, prof_preview.device_label)
        if open_browser and not is_running_in_colab():
            try:
                webbrowser.open(url)
            except Exception:
                pass
        await asyncio.Event().wait()

    try:
        asyncio.run(_serve_forever())
    except KeyboardInterrupt:
        logger.info("Shutting down AI Referee Studio.")
    return url


def launch_web_app(
    host: str = "127.0.0.1",
    port: int = 7860,
    share: Optional[bool] = None,
    checkpoint_path: Optional[str] = None,
    open_browser: bool = True,
    non_blocking: Optional[bool] = None,
    prefer_gradio: bool = False,
) -> str:
    """
    Launch the AI Referee Studio Web Interface:
      - Uses the unified Broadcast VAR Studio server by default (instant startup, zero Gradio/HF version conflicts,
        full interactive contact timeline, side-by-side sync replay, and non-blocking Colab iframe embedding).
      - Uses Gradio only when `prefer_gradio=True` or `share=True` is explicitly requested (with automatic
        fallback to the Studio server if Gradio is unavailable).
    """
    ensure_data_directories()
    in_colab = is_running_in_colab()
    in_notebook = in_colab or ("ipykernel" in sys.modules)
    eff_non_blocking = in_notebook if non_blocking is None else bool(non_blocking)

    if prefer_gradio or (share is True):
        try:
            import gradio as gr

            try:
                gr.close_all()
            except Exception:
                pass
            demo = build_gradio_interface(default_checkpoint=checkpoint_path)
            effective_port = None if in_colab else _find_available_port(host, port)
            _, local_u, share_u = demo.launch(
                server_name=host,
                server_port=effective_port,
                share=bool(share) if share is not None else in_colab,
                inbrowser=(open_browser and not in_notebook),
                prevent_thread_lock=eff_non_blocking,
            )
            return str(share_u or local_u or "")
        except Exception as exc:
            logger.warning("Gradio unavailable (%s); launching built-in AI Referee Studio server instead.", exc)

    return _launch_studio_server(
        host=host,
        port=port,
        default_checkpoint=checkpoint_path,
        open_browser=open_browser,
        non_blocking=eff_non_blocking,
    )
