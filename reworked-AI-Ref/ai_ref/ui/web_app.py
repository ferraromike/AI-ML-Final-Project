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
    color = CLASS_HEX_COLORS.get(cls_id, "#22c55e")
    ckpt_note = (
        f"ACTIVE WEIGHTS: <b>{ruling_dict.get('checkpoint_name')}</b> "
        f"({ruling_dict.get('backbone_arch', 'swin3d_s').upper()} &bull; DETECTOR: {ruling_dict.get('detector_used')})"
        if ruling_dict.get("checkpoint_loaded")
        else f"PRETRAINED BASELINE ({ruling_dict.get('backbone_arch', 'swin3d_s').upper()} — fine-tune in Lab 02 for calibrated weights)"
    )
    probs = ruling_dict.get("probabilities", {})
    p_no = float(probs.get("no_foul", 0.0)) * 100.0
    p_def = float(probs.get("defensive_foul", 0.0)) * 100.0
    p_off = float(probs.get("offensive_foul", 0.0)) * 100.0
    foul_prob = p_def + p_off
    win_conf = float(ruling_dict.get("confidence", 0.0)) * 100.0
    ruling_conf_pct = (
        float(ruling_dict["ruling_confidence"]) * 100.0
        if "ruling_confidence" in ruling_dict
        else (p_no if cls_id == 0 else foul_prob)
    )
    grade = str(
        ruling_dict.get("review_grade")
        or (
            "CALL CONFIRMED"
            if ruling_conf_pct >= 58.0
            else ("CALL STANDS" if ruling_conf_pct >= 46.0 else "MARGINAL — FLOOR OFFICIAL REVIEW")
        )
    )
    primary_line = (
        f"CLEAN CONTEST PROBABILITY: <b>{p_no:.1f}%</b>"
        if cls_id == 0
        else f"FOUL PROBABILITY: <b>{foul_prob:.1f}%</b> &bull; WINNING CALL CONF: <b>{win_conf:.1f}%</b>"
    )
    v_attn = ruling_dict.get("view_attention_weights") or []
    attn_str = (
        f" &bull; VARS ATTN: <b>[{' / '.join(f'{w * 100:.0f}%' for w in v_attn)}]</b>"
        if len(v_attn) > 1
        else ""
    )

    return (
        f"<div style='padding:16px 20px;border-radius:10px;border-left:5px solid {color};"
        f"background:linear-gradient(135deg,#0f172a 0%,#0a101d 100%);border-top:1px solid #1e293b;"
        f"border-right:1px solid #1e293b;border-bottom:1px solid #1e293b;color:#f1f5f9;"
        f"font-family:Inter,-apple-system,BlinkMacSystemFont,system-ui,sans-serif;font-variant-numeric:tabular-nums;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;"
        f"font-size:10.5px;text-transform:uppercase;letter-spacing:0.12em;color:#94a3b8;font-weight:800;'>"
        f"<span>OFFICIAL VARS RECOMMENDATION // NBA RULE 12B &bull; {ruling_dict['profile_used'].upper()} ({ruling_dict['device_used']})</span>"
        f"<span style='padding:2px 8px;border-radius:4px;background:rgba(15,23,42,0.9);border:1px solid {color};color:{color};'>{grade}</span>"
        f"</div>"
        f"<div style='font-size:22px;font-weight:900;color:{color};margin:6px 0 4px 0;letter-spacing:-0.01em;'>"
        f"{ruling_dict['predicted_display_call']}"
        f"</div>"
        f"<div style='font-size:12.5px;color:#e2e8f0;margin-bottom:7px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;'>"
        f"{primary_line}"
        f"</div>"
        f"<div style='font-size:12.5px;color:#38bdf8;margin-bottom:6px;'>"
        f"BALL LOCK BOX: <b>{ruling_dict.get('ball_box_side', 0)}px</b> &nbsp;|&nbsp; "
        f"<span style='color:#fbbf24;'>BODIES IN BOX @ WHISTLE: <b>{ruling_dict.get('bodies_in_ball_box', 0)}</b></span>"
        f"{attn_str}"
        f"</div>"
        f"<div style='font-size:12.5px;color:#cbd5e1;margin-bottom:8px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;'>"
        f"NO FOUL (VERTICALITY): <b>{p_no:.1f}%</b> &bull; DEFENSIVE ON-BALL: <b>{p_def:.1f}%</b> &bull; OFFENSIVE CHARGE/PUSH: <b>{p_off:.1f}%</b>"
        f"</div>"
        f"<div style='font-size:11.5px;color:#94a3b8;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;'>"
        f"WHISTLE IMPACT @ <b>{ruling_dict['whistle_timestamp_sec']:.2f}s</b> "
        f"(FRM {ruling_dict['whistle_frame_idx']:04d}) &bull; "
        f"CONTACT: <b>{ruling_dict['peak_contact_score']:.2f}</b> &bull; "
        f"BALL LOCK: <b>{ruling_dict['ball_detection_rate'] * 100:.0f}%</b> &bull; "
        f"LATENCY: <b>{ruling_dict['latency_sec']:.2f}s</b><br/>"
        f"<span style='font-size:10.5px;color:#64748b;'>{ckpt_note}</span>"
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
<title>NBA REPLAY CENTER // VARS CO-PILOT — Secaucus Rule 12 Review &amp; Calibration Console</title>
<style>
  :root {
    --canvas: #05080F;
    --deck: #0A101D;
    --card: #0F172A;
    --card-elev: #131E33;
    --surface: #070B14;
    --border: #1E293B;
    --border-hi: #334155;
    --border-glow: #38BDF8;
    --accent: #0EA5E9;
    --accent-cobalt: #2563EB;
    --cyan: #06B6D4;
    --cyan-hi: #38BDF8;
    --green: #10B981;
    --green-hi: #22C55E;
    --crimson: #F43F5E;
    --red: #EF4444;
    --amber: #F59E0B;
    --text: #F8FAFC;
    --text-sec: #CBD5E1;
    --muted: #94A3B8;
    --dim: #64748B;
    --sans: "Inter", "SF Pro Display", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --mono: "JetBrains Mono", "SF Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background-color: var(--canvas);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    line-height: 1.42;
    -webkit-font-smoothing: antialiased;
  }
  body {
    background-image:
      radial-gradient(1200px 420px at 14% -6%, rgba(14, 165, 233, 0.10), transparent 62%),
      radial-gradient(960px 380px at 88% -8%, rgba(244, 63, 94, 0.08), transparent 58%),
      linear-gradient(rgba(30, 41, 59, 0.22) 1px, transparent 1px),
      linear-gradient(90deg, rgba(30, 41, 59, 0.22) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
    padding-bottom: 42px;
  }
  .tabular {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }

  /* ================= TOP SECAUCUS BROADCAST TELEMETRY BAR ================= */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 60;
    background: rgba(5, 8, 15, 0.94);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-bottom: 1px solid var(--border-hi);
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.55);
  }
  .topbar-accent-line {
    height: 3px;
    background: linear-gradient(90deg, #1D4ED8 0%, #0EA5E9 38%, #F43F5E 72%, #F59E0B 100%);
  }
  .topbar-inner {
    max-width: 1540px;
    margin: 0 auto;
    padding: 10px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 13px;
  }
  .brand-crest {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    width: 46px;
    height: 42px;
    border-radius: 7px;
    background: linear-gradient(155deg, #0F172A 0%, #0A101D 100%);
    border: 1px solid #334155;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.08), 0 4px 14px rgba(0,0,0,0.45);
    position: relative;
    overflow: hidden;
  }
  .brand-crest::before {
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0; width: 4px;
    background: linear-gradient(180deg, #2563EB 0%, #2563EB 50%, #F43F5E 50%, #F43F5E 100%);
  }
  .crest-top {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 900;
    letter-spacing: 0.08em;
    color: #F8FAFC;
    line-height: 1.05;
  }
  .crest-sub {
    font-family: var(--mono);
    font-size: 8.5px;
    font-weight: 800;
    letter-spacing: 0.12em;
    color: var(--cyan-hi);
    margin-top: 2px;
  }
  .brand-title {
    margin: 0;
    font-size: 16.5px;
    font-weight: 900;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    gap: 9px;
    flex-wrap: wrap;
  }
  .brand-slash { color: var(--crimson); font-weight: 900; }
  .secaucus-badge {
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 0.12em;
    padding: 2px 7px;
    border-radius: 4px;
    background: rgba(6, 182, 212, 0.14);
    color: var(--cyan-hi);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .brand-sub {
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.09em;
    color: var(--muted);
    text-transform: uppercase;
    margin-top: 2px;
  }

  .telemetry-bar-right {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .led-strip {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .led-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: var(--deck);
    border: 1px solid var(--border-hi);
    padding: 5px 10px;
    border-radius: 6px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 10.5px;
    font-weight: 700;
    color: var(--text-sec);
    letter-spacing: 0.03em;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.03);
  }
  .led-pill .pill-k {
    color: var(--dim);
    font-weight: 800;
    letter-spacing: 0.07em;
  }
  .led-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--green-hi);
    box-shadow: 0 0 8px var(--green-hi);
    flex-shrink: 0;
  }
  .led-dot.cyan { background: var(--cyan-hi); box-shadow: 0 0 8px var(--cyan-hi); }
  .led-dot.amber { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .led-dot.crimson { background: var(--crimson); box-shadow: 0 0 8px var(--crimson); }

  .mode-tabs-bar {
    max-width: 1540px;
    margin: 0 auto;
    padding: 0 22px 9px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .nav-tabs {
    display: inline-flex;
    background: var(--deck);
    padding: 3px;
    border-radius: 7px;
    border: 1px solid var(--border-hi);
    gap: 4px;
  }
  .tab-btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    padding: 6px 14px;
    border-radius: 5px;
    cursor: pointer;
    font-family: var(--mono);
    font-weight: 800;
    font-size: 11px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    transition: all 0.14s ease;
  }
  .tab-btn:hover { color: #FFFFFF; background: rgba(30, 41, 59, 0.5); }
  .tab-btn.active {
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.22) 0%, rgba(37, 99, 235, 0.28) 100%);
    color: #FFFFFF;
    border-color: rgba(56, 189, 248, 0.55);
    box-shadow: 0 0 14px rgba(14, 165, 233, 0.20);
  }
  .desk-clock-tag {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 10.5px;
    color: var(--dim);
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }

  /* ================= MAIN WORKSPACE GRID ================= */
  .wrap {
    max-width: 1540px;
    margin: 16px auto 0 auto;
    padding: 0 22px;
  }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .studio-grid {
    display: grid;
    grid-template-columns: 396px minmax(0, 1fr);
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 1120px) {
    .studio-grid { grid-template-columns: 1fr; }
  }

  /* ================= RACK MODULES & CARDS ================= */
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 14px 16px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.03);
    position: relative;
  }
  .card + .card { margin-top: 12px; }
  .card-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 8px;
    margin-bottom: 10px;
    border-bottom: 1px solid rgba(51, 65, 85, 0.45);
  }
  .sec-title {
    font-family: var(--mono);
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.11em;
    color: var(--cyan-hi);
    font-weight: 800;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .sec-title::before {
    content: "";
    display: inline-block;
    width: 3px;
    height: 11px;
    border-radius: 1px;
    background: var(--cyan-hi);
  }
  .badge-mini {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 10.5px;
    color: var(--muted);
    background: var(--deck);
    padding: 2px 8px;
    border-radius: 4px;
    border: 1px solid var(--border-hi);
    font-weight: 700;
  }

  /* Dropzone & Sample Matrix */
  .dropzone {
    border: 1px dashed var(--border-hi);
    border-radius: 7px;
    background: var(--deck);
    padding: 13px 12px;
    text-align: center;
    cursor: pointer;
    transition: all 0.15s ease;
    position: relative;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--cyan-hi);
    background: rgba(14, 165, 233, 0.08);
  }
  .dropzone input[type=file] {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
    width: 100%;
    height: 100%;
  }
  .dz-title {
    font-size: 12.5px;
    font-weight: 800;
    letter-spacing: 0.02em;
    color: #E2E8F0;
  }
  .dz-sub {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--dim);
    margin-top: 3px;
  }
  .active-clip-bar {
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-top: 8px;
    padding: 6px 10px;
    border-radius: 6px;
    background: rgba(14, 165, 233, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.38);
    font-size: 11.5px;
    color: #BAE6FD;
  }
  .active-clip-bar.show { display: flex; }
  .clip-name-trunc {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-family: var(--mono);
    font-weight: 700;
  }

  .samples-wrap { margin-top: 10px; }
  .samples-lbl {
    font-family: var(--mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    font-weight: 700;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .sample-chips { display: flex; flex-wrap: wrap; gap: 5px; }
  .chip {
    background: var(--deck);
    color: var(--text-sec);
    border: 1px solid var(--border-hi);
    padding: 5px 9px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.13s ease;
  }
  .chip:hover {
    border-color: var(--cyan-hi);
    color: #FFFFFF;
    background: #132038;
  }
  .chip.selected {
    background: rgba(14, 165, 233, 0.22);
    border-color: var(--cyan-hi);
    color: #FFFFFF;
    box-shadow: 0 0 10px rgba(14, 165, 233, 0.18);
  }

  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
  label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11.5px;
    color: var(--text-sec);
    margin-top: 8px;
    margin-bottom: 4px;
    font-weight: 600;
  }
  .val-pill {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    color: var(--cyan-hi);
    background: var(--deck);
    border: 1px solid var(--border-hi);
    padding: 1px 6px;
    border-radius: 4px;
    font-weight: 800;
  }
  input[type=number], input[type=text], select {
    width: 100%;
    background: var(--deck);
    color: #F8FAFC;
    border: 1px solid var(--border-hi);
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 12px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    outline: none;
    transition: border-color 0.15s;
  }
  select { font-family: var(--sans); font-weight: 600; }
  input[type=number]:focus, input[type=text]:focus, select:focus {
    border-color: var(--cyan-hi);
  }
  input[type=range] {
    width: 100%;
    accent-color: var(--cyan-hi);
    margin: 3px 0;
    cursor: pointer;
  }

  .trim-helpers { display: flex; gap: 5px; margin-top: 6px; }
  .mini-btn {
    flex: 1;
    background: var(--deck);
    color: #93C5FD;
    border: 1px solid var(--border-hi);
    border-radius: 5px;
    padding: 4px 7px;
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    cursor: pointer;
    transition: all 0.13s;
  }
  .mini-btn:hover { background: #16243D; border-color: var(--cyan-hi); color: #FFFFFF; }

  .btn-primary {
    width: 100%;
    padding: 11px 15px;
    background: linear-gradient(135deg, #0284C7 0%, #2563EB 55%, #1D4ED8 100%);
    color: #FFFFFF;
    font-family: var(--mono);
    font-weight: 800;
    font-size: 12.5px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border: 1px solid rgba(56, 189, 248, 0.5);
    border-radius: 7px;
    cursor: pointer;
    box-shadow: 0 6px 20px rgba(14, 165, 233, 0.28);
    transition: transform 0.12s ease, box-shadow 0.15s ease, opacity 0.15s;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
  }
  .btn-primary:hover:not(:disabled) {
    transform: translateY(-1px);
    box-shadow: 0 8px 26px rgba(14, 165, 233, 0.44);
  }
  .btn-primary:disabled { opacity: 0.55; cursor: wait; }

  .btn-secondary {
    width: 100%;
    padding: 8px 11px;
    background: #132038;
    color: #E0F2FE;
    border: 1px solid #2B426B;
    border-radius: 6px;
    font-family: var(--mono);
    font-weight: 800;
    font-size: 11px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    cursor: pointer;
    transition: all 0.14s;
  }
  .btn-secondary:hover:not(:disabled) {
    background: #1A2C4E;
    border-color: var(--cyan-hi);
    color: #FFFFFF;
  }
  .btn-rerender {
    display: none;
    margin-top: 10px;
    background: rgba(245, 158, 11, 0.15);
    border: 1px solid rgba(245, 158, 11, 0.55);
    color: #FDE68A;
  }
  .btn-rerender.show { display: block; }

  .toggle-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .tpill {
    display: flex;
    align-items: center;
    gap: 6px;
    background: var(--deck);
    border: 1px solid var(--border-hi);
    padding: 5px 9px;
    border-radius: 5px;
    font-size: 11px;
    color: var(--text-sec);
    cursor: pointer;
    user-select: none;
    font-weight: 600;
    margin: 0;
  }
  .tpill input { margin: 0; accent-color: var(--cyan-hi); }

  /* ================= PIPELINE EXECUTION PROGRESS BAR ================= */
  .progress-card {
    display: none;
    margin-bottom: 12px;
    padding: 12px 15px;
    border-radius: 8px;
    background: var(--deck);
    border: 1px solid rgba(56, 189, 248, 0.45);
    box-shadow: 0 0 24px rgba(14, 165, 233, 0.14);
  }
  .progress-card.show { display: block; }
  .prog-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    font-weight: 700;
    color: #E2E8F0;
  }
  .prog-track {
    height: 6px;
    background: #04070D;
    border-radius: 999px;
    overflow: hidden;
    margin: 8px 0;
    border: 1px solid var(--border);
  }
  .prog-fill {
    height: 100%;
    width: 8%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2563EB, #06B6D4, #10B981);
    transition: width 0.25s ease;
  }
  .prog-steps {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    font-family: var(--mono);
    font-size: 10px;
    color: var(--dim);
  }
  .pstep {
    padding: 4px 6px;
    border-radius: 4px;
    background: var(--surface);
    border: 1px solid var(--border);
    text-align: center;
    font-weight: 700;
    letter-spacing: 0.03em;
  }
  .pstep.active {
    border-color: var(--cyan-hi);
    color: #E0F2FE;
    background: rgba(14, 165, 233, 0.15);
  }
  .pstep.done {
    border-color: rgba(16, 185, 129, 0.45);
    color: #6EE7B7;
  }

  /* ================= OFFICIAL NBA RULE 12 VERDICT BANNER ================= */
  .ruling-hero {
    border-radius: 9px;
    padding: 15px 18px;
    background: linear-gradient(145deg, #0F172A 0%, #0A101D 100%);
    border: 1px solid var(--border-hi);
    border-left: 5px solid var(--cyan-hi);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.42);
    transition: border-color 0.18s ease;
  }
  .hero-eyebrow {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(51, 65, 85, 0.45);
  }
  .hero-banner-kicker {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-family: var(--mono);
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.11em;
    color: #E2E8F0;
    font-weight: 800;
  }
  .rule12-chip {
    background: rgba(244, 63, 94, 0.16);
    border: 1px solid rgba(244, 63, 94, 0.45);
    color: #FDA4AF;
    padding: 2px 7px;
    border-radius: 4px;
    font-size: 9.5px;
    letter-spacing: 0.12em;
  }
  .hero-badges-right {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .grade-badge {
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 900;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    padding: 3px 9px;
    border-radius: 4px;
    background: rgba(30, 41, 59, 0.8);
    border: 1px solid var(--border-hi);
    color: var(--muted);
  }
  .grade-badge.confirmed {
    background: rgba(16, 185, 129, 0.16);
    border-color: rgba(34, 197, 94, 0.6);
    color: #6EE7B7;
    box-shadow: 0 0 12px rgba(16, 185, 129, 0.2);
  }
  .grade-badge.stands {
    background: rgba(245, 158, 11, 0.16);
    border-color: rgba(245, 158, 11, 0.6);
    color: #FCD34D;
  }
  .grade-badge.marginal {
    background: rgba(244, 63, 94, 0.15);
    border-color: rgba(244, 63, 94, 0.55);
    color: #FDA4AF;
  }
  .live-cal-tag {
    display: none;
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 3px 8px;
    border-radius: 4px;
    background: rgba(245, 158, 11, 0.18);
    color: #FDE68A;
    border: 1px solid rgba(245, 158, 11, 0.5);
  }
  .live-cal-tag.show { display: inline-block; }

  .hero-main {
    display: flex;
    align-items: stretch;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin: 11px 0 12px 0;
  }
  .hero-verdict-left {
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 4px;
    min-width: 240px;
    flex: 1;
  }
  .hero-call {
    font-size: 23px;
    font-weight: 900;
    letter-spacing: 0.01em;
    text-transform: uppercase;
    line-height: 1.15;
  }
  .hero-primary-strip {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    font-weight: 700;
    color: var(--text-sec);
    letter-spacing: 0.04em;
  }
  .hero-conf-box {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    justify-content: center;
    background: var(--surface);
    border: 1px solid var(--border-hi);
    border-radius: 7px;
    padding: 7px 13px;
    min-width: 176px;
  }
  .hero-conf-lbl {
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .hero-conf {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 24px;
    font-weight: 900;
    line-height: 1.15;
    color: var(--cyan-hi);
  }
  .hero-conf-sub {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 10px;
    color: var(--dim);
    font-weight: 700;
  }

  .prob-bars {
    display: grid;
    gap: 6px;
    background: rgba(5, 8, 15, 0.55);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 9px 11px;
  }
  .pbar-row {
    display: grid;
    grid-template-columns: 214px 1fr 62px;
    align-items: center;
    gap: 10px;
    padding: 3px 6px;
    border-radius: 5px;
    transition: background 0.15s ease;
  }
  .pbar-row.winning {
    background: rgba(255, 255, 255, 0.04);
  }
  @media (max-width: 640px) {
    .pbar-row { grid-template-columns: 140px 1fr 54px; }
  }
  .pbar-lbl {
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.05em;
    color: var(--text-sec);
    text-transform: uppercase;
  }
  .pbar-row.winning .pbar-lbl { color: #FFFFFF; }
  .pbar-track {
    height: 9px;
    background: #04070D;
    border-radius: 3px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .pbar-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.16s ease;
  }
  .pbar-pct {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    font-weight: 800;
    text-align: right;
    color: #E2E8F0;
  }

  .vars-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid rgba(51, 65, 85, 0.45);
    font-size: 11px;
    color: var(--muted);
    align-items: center;
    justify-content: space-between;
  }
  .vars-pills-left { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .vpill {
    background: var(--surface);
    border: 1px solid var(--border-hi);
    padding: 2px 8px;
    border-radius: 4px;
    color: #BAE6FD;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 10.5px;
    font-weight: 700;
  }

  /* ================= SECAUCUS BROADCAST MONITOR DECK ================= */
  .monitor-deck {
    margin-top: 12px;
    background: var(--deck);
    border: 1px solid var(--border-hi);
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.52);
  }
  .monitor-bezel {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 8px 13px;
    background: linear-gradient(180deg, #111A2E 0%, #0A101D 100%);
    border-bottom: 1px solid var(--border-hi);
  }
  .bezel-left {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .tally-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 8px;
    border-radius: 4px;
    background: #05080F;
    border: 1px solid var(--border-hi);
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 900;
    letter-spacing: 0.10em;
    color: #E2E8F0;
  }
  .smpte-box {
    display: inline-flex;
    align-items: baseline;
    gap: 7px;
    padding: 3px 10px;
    border-radius: 4px;
    background: #03050A;
    border: 1px solid #283A5E;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }
  .smpte-tc {
    font-size: 12.5px;
    font-weight: 900;
    letter-spacing: 0.06em;
    color: #38BDF8;
  }
  .smpte-sec {
    font-size: 10.5px;
    font-weight: 700;
    color: var(--muted);
  }
  .frame-box {
    padding: 3px 9px;
    border-radius: 4px;
    background: #03050A;
    border: 1px solid var(--border-hi);
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    font-weight: 800;
    color: #FCD34D;
    letter-spacing: 0.04em;
  }
  .fps-badge {
    padding: 3px 7px;
    border-radius: 4px;
    background: rgba(30, 41, 59, 0.75);
    border: 1px solid var(--border-hi);
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 10px;
    font-weight: 800;
    color: var(--text-sec);
  }
  .bezel-right {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .view-modes {
    display: inline-flex;
    background: #05080F;
    padding: 2px;
    border-radius: 6px;
    border: 1px solid var(--border-hi);
    gap: 2px;
  }
  .vm-btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    padding: 4px 9px;
    border-radius: 4px;
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    cursor: pointer;
    transition: all 0.13s;
  }
  .vm-btn:hover { color: #FFFFFF; }
  .vm-btn.active {
    background: #172744;
    color: #FFFFFF;
    border-color: rgba(56, 189, 248, 0.45);
  }

  .video-stage-pad {
    padding: 10px 12px 0 12px;
  }
  .video-grid { display: grid; grid-template-columns: 1fr; gap: 10px; }
  .video-grid.dual { grid-template-columns: 1fr 1fr; }
  @media (max-width: 820px) { .video-grid.dual { grid-template-columns: 1fr; } }
  .vid-box {
    position: relative;
    background: #020408;
    border-radius: 7px;
    overflow: hidden;
    border: 1px solid #22304A;
    min-height: 280px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: inset 0 0 30px rgba(0, 0, 0, 0.85);
  }
  .vid-tag {
    position: absolute;
    top: 8px;
    left: 8px;
    z-index: 5;
    background: rgba(5, 8, 15, 0.86);
    border: 1px solid rgba(56, 189, 248, 0.4);
    color: #E0F2FE;
    padding: 3px 8px;
    border-radius: 4px;
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 0.09em;
    pointer-events: none;
  }
  .vid-tag.iso {
    border-color: rgba(148, 163, 184, 0.4);
    color: #CBD5E1;
  }
  video {
    width: 100%;
    max-height: 520px;
    display: block;
    background: #000;
  }
  .empty-stage {
    padding: 54px 24px;
    text-align: center;
    color: var(--muted);
    max-width: 480px;
  }
  .empty-stage-kicker {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.14em;
    color: var(--cyan-hi);
    text-transform: uppercase;
    margin-bottom: 6px;
  }

  /* ================= JOG / SHUTTLE TRANSPORT & HOTKEY LEGEND ================= */
  .transport-deck {
    margin: 10px 12px 0 12px;
    border-radius: 7px;
    background: #060A13;
    border: 1px solid var(--border-hi);
    overflow: hidden;
  }
  .transport-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 8px 10px;
  }
  .t-group {
    display: flex;
    align-items: center;
    gap: 4px;
    flex-wrap: wrap;
  }
  .t-btn {
    background: #0F172A;
    color: #E2E8F0;
    border: 1px solid #283854;
    padding: 5px 9px;
    border-radius: 5px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.03em;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .t-btn:hover {
    background: #1A2947;
    border-color: var(--cyan-hi);
    color: #FFFFFF;
  }
  .t-btn.play-toggle {
    min-width: 106px;
    background: #15233E;
    border-color: #3B5998;
    color: #FFFFFF;
  }
  .t-btn.play-toggle.playing {
    background: rgba(16, 185, 129, 0.20);
    border-color: rgba(34, 197, 94, 0.65);
    color: #6EE7B7;
  }
  .t-btn.active {
    background: rgba(14, 165, 233, 0.24);
    border-color: var(--cyan-hi);
    color: #FFFFFF;
  }
  .t-btn.whistle-btn {
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.26) 0%, rgba(245, 158, 11, 0.24) 100%);
    border-color: rgba(244, 63, 94, 0.72);
    color: #FFE4E6;
    padding: 5px 12px;
    box-shadow: 0 0 14px rgba(244, 63, 94, 0.22);
  }
  .t-btn.whistle-btn:hover {
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.42) 0%, rgba(245, 158, 11, 0.36) 100%);
    border-color: #FDA4AF;
    color: #FFFFFF;
  }
  .time-readout {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 10.5px;
    color: var(--dim);
    padding: 0 4px;
  }

  .hotkey-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 5px 10px;
    background: rgba(15, 23, 42, 0.72);
    border-top: 1px solid rgba(30, 41, 59, 0.9);
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
  }
  .hk-items {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 11px;
  }
  .hk-item {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  kbd {
    display: inline-block;
    padding: 1px 5px;
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 800;
    color: #E2E8F0;
    background: #05080F;
    border: 1px solid #334155;
    border-bottom-width: 2px;
    border-radius: 3px;
    line-height: 1.25;
  }

  /* ================= MULTI-ANGLE VARS CAMERA MATRIX STRIP ================= */
  .cam-matrix-wrap {
    margin: 10px 12px 0 12px;
    padding: 9px 10px;
    border-radius: 7px;
    background: #060A13;
    border: 1px solid var(--border-hi);
  }
  .cam-matrix-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 7px;
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .cam-matrix-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 7px;
  }
  @media (max-width: 760px) {
    .cam-matrix-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .cam-tile {
    background: #0C1322;
    border: 1px solid #1F2D46;
    border-radius: 6px;
    padding: 7px 8px;
    cursor: pointer;
    text-align: left;
    transition: all 0.14s ease;
    position: relative;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .cam-tile:hover:not(.standby) {
    border-color: var(--cyan-hi);
    background: #121D34;
    transform: translateY(-1px);
  }
  .cam-tile.standby {
    opacity: 0.62;
    cursor: default;
  }
  .cam-tile.primary-impact {
    background: linear-gradient(155deg, rgba(244, 63, 94, 0.16) 0%, rgba(15, 23, 42, 0.96) 70%);
    border-color: rgba(244, 63, 94, 0.72);
    box-shadow: 0 0 14px rgba(244, 63, 94, 0.16);
  }
  .cam-tile.active-cue {
    outline: 1.5px solid var(--cyan-hi);
    outline-offset: -1px;
  }
  .cam-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
  }
  .cam-id {
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 900;
    letter-spacing: 0.08em;
    color: #F8FAFC;
  }
  .cam-tile.primary-impact .cam-id { color: #FDA4AF; }
  .cam-tag {
    font-family: var(--mono);
    font-size: 8.5px;
    font-weight: 900;
    letter-spacing: 0.07em;
    padding: 1px 4px;
    border-radius: 3px;
    text-transform: uppercase;
    background: rgba(30, 41, 59, 0.9);
    color: var(--muted);
  }
  .cam-tag.primary {
    background: rgba(244, 63, 94, 0.28);
    border: 1px solid rgba(244, 63, 94, 0.6);
    color: #FFE4E6;
  }
  .cam-tc {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    font-weight: 800;
    color: var(--cyan-hi);
    display: flex;
    justify-content: space-between;
    gap: 4px;
  }
  .cam-tc .cam-frm { color: var(--muted); font-size: 10px; }
  .cam-attn-track {
    height: 4px;
    background: #04070D;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid rgba(51, 65, 85, 0.6);
  }
  .cam-attn-fill {
    height: 100%;
    background: linear-gradient(90deg, #06B6D4, #38BDF8);
    border-radius: 999px;
  }
  .cam-tile.primary-impact .cam-attn-fill {
    background: linear-gradient(90deg, #F43F5E, #F59E0B);
  }
  .cam-metrics {
    display: flex;
    justify-content: space-between;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 9.5px;
    font-weight: 700;
    color: var(--muted);
  }

  /* ================= FRAME SCRUBBER & OFFICIAL PINNING BAR ================= */
  .frame-scrub-bar {
    margin: 10px 12px 0 12px;
    padding: 9px 11px;
    border-radius: 7px;
    background: #080E1A;
    border: 1px solid var(--border-hi);
  }
  .fs-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 5px;
  }
  .fs-title {
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #E2E8F0;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .fs-readout {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    font-weight: 800;
    color: var(--cyan-hi);
    background: #04070D;
    border: 1px solid var(--border-hi);
    padding: 2px 8px;
    border-radius: 4px;
  }
  .pin-btn-foul {
    background: rgba(244, 63, 94, 0.16);
    color: #FECDD3;
    border: 1px solid rgba(244, 63, 94, 0.55);
    padding: 5px 10px;
    border-radius: 5px;
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    cursor: pointer;
    transition: all 0.13s ease;
  }
  .pin-btn-foul:hover { background: rgba(244, 63, 94, 0.34); color: #FFFFFF; }
  .pin-btn-nofoul {
    background: rgba(16, 185, 129, 0.16);
    color: #A7F3D0;
    border: 1px solid rgba(16, 185, 129, 0.55);
    padding: 5px 10px;
    border-radius: 5px;
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    cursor: pointer;
    transition: all 0.13s ease;
  }
  .pin-btn-nofoul:hover { background: rgba(16, 185, 129, 0.32); color: #FFFFFF; }
  .pin-chips-wrap { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .pin-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 8px;
    border-radius: 5px;
    font-size: 10.5px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-weight: 800;
  }
  .pin-chip-foul {
    background: rgba(244, 63, 94, 0.16);
    border: 1px solid rgba(244, 63, 94, 0.5);
    color: #FDA4AF;
  }
  .pin-chip-nofoul {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.5);
    color: #6EE7B7;
  }
  .pin-chip-muted {
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--dim);
    font-weight: 700;
  }
  .pin-act {
    background: transparent;
    border: none;
    color: inherit;
    cursor: pointer;
    font-weight: 900;
    padding: 0 3px;
    opacity: 0.85;
  }
  .pin-act:hover { opacity: 1; color: #FFFFFF; }

  /* ================= HAWK-EYE MULTI-TRACK TELEMETRY TIMELINE ================= */
  .timeline-wrap {
    margin: 10px 12px 12px 12px;
    background: #050811;
    border: 1px solid var(--border-hi);
    border-radius: 7px;
    padding: 9px 11px;
  }
  .tl-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    margin-bottom: 6px;
    flex-wrap: wrap;
    gap: 8px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .tl-legend { display: flex; gap: 11px; align-items: center; flex-wrap: wrap; }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; font-weight: 700; }
  .leg-swatch { width: 11px; height: 3px; border-radius: 2px; display: inline-block; }
  canvas#timelineCanvas {
    width: 100%;
    height: 112px;
    display: block;
    cursor: crosshair;
    border-radius: 5px;
    background: #04070E;
    border: 1px solid #162033;
  }

  /* ================= KPI TELEMETRY TILES & DRAWERS ================= */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 12px;
  }
  @media (max-width: 740px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi-tile {
    background: var(--card);
    border: 1px solid var(--border);
    border-top: 2px solid var(--border-hi);
    border-radius: 8px;
    padding: 10px 13px;
  }
  .kpi-lbl {
    font-family: var(--mono);
    font-size: 9.5px;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    color: var(--muted);
    font-weight: 800;
  }
  .kpi-val {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 19px;
    font-weight: 900;
    color: #F8FAFC;
    margin-top: 3px;
  }
  .kpi-sub {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 10.5px;
    color: var(--dim);
    margin-top: 2px;
  }

  details.telem-drawer {
    margin-top: 12px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
  }
  details.telem-drawer summary {
    cursor: pointer;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--cyan-hi);
    user-select: none;
  }
  pre.code-box {
    background: var(--surface);
    padding: 12px;
    border-radius: 6px;
    border: 1px solid var(--border);
    overflow: auto;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    color: var(--text-sec);
    max-height: 260px;
    margin: 10px 0 0 0;
  }

  /* ================= TAB 2: OFFICIAL FINE-TUNE & CALIBRATION LAB ================= */
  .corpus-split-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 10px;
  }
  .corpus-box {
    background: var(--deck);
    border: 1px solid var(--border-hi);
    border-radius: 7px;
    padding: 9px 11px;
  }
  .corpus-box.override {
    border-color: rgba(245, 158, 11, 0.45);
    background: linear-gradient(145deg, rgba(245, 158, 11, 0.09) 0%, #0A101D 100%);
  }
  .corpus-k {
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .corpus-v {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 20px;
    font-weight: 900;
    margin-top: 2px;
  }
  .dist-bar {
    display: flex;
    height: 9px;
    border-radius: 4px;
    overflow: hidden;
    background: var(--surface);
    border: 1px solid var(--border);
    margin: 9px 0;
  }
  .val-metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 11px;
  }
  @media (max-width: 720px) { .val-metrics-grid { grid-template-columns: repeat(2, 1fr); } }
  .val-m-card {
    background: var(--deck);
    border: 1px solid var(--border-hi);
    border-radius: 7px;
    padding: 8px 10px;
  }
  .val-m-lbl {
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .val-m-num {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 17px;
    font-weight: 900;
    color: #F8FAFC;
    margin-top: 2px;
  }
  .charts-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 11px;
    margin-top: 11px;
  }
  @media (max-width: 820px) { .charts-row { grid-template-columns: 1fr; } }
  .chart-box {
    background: var(--deck);
    border: 1px solid var(--border-hi);
    border-radius: 7px;
    padding: 10px;
  }
  .chart-title {
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 800;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
  }
  canvas.train-canvas {
    width: 100%;
    height: 168px;
    display: block;
    background: #050811;
    border-radius: 5px;
    border: 1px solid #162033;
  }
  .cm-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 4px;
    margin-top: 6px;
    font-size: 11.5px;
  }
  .cm-table th {
    color: var(--muted);
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 800;
    text-transform: uppercase;
    padding: 4px;
    text-align: center;
  }
  .cm-cell {
    border-radius: 6px;
    padding: 9px 6px;
    text-align: center;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-weight: 800;
    border: 1px solid rgba(255, 255, 255, 0.08);
  }
  .ckpt-list { display: grid; gap: 6px; margin-top: 6px; }
  .ckpt-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 6px;
    background: var(--surface);
    border: 1px solid var(--border-hi);
    font-size: 11.5px;
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-accent-line"></div>
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-crest">
        <span class="crest-top">VARS</span>
        <span class="crest-sub">NJ-12</span>
      </div>
      <div>
        <h1 class="brand-title">
          <span>NBA REPLAY CENTER <span class="brand-slash">//</span> VARS CO-PILOT</span>
          <span class="secaucus-badge">HAWK-EYE VARS v2.4</span>
        </h1>
        <div class="brand-sub">SECAUCUS RULE 12 ON-BALL REVIEW &amp; HUMAN-IN-THE-LOOP CALIBRATION CONSOLE</div>
      </div>
    </div>

    <div class="telemetry-bar-right">
      <div class="led-strip">
        <div class="led-pill" title="Active Compute Accelerator">
          <span class="led-dot" id="accelLed"></span>
          <span class="pill-k">ACCEL:</span>
          <span id="accelPill">PROBING...</span>
        </div>
        <div class="led-pill" title="Active Referee Model Checkpoint">
          <span class="led-dot cyan" id="modelLed"></span>
          <span class="pill-k">MODEL:</span>
          <span id="statusPill">CONNECTING...</span>
        </div>
        <div class="led-pill" title="Active Action-Tube Corpus in data/tubes/">
          <span class="led-dot cyan" id="corpusLed"></span>
          <span class="pill-k">CORPUS:</span>
          <span id="corpusPill">-- TUBES</span>
        </div>
        <div class="led-pill" title="VARS Review Decision Latency vs 15s Live Target">
          <span class="led-dot" id="latencyLed"></span>
          <span id="latencyPill">DECISION LATENCY: --.-s | TARGET &lt;15s</span>
        </div>
      </div>
    </div>
  </div>

  <div class="mode-tabs-bar">
    <nav class="nav-tabs">
      <button class="tab-btn active" id="tabBtnReview" onclick="switchTab('review')">[01] LIVE VARS REPLAY CONSOLE</button>
      <button class="tab-btn" id="tabBtnTune" onclick="switchTab('tune')">[02] OFFICIAL FINE-TUNE &amp; CALIBRATION LAB</button>
    </nav>
    <div class="desk-clock-tag">SINGLE BALL-BOX LOCK &bull; SWIN3D-S 49.8M &bull; 3-PHASE POSE &bull; MULTI-VIEW VARS</div>
  </div>
</header>

<main class="wrap">
  <!-- ================= TAB 01: LIVE VARS REPLAY CONSOLE ================= -->
  <section id="tab-review" class="tab-pane active">
    <div class="studio-grid">
      <!-- LEFT RACK CONTROL MODULES -->
      <div>
        <form id="refForm">
          <div class="card">
            <div class="card-hdr">
              <h2 class="sec-title">MODULE 01 // INGEST &amp; IN/OUT TRIM</h2>
              <span class="badge-mini" id="clipDurBadge">NO FEED</span>
            </div>

            <div class="dropzone" id="dropZone">
              <input type="file" id="videoFile" accept="video/*" />
              <div class="dz-title">INGEST BROADCAST REPLAY CLIP (.MP4 / .MOV)</div>
              <div class="dz-sub">DROP NBA BROADCAST OR L2M ARCHIVE FEED HERE OR CLICK TO BROWSE</div>
            </div>

            <div class="active-clip-bar" id="activeClipBar">
              <span class="clip-name-trunc" id="activeClipName">clip.mp4</span>
              <span id="activeClipMeta" class="tabular" style="font-size:10.5px;white-space:nowrap;"></span>
            </div>

            <div class="samples-wrap">
              <div class="samples-lbl">
                <span>SECAUCUS TEST FEEDS:</span>
                <button type="button" class="mini-btn" style="flex:0;white-space:nowrap;padding:2px 8px;" onclick="fetchNbaDemoClip()" id="fetchDemoBtn">+ FETCH NBA FEED</button>
              </div>
              <div class="sample-chips" id="sampleChips">
                <span style="font-size:11px;color:var(--muted);">Scanning local replay feeds...</span>
              </div>
            </div>

            <div class="row2" style="margin-top:8px;">
              <div>
                <label>MARK IN (SEC)</label>
                <input type="number" id="startSec" value="0" min="0" step="0.25" />
              </div>
              <div>
                <label>MARK OUT (0 = FULL)</label>
                <input type="number" id="endSec" value="0" min="0" step="0.25" />
              </div>
            </div>
            <div class="trim-helpers">
              <button type="button" class="mini-btn" onclick="setTrimFromPlayer('start')">IN = PLAYHEAD</button>
              <button type="button" class="mini-btn" onclick="setTrimFromPlayer('end')">OUT = PLAYHEAD</button>
              <button type="button" class="mini-btn" style="flex:0.55;" onclick="resetTrim()">RESET</button>
            </div>

            <div style="margin-top:12px;">
              <button type="submit" class="btn-primary" id="submitBtn">
                <span>&#9889; EXECUTE VARS RULE 12 REVIEW</span>
              </button>
            </div>
          </div>

          <div class="card">
            <div class="card-hdr">
              <h2 class="sec-title">MODULE 02 // RULE 12B CALIBRATION</h2>
              <button type="button" class="mini-btn" style="flex:0;padding:2px 8px;" onclick="resetCalibration()">DEFAULT 0.65</button>
            </div>
            <div style="font-size:11px;color:var(--muted);margin-bottom:6px;">
              Zero-latency (<span class="tabular">&lt;0.5ms</span>) shared VARS Rule 12B odds calibration across all 3 officiating classes.
            </div>

            <label>Whistle Sensitivity <span class="val-pill" id="sVal">0.65</span></label>
            <input type="range" id="sensitivity" min="0.05" max="0.95" step="0.01" value="0.65" oninput="onLiveCalibrationInput()" />

            <label>Charge &harr; Block Bias (-Def / +Off) <span class="val-pill" id="bVal">0.00</span></label>
            <input type="range" id="cbBias" min="-0.50" max="0.50" step="0.01" value="0.00" oninput="onLiveCalibrationInput()" />

            <label>Calibration Temp T* (0 = Auto) <span class="val-pill" id="tVal">0.00</span></label>
            <input type="range" id="tempOvr" min="0.00" max="2.50" step="0.05" value="0.00" oninput="onLiveCalibrationInput()" />

            <button type="button" class="btn-secondary btn-rerender" id="rerenderBtn" onclick="triggerEvaluation(true)">
              &#8635; COMMIT CALIBRATION &amp; RE-RENDER HUD MP4
            </button>
          </div>

          <div class="card">
            <div class="card-hdr">
              <h2 class="sec-title">MODULE 03 // ENGINE &amp; HUD OPTICS</h2>
            </div>
            <label>Active Model Checkpoint (.pt)</label>
            <select id="ckptSelect"><option value="auto">auto (Best Available)</option></select>

            <div class="row2">
              <div>
                <label>Compute Profile</label>
                <select id="profile">
                  <option value="auto" selected>auto (MPS / GPU)</option>
                  <option value="local-lite">local-lite (112px)</option>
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
                <label>Ball-Box Scale <span class="val-pill" id="bbVal">1.00x</span></label>
                <input type="range" id="ballBoxScale" min="0.70" max="1.40" step="0.05" value="1.00"
                       oninput="document.getElementById('bbVal').innerText=Number(this.value).toFixed(2)+'x'" />
              </div>
              <div>
                <label>HUD Export Rate</label>
                <select id="playSpeed">
                  <option value="1.0" selected>1.00x Broadcast</option>
                  <option value="0.5">0.50x Replay MP4</option>
                </select>
              </div>
            </div>

            <div class="toggle-pills">
              <label class="tpill"><input type="checkbox" id="ballBoxOn" checked /> Single Ball-Box</label>
              <label class="tpill"><input type="checkbox" id="spotOn" checked /> Spotlight &amp; Trail</label>
              <label class="tpill"><input type="checkbox" id="hudOn" checked /> VARS Scorebug</label>
            </div>
          </div>
        </form>

        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">MODULE 04 // OFFICIAL HITL OVERRIDE</h2>
          </div>
          <div style="font-size:11px;color:var(--muted);margin-bottom:8px;">
            Cue exact contact frame via Jog/Shuttle or <kbd>F</kbd> / <kbd>C</kbd> hotkeys to log official whistle timing supervision into <code>data/tubes/</code>.
          </div>
          <div class="row2" style="margin-bottom:8px;">
            <button type="button" class="pin-btn-foul" onclick="pinFoulAtPlayhead()">&#9679; PIN FOUL [F]</button>
            <button type="button" class="pin-btn-nofoul" onclick="pinNoFoulAtPlayhead()">&#9679; PIN CLEAN [C]</button>
          </div>
          <div class="pin-chips-wrap" id="pinChipsCard" style="margin-bottom:8px;">
            <span class="pin-chip pin-chip-muted">NO OVERRIDE FRAMES PINNED (AUTO PEAK IMPACT)</span>
          </div>
          <label class="tpill" id="autoNegWhistleRow" style="display:none;margin-bottom:8px;font-size:11px;border-color:rgba(245,158,11,0.5);color:#FDE68A;">
            <input type="checkbox" id="autoNegWhistleCb" checked />
            <span id="autoNegWhistleLbl">Also log mistimed AI whistle as Clean Window</span>
          </label>
          <div class="row2">
            <select id="trueLabel" onchange="renderPinChips()">
              <option value="0">0: NO FOUL (VERTICALITY)</option>
              <option value="1" selected>1: DEFENSIVE FOUL</option>
              <option value="2">2: OFFENSIVE CHARGE</option>
            </select>
            <button type="button" class="btn-secondary" onclick="addClipToTuning()">+ LOG OFFICIAL TUBE</button>
          </div>
          <div id="teachMsg" class="tabular" style="font-size:11px;color:var(--cyan-hi);margin-top:8px;"></div>
        </div>
      </div>

      <!-- RIGHT SECAUCUS VARS BROADCAST MONITOR & VERDICT CONSOLE -->
      <div>
        <!-- Live Pipeline Telemetry Stepper -->
        <div class="progress-card" id="progressCard">
          <div class="prog-top">
            <span id="progMsg">INITIALIZING VARS MULTI-VIEW PIPELINE...</span>
            <span id="progElapsed" style="color:var(--cyan-hi);">0.0s</span>
          </div>
          <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
          <div class="prog-steps">
            <div class="pstep" id="pstep1">01 // BALL-BOX LOCK</div>
            <div class="pstep" id="pstep2">02 // 16-D POSE CROP</div>
            <div class="pstep" id="pstep3">03 // SWIN3D-S VARS</div>
            <div class="pstep" id="pstep4">04 // H.264 VAR HUD</div>
          </div>
        </div>

        <!-- Official NBA Rule 12 Review Verdict Graphic -->
        <div class="ruling-hero" id="rulingHero">
          <div class="hero-eyebrow">
            <div class="hero-banner-kicker">
              <span class="rule12-chip">SECAUCUS VARS</span>
              <span>OFFICIAL VARS RECOMMENDATION // NBA RULE 12B</span>
              <span id="heroMeta" style="color:var(--dim);font-weight:700;">&bull; STANDBY</span>
            </div>
            <div class="hero-badges-right">
              <span class="live-cal-tag" id="liveCalTag">LIVE RECALIBRATED</span>
              <span class="grade-badge" id="reviewGradeBadge">AWAITING FEED</span>
            </div>
          </div>

          <div class="hero-main">
            <div class="hero-verdict-left">
              <div class="hero-call" id="heroCall" style="color:#93C5FD;">CUE REPLAY FEED TO BEGIN RULE 12 REVIEW</div>
              <div class="hero-primary-strip" id="primaryProbBanner">
                SELECT A TEST FEED OR DROP AN MP4 CLIP, THEN PRESS <span style="color:var(--cyan-hi);">EXECUTE VARS RULE 12 REVIEW</span>
              </div>
            </div>
            <div class="hero-conf-box">
              <div class="hero-conf-lbl" id="primaryProbLabel">PRIMARY CONFIDENCE</div>
              <div class="hero-conf" id="heroConf">--.-%</div>
              <div class="hero-conf-sub" id="winClassConf">3-CLASS PEAK: --.-%</div>
            </div>
          </div>

          <div class="prob-bars">
            <div class="pbar-row" id="pbarRow0">
              <span class="pbar-lbl">NO FOUL (VERTICALITY)</span>
              <div class="pbar-track"><div class="pbar-fill" id="barNo" style="width:0%;background:var(--green-hi);"></div></div>
              <span class="pbar-pct" id="pctNo">0.0%</span>
            </div>
            <div class="pbar-row" id="pbarRow1">
              <span class="pbar-lbl">DEFENSIVE ON-BALL FOUL</span>
              <div class="pbar-track"><div class="pbar-fill" id="barDef" style="width:0%;background:var(--crimson);"></div></div>
              <span class="pbar-pct" id="pctDef">0.0%</span>
            </div>
            <div class="pbar-row" id="pbarRow2">
              <span class="pbar-lbl">OFFENSIVE CHARGE / PUSH-OFF</span>
              <div class="pbar-track"><div class="pbar-fill" id="barOff" style="width:0%;background:var(--amber);"></div></div>
              <span class="pbar-pct" id="pctOff">0.0%</span>
            </div>
          </div>

          <div class="vars-pills" id="heroFooter">
            <div class="vars-pills-left">
              <span class="vpill">KALMAN SINGLE BALL-BOX</span>
              <span class="vpill">ZERO PLAYER-BOX CLUTTER</span>
              <span class="vpill">5-WINDOW VARS GATED ATTENTION</span>
            </div>
          </div>
        </div>

        <!-- SECAUCUS BROADCAST MONITOR DECK -->
        <div class="monitor-deck">
          <!-- Top Broadcast Monitor Bezel -->
          <div class="monitor-bezel">
            <div class="bezel-left">
              <span class="tally-chip">
                <span class="led-dot crimson" id="bezelTallyLed"></span>
                <span id="bezelFeedTag">PGM // VARS</span>
              </span>
              <div class="smpte-box" title="Live SMPTE Broadcast Timecode (HH:MM:SS:FF at Source FPS)">
                <span class="smpte-tc" id="bezelTimecode">TC 00:00:00:00</span>
                <span class="smpte-sec" id="bezelSeconds">0.00s</span>
              </div>
              <div class="frame-box" id="bezelFrameReadout" title="Exact Source Frame Index">FRM 0000 / 0000</div>
              <span class="fps-badge" id="bezelFpsBadge">30.00 FPS</span>
            </div>

            <div class="bezel-right">
              <div class="view-modes">
                <button type="button" class="vm-btn active" id="vmHud" onclick="setViewMode('hud')">VARS BROADCAST HUD</button>
                <button type="button" class="vm-btn" id="vmDual" onclick="setViewMode('dual')">SYNC SPLIT-SCREEN VAR</button>
                <button type="button" class="vm-btn" id="vmSrc" onclick="setViewMode('src')">CLEAN ISOLATION FEED</button>
              </div>
              <a id="downloadLink" href="#" download style="display:none;text-decoration:none;" class="t-btn">&#11015; EXPORT MP4</a>
            </div>
          </div>

          <!-- Dual-Capable Video Monitor Viewport -->
          <div class="video-stage-pad">
            <div class="video-grid" id="videoGrid">
              <div class="vid-box" id="hudVidBox">
                <span class="vid-tag" id="hudVidTag" style="display:none;">PGM 01 // VARS BALL-BOX BROADCAST HUD</span>
                <div class="empty-stage" id="emptyStage">
                  <div class="empty-stage-kicker">SECAUCUS MONITOR BAY // STANDBY</div>
                  <div style="font-size:13px;color:var(--text-sec);">
                    Select any <b>Secaucus Test Feed</b> on the left rack or drop a basketball video clip, then press <b>EXECUTE VARS RULE 12 REVIEW</b>.
                  </div>
                </div>
                <video id="outVideo" controls playsinline preload="metadata" style="display:none;"></video>
              </div>
              <div class="vid-box" id="srcVidBox" style="display:none;">
                <span class="vid-tag iso">ISO 02 // CLEAN ISOLATION FEED</span>
                <video id="srcVideo" controls playsinline preload="metadata" muted></video>
              </div>
            </div>
          </div>

          <!-- Broadcast Jog / Shuttle Transport Bar + On-Screen Hotkey Legend -->
          <div class="transport-deck">
            <div class="transport-bar" id="transportBar">
              <div class="t-group">
                <button type="button" class="t-btn" onclick="stepFrames(-10)" title="Step Back 10 Frames">-10F</button>
                <button type="button" class="t-btn" onclick="stepFrames(-5)" title="Step Back 5 Frames (Shift+Left)">-5F</button>
                <button type="button" class="t-btn" onclick="stepFrames(-1)" title="Step Back 1 Frame (Left)">-1F</button>
                <button type="button" class="t-btn play-toggle" onclick="togglePlayPause()" id="playPauseBtn">&#9654; PLAY / PAUSE</button>
                <button type="button" class="t-btn" onclick="stepFrames(1)" title="Step Forward 1 Frame (Right)">+1F</button>
                <button type="button" class="t-btn" onclick="stepFrames(5)" title="Step Forward 5 Frames (Shift+Right)">+5F</button>
                <button type="button" class="t-btn" onclick="stepFrames(10)" title="Step Forward 10 Frames">+10F</button>
              </div>

              <div class="t-group">
                <button type="button" class="t-btn rate-btn" onclick="setPlaybackRate(0.25, this)">0.25x SUPER-SLO</button>
                <button type="button" class="t-btn rate-btn" onclick="setPlaybackRate(0.5, this)">0.50x REPLAY</button>
                <button type="button" class="t-btn rate-btn active" onclick="setPlaybackRate(1.0, this)">1.00x LIVE</button>
              </div>

              <div class="t-group">
                <span class="time-readout" id="timeReadout" style="display:none;">0.00s / 0.00s</span>
                <button type="button" class="t-btn whistle-btn" id="jumpWhistleBtn" onclick="jumpToWhistle()">
                  &#9889; JUMP TO WHISTLE IMPACT
                </button>
              </div>
            </div>

            <div class="hotkey-strip">
              <div class="hk-items">
                <span class="hk-item"><kbd>SPACE</kbd> Play/Pause</span>
                <span class="hk-item"><kbd>&larr;</kbd><kbd>&rarr;</kbd> &plusmn;1F</span>
                <span class="hk-item"><kbd>SHIFT</kbd>+<kbd>&larr;</kbd><kbd>&rarr;</kbd> &plusmn;5F</span>
                <span class="hk-item"><kbd>W</kbd> Jump to Whistle</span>
                <span class="hk-item"><kbd>F</kbd> Pin Foul Impact</span>
                <span class="hk-item"><kbd>C</kbd> Pin Clean Guarding</span>
              </div>
              <span style="color:var(--dim);">JOG / SHUTTLE ACTIVE</span>
            </div>
          </div>

          <!-- Multi-Angle VARS Camera Matrix Strip (CAM 01 .. CAM 05) -->
          <div class="cam-matrix-wrap" id="camMatrixWrap">
            <div class="cam-matrix-hdr">
              <span>SONY HAWK-EYE // 5-ANGLE VARS ATTENTION MATRIX (CAM 01 &ndash; CAM 05)</span>
              <span id="camMatrixHint" style="color:var(--cyan-hi);">CLICK ANY CAM TILE TO CUE EXACT FRAME</span>
            </div>
            <div class="cam-matrix-grid" id="camMatrixGrid">
              <!-- Populated dynamically by renderCameraMatrix() -->
            </div>
          </div>

          <!-- Frame-by-Frame Scrubber & Pinning Deck -->
          <div class="frame-scrub-bar" id="frameScrubberBar" style="display:none;">
            <div class="fs-hdr">
              <div class="fs-title">
                <span>FRAME-ACCURATE WHISTLE &amp; LEGAL GUARDING SCRUBBER</span>
                <span class="fs-readout" id="frameSliderReadout">FRM 0000 / 0000 (0.00s)</span>
              </div>
              <div class="t-group">
                <button type="button" class="t-btn" style="padding:4px 8px;font-size:10px;" onclick="stepFrames(-1)">-1F</button>
                <button type="button" class="t-btn" style="padding:4px 8px;font-size:10px;" onclick="stepFrames(1)">+1F</button>
                <button type="button" class="pin-btn-foul" onclick="pinFoulAtPlayhead()">&#9679; PIN FOUL [F]</button>
                <button type="button" class="pin-btn-nofoul" onclick="pinNoFoulAtPlayhead()">&#9679; PIN CLEAN [C]</button>
              </div>
            </div>
            <input type="range" id="frameSlider" min="0" max="150" step="1" value="0" oninput="onFrameSliderScrub(this.value)" />
            <div class="pin-chips-wrap" id="pinChipsStage"></div>
          </div>

          <!-- Multi-Track Hawk-Eye Telemetry Oscilloscope -->
          <div class="timeline-wrap" id="timelineWrap">
            <div class="tl-hdr">
              <span style="font-weight:800;color:#E2E8F0;">HAWK-EYE TELEMETRY OSCILLOSCOPE // CLICK OR DRAG TO SCRUB</span>
              <div class="tl-legend">
                <span class="leg-item"><span class="leg-swatch" style="background:#F59E0B;"></span>CONTACT PROXIMITY</span>
                <span class="leg-item"><span class="leg-swatch" style="background:#F43F5E;"></span>WHISTLE IMPACT SIGNAL</span>
                <span class="leg-item"><span class="leg-swatch" style="background:#06B6D4;"></span>CLOSING / SPEED ENERGY</span>
                <span class="leg-item"><span class="leg-swatch" style="background:#94A3B8;"></span>CAM CUT</span>
                <span class="leg-item"><span class="leg-swatch" style="background:#22C55E;"></span>CLEAN PIN</span>
              </div>
            </div>
            <canvas id="timelineCanvas" width="940" height="112"></canvas>
          </div>
        </div>

        <!-- 4 Broadcast KPI Telemetry Cards -->
        <div class="kpi-grid">
          <div class="kpi-tile">
            <div class="kpi-lbl">WHISTLE IMPACT TIMECODE</div>
            <div class="kpi-val" id="kpiWhistle">--.--s</div>
            <div class="kpi-sub" id="kpiWhistleSub">Peak impact localization</div>
          </div>
          <div class="kpi-tile">
            <div class="kpi-lbl">IN-BOX CONTACT INDEX</div>
            <div class="kpi-val" id="kpiContact">--.--</div>
            <div class="kpi-sub" id="kpiBodies">Bodies inside Ball-Box</div>
          </div>
          <div class="kpi-tile">
            <div class="kpi-lbl">BALL-BOX LOCK RATE</div>
            <div class="kpi-val" id="kpiLock">--%</div>
            <div class="kpi-sub" id="kpiBoxSide">RTS Kalman + Occlusion Bridge</div>
          </div>
          <div class="kpi-tile">
            <div class="kpi-lbl">REVIEW PIPELINE LATENCY</div>
            <div class="kpi-val" id="kpiLatency">--.--s</div>
            <div class="kpi-sub" id="kpiWindows">VARS multi-angle evaluation</div>
          </div>
        </div>

        <!-- Session Review Tape Log -->
        <div class="card" id="historyCard" style="display:none;margin-top:12px;">
          <div class="card-hdr" style="margin-bottom:6px;">
            <h2 class="sec-title">SESSION REPLAY LOG // RECENT REVIEWS</h2>
            <span class="badge-mini" id="historyCount">0 PLAYS</span>
          </div>
          <div class="sample-chips" id="historyChips"></div>
        </div>

        <!-- Collapsible Raw JSON Telemetry Drawer -->
        <details class="telem-drawer" id="telemDrawer" style="display:none;">
          <summary>INSPECT RAW SECAUCUS RULE 12 &amp; 16-D KINEMATIC TELEMETRY JSON</summary>
          <pre class="code-box" id="jsonOut"></pre>
        </details>
      </div>
    </div>
  </section>

  <!-- ================= TAB 02: OFFICIAL FINE-TUNE & CALIBRATION LAB ================= -->
  <section id="tab-tune" class="tab-pane">
    <div class="studio-grid">
      <div>
        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">LAB 01 // ACTION-TUBE CORPUS &amp; OVERRIDES</h2>
            <button type="button" class="mini-btn" style="flex:0;padding:3px 9px;" onclick="refreshStatus()">SYNC CORPUS</button>
          </div>

          <div class="corpus-split-grid">
            <div class="corpus-box">
              <div class="corpus-k">NBA BASE TUBES</div>
              <div class="corpus-v" id="cntRealBase" style="color:var(--cyan-hi);">0</div>
              <div style="font-size:10px;color:var(--dim);font-family:var(--mono);">L2-SP ANCHOR CORPUS</div>
            </div>
            <div class="corpus-box override">
              <div class="corpus-k">OFFICIAL OVERRIDE TUBES</div>
              <div class="corpus-v" id="cntUserTubes" style="color:var(--amber);">0</div>
              <div style="font-size:10px;color:#FDE68A;font-family:var(--mono);">2.5&times; HITL PRIORITY WEIGHT</div>
            </div>
          </div>

          <div class="row3" style="text-align:center;">
            <div style="background:var(--deck);padding:8px;border-radius:6px;border:1px solid var(--border-hi);">
              <div style="font-size:9.5px;color:var(--muted);font-family:var(--mono);font-weight:800;">NO FOUL</div>
              <div id="cntNo" class="tabular" style="font-size:17px;font-weight:900;color:var(--green-hi);">0</div>
            </div>
            <div style="background:var(--deck);padding:8px;border-radius:6px;border:1px solid var(--border-hi);">
              <div style="font-size:9.5px;color:var(--muted);font-family:var(--mono);font-weight:800;">DEF FOUL</div>
              <div id="cntDef" class="tabular" style="font-size:17px;font-weight:900;color:var(--crimson);">0</div>
            </div>
            <div style="background:var(--deck);padding:8px;border-radius:6px;border:1px solid var(--border-hi);">
              <div style="font-size:9.5px;color:var(--muted);font-family:var(--mono);font-weight:800;">OFF CHARGE</div>
              <div id="cntOff" class="tabular" style="font-size:17px;font-weight:900;color:var(--amber);">0</div>
            </div>
          </div>

          <div class="dist-bar">
            <div id="distNo" style="width:33.3%;background:var(--green-hi);"></div>
            <div id="distDef" style="width:33.3%;background:var(--crimson);"></div>
            <div id="distOff" style="width:33.4%;background:var(--amber);"></div>
          </div>

          <div class="tabular" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;font-size:11px;color:var(--muted);margin-bottom:10px;">
            <span>ACTIVE CORPUS: <b id="cntTotal" style="color:#FFF;">0</b> TUBES (<span id="cntUniquePlays">0</span> PLAYS)</span>
            <span style="color:var(--cyan-hi);">16-FRAME &times; 16-D POSE</span>
          </div>

          <!-- Pinned Frame Review Queue Mirror -->
          <div style="padding:9px 10px;border-radius:6px;background:var(--deck);border:1px solid var(--border-hi);margin-bottom:9px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">
              <span style="font-family:var(--mono);font-size:10px;font-weight:800;letter-spacing:0.07em;color:#E2E8F0;">ACTIVE CONSOLE PINNED FRAMES</span>
              <button type="button" class="mini-btn" style="flex:0;padding:2px 7px;" onclick="switchTab('review')">RETURN TO CONSOLE</button>
            </div>
            <div class="pin-chips-wrap" id="pinChipsTuneLab">
              <span class="pin-chip pin-chip-muted">NO UNCOMMITTED FRAME PINS IN CONSOLE</span>
            </div>
          </div>

          <div style="padding:10px;border-radius:6px;background:var(--deck);border:1px solid var(--border-hi);margin-bottom:8px;">
            <div style="font-family:var(--mono);font-size:10.5px;font-weight:800;color:#E0F2FE;margin-bottom:4px;">
              REAL NBA BASE CORPUS EXPANDER (ANTI-OVERFIT ANCHOR)
            </div>
            <div style="font-size:11px;color:var(--muted);margin-bottom:7px;">
              Extracts balanced 3-class NBA action tubes from <code>onball_plays.csv</code> + <code>data/raw/</code> to anchor L2-SP Stage-3/4 updates while prioritizing Official Override tubes (2.5&times;).
            </div>
            <div class="row2" style="align-items:center;">
              <select id="baseTargetClips">
                <option value="240">240 Real NBA Clips (Fast)</option>
                <option value="360" selected>360 Real NBA Clips (Balanced)</option>
                <option value="600">600 Real NBA Clips (Full)</option>
              </select>
              <button type="button" class="btn-secondary" id="buildBaseBtn" onclick="buildBaseDataset()">&#128229; EXPAND BASE</button>
            </div>
            <div id="baseBuildStatus" class="tabular" style="display:none;font-size:11px;color:var(--cyan-hi);margin-top:7px;"></div>
          </div>

          <button type="button" class="mini-btn" style="width:100%;padding:5px 8px;color:var(--muted);" onclick="seedDemoTubes()">OFFLINE DIAGNOSTIC: SEED 24 SYNTHETIC TUBES</button>
        </div>

        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">LAB 02 // L2-SP STAGE-3/4 HYPERPARAMETERS</h2>
          </div>
          <label>Checkpoint Anchor Initialization</label>
          <select id="tuneInit">
            <option value="warm" selected>L2-SP Warm-Start from Active Checkpoint in weights/</option>
            <option value="fresh">Fresh Kinetics-400 Pretrained Backbone</option>
          </select>

          <div class="row2">
            <div>
              <label>3D Spatiotemporal Backbone</label>
              <select id="tuneArch">
                <option value="swin3d_s" selected>Swin3D-S (49.8M)</option>
                <option value="r2plus1d_18">R(2+1)D-18 (31.5M)</option>
              </select>
            </div>
            <div>
              <label>Stage-3 / Stage-4 Scope</label>
              <select id="tuneMode">
                <option value="frozen_cached" selected>Stage-3 Cached Head + Pose (~5s)</option>
                <option value="partial_finetune">Stage-4 Partial Swin3D + Head</option>
                <option value="full_finetune">Full End-to-End 3D Backbone</option>
              </select>
            </div>
          </div>

          <div class="row2">
            <div><label>Epochs</label><input type="number" id="tuneEpochs" value="14" min="1" max="50" /></div>
            <div><label>Learning Rate</label><input type="number" id="tuneLr" value="0.00028" step="0.00002" /></div>
          </div>
          <div class="row2">
            <div><label>Focal Loss Gamma</label><input type="number" id="tuneGamma" value="1.35" min="0.5" max="3.5" step="0.05" /></div>
            <div><label>Classifier Dropout</label><input type="number" id="tuneDropout" value="0.40" min="0.05" max="0.65" step="0.05" /></div>
          </div>
          <label>Target Checkpoint Filename (weights/)</label>
          <input type="text" id="tuneSaveName" value="tuned_ai_ref.pt" />

          <div style="margin-top:12px;">
            <button type="button" class="btn-primary" id="tuneBtn" onclick="startModelTuning()">
              <span>&#9889; EXECUTE L2-SP FINE-TUNING &amp; HOT-RELOAD</span>
            </button>
          </div>
        </div>
      </div>

      <!-- RIGHT CONVERGENCE & VALIDATION TERMINAL -->
      <div>
        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">SECAUCUS VALIDATION &amp; CONVERGENCE TELEMETRY</h2>
            <span class="badge-mini" id="tuneEpochBadge">STANDBY</span>
          </div>
          <div id="tuneStatus" class="tabular" style="font-size:12px;color:var(--text-sec);padding:10px 12px;border-radius:6px;background:var(--deck);border:1px solid var(--border-hi);">
            Configure L2-SP Stage-3/4 parameters on the left and press <b>EXECUTE L2-SP FINE-TUNING</b>. Calibrated weights hot-reload directly into Console [01].
          </div>
          <div class="prog-track" style="margin-top:9px;"><div class="prog-fill" id="tuneProgFill" style="width:0%;"></div></div>

          <!-- 4 Validation Metric Summary Cards -->
          <div class="val-metrics-grid">
            <div class="val-m-card">
              <div class="val-m-lbl">VAL ACCURACY</div>
              <div class="val-m-num" id="tuneMetricAcc" style="color:var(--green-hi);">--.-%</div>
            </div>
            <div class="val-m-card">
              <div class="val-m-lbl">VAL MACRO-F1</div>
              <div class="val-m-num" id="tuneMetricF1" style="color:var(--cyan-hi);">-.---</div>
            </div>
            <div class="val-m-card">
              <div class="val-m-lbl">BALANCED ACC</div>
              <div class="val-m-num" id="tuneMetricBal" style="color:#C084FC;">--.-%</div>
            </div>
            <div class="val-m-card">
              <div class="val-m-lbl">CALIBRATED T*</div>
              <div class="val-m-num" id="tuneMetricTemp" style="color:var(--amber);">1.000</div>
            </div>
          </div>

          <div class="charts-row">
            <div class="chart-box">
              <div class="chart-title">CLASS-BALANCED FOCAL + WHISTLE LOSS (TRAIN VS VAL)</div>
              <canvas id="lossCanvas" class="train-canvas" width="460" height="168"></canvas>
            </div>
            <div class="chart-box">
              <div class="chart-title">VALIDATION MACRO-F1 &amp; BALANCED ACCURACY</div>
              <canvas id="f1Canvas" class="train-canvas" width="460" height="168"></canvas>
            </div>
          </div>

          <div class="row2" style="margin-top:12px;align-items:start;">
            <div class="chart-box">
              <div class="chart-title">3-CLASS RULE 12 VALIDATION CONFUSION MATRIX</div>
              <div id="cmContainer" style="font-size:11.5px;color:var(--muted);padding:14px 4px;text-align:center;font-family:var(--mono);">
                CONFUSION MATRIX POPULATES UPON EPOCH 01 COMPLETION
              </div>
            </div>
            <div class="chart-box">
              <div class="chart-title">INSTALLED CHECKPOINT REGISTRY (weights/)</div>
              <div class="ckpt-list" id="ckptTable"></div>
            </div>
          </div>

          <details class="telem-drawer" id="tuneJsonDrawer" style="display:none;margin-top:12px;">
            <summary>INSPECT FULL TRAINING &amp; CALIBRATION METRICS JSON</summary>
            <pre class="code-box" id="tuneJson"></pre>
          </details>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const CLASS_COLORS = { 0: '#22C55E', 1: '#F43F5E', 2: '#F59E0B' };
const CLASS_CALLS = {
  0: 'NO FOUL — LEGAL VERTICALITY',
  1: 'DEFENSIVE ON-BALL FOUL',
  2: 'OFFENSIVE CHARGE / PUSH-OFF'
};
const CLASS_SHORT_CALLS = {
  0: 'NO FOUL (VERTICALITY)',
  1: 'DEFENSIVE FOUL',
  2: 'OFFENSIVE CHARGE / PUSH-OFF'
};

let currentSource = { mode: null, file: null, clipId: null, sampleKey: null, label: '', localObjectUrl: null };
let currentRuling = null;
let currentCameraViews = [];
let renderedSettingsSig = '';
let currentViewMode = 'hud';
let sessionHistory = [];
let syncingVideos = false;
let pinnedFoulFrame = null;
let pinnedNoFoulFrame = null;
let isSliderScrubbing = false;
let playbackRafId = null;

function padDigits(num, width) {
  const n = Math.max(0, Math.round(Number(num) || 0));
  return String(n).padStart(width, '0');
}

function formatSmpteTimecode(srcFrame, fps) {
  const effFps = Math.max(1.0, Number(fps) || 30.0);
  const fpsInt = Math.max(1, Math.round(effFps));
  const safeFrame = Math.max(0, Math.round(Number(srcFrame) || 0));
  const totalSec = safeFrame / effFps;
  const wholeSec = Math.floor(totalSec + 1e-6);
  const hrs = Math.floor(wholeSec / 3600);
  const mins = Math.floor((wholeSec % 3600) / 60);
  const secs = wholeSec % 60;
  const subFrame = Math.min(fpsInt - 1, Math.floor(Math.max(0, totalSec - wholeSec) * effFps + 1e-4));
  return {
    tc: `TC ${padDigits(hrs, 2)}:${padDigits(mins, 2)}:${padDigits(secs, 2)}:${padDigits(subFrame, 2)}`,
    secStr: `${totalSec.toFixed(2)}s`
  };
}

function switchTab(name) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  document.getElementById(name === 'review' ? 'tabBtnReview' : 'tabBtnTune').classList.add('active');
  if (name === 'tune') {
    renderPinChips();
    refreshStatus();
  } else {
    setTimeout(drawTimeline, 30);
  }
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
      document.getElementById('clipDurBadge').innerText = `DUR ${srcVid.duration.toFixed(2)}s`;
    }
    syncFrameSliderBounds();
    updateTransportReadout();
    drawTimeline();
  };
  if (!currentRuling) {
    setViewMode('src');
    document.getElementById('frameScrubberBar').style.display = 'block';
    document.getElementById('jumpWhistleBtn').innerHTML = '&#9889; JUMP TO WHISTLE IMPACT';
    renderCameraMatrix();
    drawTimeline();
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
  currentCameraViews = [];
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
  currentCameraViews = [];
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
  updateActiveClipBar(sample.filename, `${sample.category.toUpperCase()} • ${sample.size_mb} MB`);
  previewSourceUrl(sample.url);
}

async function fetchNbaDemoClip() {
  const btn = document.getElementById('fetchDemoBtn');
  btn.disabled = true; btn.innerText = 'FETCHING...';
  try {
    const r = await fetch('/api/fetch_demo_clip', { method: 'POST' });
    const d = await r.json();
    await refreshStatus();
    if (d.sample) {
      const chip = document.querySelector(`[data-sample-key="${d.sample.key}"]`);
      selectSampleClip(d.sample, chip);
    }
  } catch (e) {}
  btn.disabled = false; btn.innerText = '+ FETCH NBA FEED';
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
  const dur = (isFinite(srcVid.duration) && srcVid.duration > 0) ? srcVid.duration : 0.0;
  const totalF = Math.max(1, Math.round(Math.max(0.04, dur) * fps));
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

function sourceFrameToHudTimelineSec(srcFrame) {
  if (!currentRuling) return 0;
  const fps = Math.max(1.0, Number(currentRuling.fps || 30.0));
  const tl = currentRuling.timeline || {};
  const startF = (typeof tl.start_source_frame === 'number') ? tl.start_source_frame : 0;
  const spd = Math.max(0.1, Number(tl.playback_speed || 1.0));
  return Math.max(0, (srcFrame - startF) / (fps * spd));
}

function updateBezelTelemetry() {
  const ctx = getClipFrameContext();
  const hasMedia = Boolean(currentSource.mode || currentRuling);
  const curF = hasMedia ? getCurrentSourceFrame() : 0;
  const maxF = hasMedia ? Math.max(0, (ctx.isHudActive ? ctx.endFrame : ctx.totalFrames) - 1) : 0;
  const smpte = formatSmpteTimecode(curF, ctx.fps);

  document.getElementById('bezelTimecode').innerText = smpte.tc;
  document.getElementById('bezelSeconds').innerText = smpte.secStr;
  document.getElementById('bezelFrameReadout').innerText = `FRM ${padDigits(curF, 4)} / ${padDigits(maxF, 4)}`;
  document.getElementById('bezelFpsBadge').innerText = `${ctx.fps.toFixed(2)} FPS`;

  const feedTag = document.getElementById('bezelFeedTag');
  const led = document.getElementById('bezelTallyLed');
  if (currentViewMode === 'dual') {
    feedTag.innerText = 'PGM+ISO // SYNC';
    led.className = 'led-dot cyan';
  } else if (currentViewMode === 'src') {
    feedTag.innerText = 'ISO // CLEAN';
    led.className = 'led-dot amber';
  } else {
    feedTag.innerText = 'PGM // VARS';
    led.className = currentRuling ? 'led-dot crimson' : 'led-dot';
  }

  // Highlight active camera matrix tile near current playhead
  if (currentCameraViews.length) {
    let bestIdx = -1;
    let bestDist = Infinity;
    currentCameraViews.forEach((cv, idx) => {
      const d = Math.abs(cv.center_frame - curF);
      if (d <= 12 && d < bestDist) {
        bestDist = d;
        bestIdx = idx;
      }
    });
    document.querySelectorAll('#camMatrixGrid .cam-tile').forEach((el, idx) => {
      el.classList.toggle('active-cue', idx === bestIdx);
    });
  }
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
    `FRM ${padDigits(curF, 4)} / ${padDigits(hi, 4)} (${(curF / ctx.fps).toFixed(2)}s)`;
  if (currentSource.mode || currentRuling) {
    document.getElementById('frameScrubberBar').style.display = 'block';
  }
  updateBezelTelemetry();
}

function seekToSourceFrame(srcFrame) {
  const v = getActivePlayer();
  if (!v || (!currentSource.mode && !currentRuling)) return;
  v.pause();
  const ctx = getClipFrameContext();
  const clamped = Math.max(0, Math.min(ctx.totalFrames - 1, Math.round(Number(srcFrame))));
  const targetT = sourceFrameToRenderedTime(clamped);
  try {
    v.currentTime = Math.max(0, Math.min(isFinite(v.duration) ? v.duration : 9999, targetT));
  } catch (e) {}
  if (currentViewMode === 'src' && currentRuling) {
    const hudT = sourceFrameToHudTimelineSec(clamped);
    try {
      outVidEl.currentTime = Math.max(0, Math.min(isFinite(outVidEl.duration) ? outVidEl.duration : 9999, hudT));
    } catch (e) {}
  } else {
    syncCompanionTime(0.01);
  }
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
  if (!currentSource.mode && !currentRuling) return;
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
  if (!currentSource.mode && !currentRuling) return;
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
      `<span class="pin-chip pin-chip-foul">&#9679; FOUL PIN @ FRM ${padDigits(pinnedFoulFrame, 4)} (${sec}s)` +
      `<button type="button" class="pin-act" title="Cue frame" onclick="seekToSourceFrame(${pinnedFoulFrame})">&#8617;</button>` +
      `<button type="button" class="pin-act" title="Clear foul pin" onclick="clearPinnedFrame('foul')">&times;</button></span>`
    );
  }
  if (pinnedNoFoulFrame !== null) {
    const sec = (pinnedNoFoulFrame / ctx.fps).toFixed(2);
    chips.push(
      `<span class="pin-chip pin-chip-nofoul">&#9679; CLEAN PIN @ FRM ${padDigits(pinnedNoFoulFrame, 4)} (${sec}s)` +
      `<button type="button" class="pin-act" title="Cue frame" onclick="seekToSourceFrame(${pinnedNoFoulFrame})">&#8617;</button>` +
      `<button type="button" class="pin-act" title="Clear clean pin" onclick="clearPinnedFrame('nofoul')">&times;</button></span>`
    );
  }
  const htmlStage = chips.join('');
  const htmlCard = chips.length
    ? htmlStage
    : '<span class="pin-chip pin-chip-muted">NO OVERRIDE FRAMES PINNED (AUTO PEAK IMPACT)</span>';
  const htmlTune = chips.length
    ? htmlStage
    : '<span class="pin-chip pin-chip-muted">NO UNCOMMITTED FRAME PINS IN CONSOLE</span>';
  const cardEl = document.getElementById('pinChipsCard');
  const stageEl = document.getElementById('pinChipsStage');
  const tuneEl = document.getElementById('pinChipsTuneLab');
  if (cardEl) cardEl.innerHTML = htmlCard;
  if (stageEl) stageEl.innerHTML = htmlStage;
  if (tuneEl) tuneEl.innerHTML = htmlTune;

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
      `Also log mistimed AI whistle @ FRM ${padDigits(oldF, 4)} (${oldS}s) as Clean Window`;
    autoRow.style.display = 'flex';
  } else if (autoRow) {
    autoRow.style.display = 'none';
  }
}

function setTrimFromPlayer(which) {
  const v = getActivePlayer();
  if (!v || !isFinite(v.currentTime)) return;
  const ctx = getClipFrameContext();
  const srcT = Math.max(0, Number((getCurrentSourceFrame() / ctx.fps).toFixed(2)));
  document.getElementById(which === 'start' ? 'startSec' : 'endSec').value = srcT;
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
    srcVidEl.pause();
  } else if (mode === 'dual') {
    document.getElementById('vmDual').classList.add('active');
    grid.classList.add('dual');
    hudBox.style.display = 'flex'; srcBox.style.display = 'flex';
    syncCompanionTime(0.03);
    if (!outVidEl.paused) srcVidEl.play().catch(() => {});
  } else {
    document.getElementById('vmSrc').classList.add('active');
    hudBox.style.display = 'none'; srcBox.style.display = 'flex';
    outVidEl.pause();
    syncSourceFromHud();
  }
  syncFrameSliderBounds();
  updatePlayPauseButtonState();
  drawTimeline();
}

/* Synchronize play/pause/seek + 60fps broadcast timecode loop */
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
  if (Math.abs((srcVidEl.currentTime || 0) - targetSrcT) > 0.03) {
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

function updatePlayPauseButtonState() {
  const v = getActivePlayer();
  const btn = document.getElementById('playPauseBtn');
  if (!btn) return;
  const playing = Boolean(v && !v.paused && !v.ended && v.readyState >= 2);
  btn.classList.toggle('playing', playing);
  btn.innerHTML = playing ? '&#10074;&#10074; PAUSE' : '&#9654; PLAY / PAUSE';
}

function startPlaybackTelemetryLoop() {
  if (playbackRafId !== null) return;
  const tick = () => {
    const v = getActivePlayer();
    updateTransportReadout();
    drawTimeline();
    updatePlayPauseButtonState();
    if (v && !v.paused && !v.ended) {
      playbackRafId = requestAnimationFrame(tick);
    } else {
      playbackRafId = null;
    }
  };
  playbackRafId = requestAnimationFrame(tick);
}

outVidEl.addEventListener('play', () => {
  if (currentViewMode === 'dual') { syncCompanionTime(0.04); srcVidEl.play().catch(() => {}); }
  updatePlayPauseButtonState();
  startPlaybackTelemetryLoop();
});
outVidEl.addEventListener('pause', () => {
  if (currentViewMode === 'dual') srcVidEl.pause();
  updatePlayPauseButtonState();
  updateTransportReadout();
  drawTimeline();
});
outVidEl.addEventListener('ended', () => updatePlayPauseButtonState());
outVidEl.addEventListener('seeking', () => { syncCompanionTime(0.02); updateTransportReadout(); drawTimeline(); });
outVidEl.addEventListener('timeupdate', () => {
  if (currentViewMode === 'dual' && !outVidEl.paused) syncCompanionTime(0.14);
  updateTransportReadout();
  drawTimeline();
});

srcVidEl.addEventListener('play', () => {
  updatePlayPauseButtonState();
  if (getActivePlayer() === srcVidEl) startPlaybackTelemetryLoop();
});
srcVidEl.addEventListener('pause', () => {
  updatePlayPauseButtonState();
  if (getActivePlayer() === srcVidEl) { updateTransportReadout(); drawTimeline(); }
});
srcVidEl.addEventListener('ended', () => updatePlayPauseButtonState());
srcVidEl.addEventListener('seeking', () => {
  if (currentViewMode === 'src' && !syncingVideos && currentRuling && isFinite(srcVidEl.currentTime)) {
    syncingVideos = true;
    const startOff = getRenderedTrimOffsetSec();
    const spd = Math.max(0.1, (currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0);
    const targetHudT = Math.max(0, (srcVidEl.currentTime - startOff) / spd);
    try { outVidEl.currentTime = Math.min(isFinite(outVidEl.duration) ? outVidEl.duration : 9999, targetHudT); } catch (e) {}
    syncingVideos = false;
  }
  if (getActivePlayer() === srcVidEl) { updateTransportReadout(); drawTimeline(); }
});
srcVidEl.addEventListener('timeupdate', () => {
  if (getActivePlayer() === srcVidEl) {
    updateTransportReadout();
    drawTimeline();
  }
});

function updateTransportReadout() {
  const v = getActivePlayer();
  syncFrameSliderBounds();
  if (!v || !isFinite(v.duration)) return;
  const approxFrame = getCurrentSourceFrame();
  const tr = document.getElementById('timeReadout');
  if (tr) tr.innerText = `${v.currentTime.toFixed(2)}s / ${v.duration.toFixed(2)}s (f=${approxFrame})`;
}

function togglePlayPause() {
  const v = getActivePlayer();
  if (!v || (!currentSource.mode && !currentRuling)) return;
  if (v.paused) v.play().catch(() => {});
  else v.pause();
}

function stepFrames(deltaFrames) {
  if (!currentSource.mode && !currentRuling) return;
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
  if (typeof currentRuling.whistle_frame_idx === 'number') {
    if (currentViewMode === 'src' && outVidEl.src) setViewMode('hud');
    seekToSourceFrame(currentRuling.whistle_frame_idx);
    return;
  }
  if (currentViewMode === 'src') setViewMode('hud');
  const tl = currentRuling.timeline || {};
  const targetT = (typeof tl.rendered_whistle_sec === 'number')
    ? tl.rendered_whistle_sec
    : currentRuling.whistle_timestamp_sec;
  outVidEl.pause();
  outVidEl.currentTime = Math.max(0, targetT);
  syncCompanionTime(0.01);
  updateTransportReadout();
  drawTimeline();
}

/* Secaucus Broadcast Jog/Shuttle Keyboard Shortcuts */
window.addEventListener('keydown', (e) => {
  const target = e.target;
  const tag = (target && target.tagName) ? target.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (target && target.isContentEditable)) {
    return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const reviewPane = document.getElementById('tab-review');
  if (reviewPane && !reviewPane.classList.contains('active')) return;

  if (e.code === 'Space') {
    e.preventDefault();
    if (tag === 'BUTTON') target.blur();
    togglePlayPause();
  } else if (e.code === 'ArrowLeft') {
    e.preventDefault();
    stepFrames(e.shiftKey ? -5 : -1);
  } else if (e.code === 'ArrowRight') {
    e.preventDefault();
    stepFrames(e.shiftKey ? 5 : 1);
  } else if (e.code === 'KeyW') {
    e.preventDefault();
    jumpToWhistle();
  } else if (e.code === 'KeyF') {
    e.preventDefault();
    pinFoulAtPlayhead();
  } else if (e.code === 'KeyC') {
    e.preventDefault();
    pinNoFoulAtPlayhead();
  }
});

/* ================= MULTI-ANGLE VARS CAMERA MATRIX (CAM 01 .. CAM 05) ================= */
function lookupTimelineTelemetryAtFrame(r, targetFrame, smoothWhistleArr) {
  const tl = (r && r.timeline) || {};
  const frames = tl.frames || [];
  const contact = tl.contact || [];
  if (!frames.length) {
    return { contact: Number(r.peak_contact_score || 0.35), whistle: 0.4 };
  }
  let bestIdx = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < frames.length; i++) {
    const d = Math.abs(frames[i] - targetFrame);
    if (d < bestDiff) { bestDiff = d; bestIdx = i; }
  }
  return {
    contact: Number(contact[bestIdx] || 0),
    whistle: Number((smoothWhistleArr && smoothWhistleArr[bestIdx]) || (tl.whistle_signal && tl.whistle_signal[bestIdx]) || 0)
  };
}

function buildCameraViewsModel(r) {
  if (!r) return [];
  const fps = Math.max(1.0, Number(r.fps || 30.0));
  const tl = r.timeline || {};
  const startF = (typeof tl.start_source_frame === 'number') ? tl.start_source_frame : 0;
  const totalF = Math.max(startF + 1, Number(r.total_frames || 150));
  const endF = (typeof tl.end_source_frame === 'number') ? Math.max(startF + 1, tl.end_source_frame) : totalF;
  const wFrame = (typeof r.whistle_frame_idx === 'number') ? r.whistle_frame_idx : Math.round((startF + endF) / 2);
  const smoothW = prepareSmoothWhistleCurve(tl.whistle_signal || [], tl.contact || [], tl.frames || [], wFrame);

  let rawList = [];
  if (Array.isArray(r.camera_views) && r.camera_views.length > 0) {
    rawList = r.camera_views.map(cv => {
      const cf = Math.max(0, Math.min(totalF - 1, Math.round(Number(cv.center_frame ?? cv.frame_idx ?? cv.frame ?? 0))));
      const lk = lookupTimelineTelemetryAtFrame(r, cf, smoothW);
      return {
        center_frame: cf,
        timestamp_sec: Number(cv.timestamp_sec ?? cv.time_sec ?? (cf / fps)),
        attention_weight: Math.max(0, Number(cv.attention_weight ?? cv.attention ?? cv.weight ?? 0)),
        contact_score: Math.max(0, Number(cv.contact_score ?? cv.contact ?? lk.contact)),
        whistle_score: Math.max(0, Number(cv.whistle_score ?? cv.whistle ?? lk.whistle)),
        explicit_primary: Boolean(cv.is_primary || cv.is_primary_whistle)
      };
    });
  } else {
    const attnWeights = Array.isArray(r.view_attention_weights) ? r.view_attention_weights.map(Number) : [];
    const explicitCenters = Array.isArray(r.window_center_frames) && r.window_center_frames.length
      ? r.window_center_frames.map(f => Math.round(Number(f)))
      : null;

    if (explicitCenters) {
      rawList = explicitCenters.map((cf, i) => {
        const clampedF = Math.max(0, Math.min(totalF - 1, cf));
        const lk = lookupTimelineTelemetryAtFrame(r, clampedF, smoothW);
        return {
          center_frame: clampedF,
          timestamp_sec: clampedF / fps,
          attention_weight: Math.max(0, Number(attnWeights[i] ?? (1 / explicitCenters.length))),
          contact_score: lk.contact,
          whistle_score: lk.whistle,
          explicit_primary: false
        };
      });
    } else {
      // Synthesize 5 distinct action camera angles anchored around whistle_frame_idx + local contact peaks
      const kTarget = Math.max(5, attnWeights.length || 5);
      const span = Math.max(1, endF - startF);
      const minGap = Math.max(4, Math.floor(span / 8));
      const candidateFrames = [Math.max(startF, Math.min(endF - 1, wFrame))];

      const framesArr = tl.frames || [];
      const contactArr = tl.contact || [];
      if (framesArr.length > 2) {
        const scored = framesArr.map((fVal, idx) => ({
          f: fVal,
          s: (Number(contactArr[idx] || 0) * 0.7) + (Number(smoothW[idx] || 0) * 0.3)
        })).sort((a, b) => b.s - a.s);
        for (const cand of scored) {
          if (candidateFrames.length >= 5) break;
          if (candidateFrames.every(existing => Math.abs(existing - cand.f) >= minGap)) {
            candidateFrames.push(cand.f);
          }
        }
      }
      for (let slot = 0; candidateFrames.length < Math.min(5, kTarget) && slot < 9; slot++) {
        const frac = (slot + 1) / 10;
        const fCand = Math.max(startF, Math.min(endF - 1, Math.round(startF + frac * (span - 1))));
        if (candidateFrames.every(existing => Math.abs(existing - fCand) >= Math.max(2, Math.floor(minGap * 0.6)))) {
          candidateFrames.push(fCand);
        }
      }
      while (candidateFrames.length < 5) {
        const fCand = Math.max(startF, Math.min(endF - 1, startF + Math.round((candidateFrames.length / 4) * Math.max(0, span - 1))));
        candidateFrames.push(fCand);
      }

      // Assign attention weights (highest weight aligned to whistle anchor if weights exist)
      const sortedAttn = attnWeights.length
        ? [...attnWeights].sort((a, b) => b - a)
        : [0.36, 0.24, 0.17, 0.13, 0.10];
      rawList = candidateFrames.slice(0, 5).map((cf, idx) => {
        const lk = lookupTimelineTelemetryAtFrame(r, cf, smoothW);
        return {
          center_frame: cf,
          timestamp_sec: cf / fps,
          attention_weight: Math.max(0, Number(sortedAttn[idx] ?? 0.08)),
          contact_score: lk.contact,
          whistle_score: lk.whistle,
          explicit_primary: idx === 0
        };
      });
    }
  }

  // Ensure exactly 5 CAM tiles (CAM 01 .. CAM 05) for the broadcast matrix bank
  if (rawList.length < 5) {
    const span = Math.max(1, endF - startF);
    const minGap = Math.max(2, Math.floor(span / 9));
    const anchors = [0.14, 0.32, 0.50, 0.68, 0.86];
    for (const a of anchors) {
      if (rawList.length >= 5) break;
      const cf = Math.max(startF, Math.min(endF - 1, Math.round(startF + a * (span - 1))));
      if (rawList.every(item => Math.abs(item.center_frame - cf) >= minGap)) {
        const lk = lookupTimelineTelemetryAtFrame(r, cf, smoothW);
        rawList.push({
          center_frame: cf,
          timestamp_sec: cf / fps,
          attention_weight: 0.0,
          contact_score: lk.contact,
          whistle_score: lk.whistle,
          explicit_primary: false,
          is_aux: true
        });
      }
    }
    while (rawList.length < 5) {
      const cf = Math.max(startF, Math.min(endF - 1, startF + rawList.length));
      const lk = lookupTimelineTelemetryAtFrame(r, cf, smoothW);
      rawList.push({
        center_frame: cf,
        timestamp_sec: cf / fps,
        attention_weight: 0.0,
        contact_score: lk.contact,
        whistle_score: lk.whistle,
        explicit_primary: false,
        is_aux: true
      });
    }
  } else if (rawList.length > 5) {
    // Preserve whistle-closest view + top-4 highest attention views
    let primaryCand = 0;
    let minD = Infinity;
    rawList.forEach((v, i) => {
      const d = Math.abs(v.center_frame - wFrame);
      if (d < minD) { minD = d; primaryCand = i; }
    });
    const keep = [rawList[primaryCand]];
    rawList
      .filter((_, i) => i !== primaryCand)
      .sort((a, b) => b.attention_weight - a.attention_weight)
      .slice(0, 4)
      .forEach(v => keep.push(v));
    rawList = keep;
  }

  // Normalize attention weights if non-zero sum
  const sumW = rawList.reduce((acc, v) => acc + v.attention_weight, 0);
  if (sumW > 1e-5) {
    rawList.forEach(v => { v.attention_weight = v.attention_weight / sumW; });
  }

  // Sort chronologically left-to-right (CAM 01 .. CAM 05)
  rawList.sort((a, b) => a.center_frame - b.center_frame);

  // Identify Primary Impact Angle (explicit or closest to whistle_frame_idx)
  let primaryIdx = rawList.findIndex(v => v.explicit_primary);
  if (primaryIdx < 0) {
    let bestScore = -Infinity;
    rawList.forEach((v, idx) => {
      const distPenalty = Math.abs(v.center_frame - wFrame) / Math.max(8, fps * 0.45);
      const score = -distPenalty + 0.45 * v.attention_weight + 0.35 * v.whistle_score;
      if (score > bestScore) { bestScore = score; primaryIdx = idx; }
    });
  }

  return rawList.map((v, idx) => ({
    ...v,
    cam_id: idx + 1,
    cam_label: `CAM 0${idx + 1}`,
    is_primary: idx === primaryIdx
  }));
}

function renderCameraMatrix() {
  const grid = document.getElementById('camMatrixGrid');
  if (!grid) return;
  if (!currentRuling) {
    currentCameraViews = [];
    let standbyHtml = '';
    for (let i = 1; i <= 5; i++) {
      standbyHtml += `
        <div class="cam-tile standby">
          <div class="cam-top">
            <span class="cam-id">CAM 0${i}</span>
            <span class="cam-tag">STANDBY</span>
          </div>
          <div class="cam-tc"><span>--.--s</span><span class="cam-frm">F----</span></div>
          <div class="cam-attn-track"><div class="cam-attn-fill" style="width:0%;"></div></div>
          <div class="cam-metrics"><span>ATTN --%</span><span>CNT -.--</span></div>
        </div>`;
    }
    grid.innerHTML = standbyHtml;
    return;
  }

  currentCameraViews = buildCameraViewsModel(currentRuling);
  const maxAttn = Math.max(0.01, ...currentCameraViews.map(v => v.attention_weight));

  grid.innerHTML = currentCameraViews.map(cam => {
    const attnPct = (cam.attention_weight * 100).toFixed(1);
    const barW = Math.max(4, Math.min(100, (cam.attention_weight / maxAttn) * 100)).toFixed(1);
    const badgeHtml = cam.is_primary
      ? '<span class="cam-tag primary" title="Primary Whistle Impact Camera Angle">PRIMARY IMPACT ANGLE</span>'
      : (cam.is_aux ? '<span class="cam-tag">AUX ISO</span>' : '<span class="cam-tag">VARS LOCK</span>');
    return `
      <button type="button" class="cam-tile${cam.is_primary ? ' primary-impact' : ''}"
              onclick="seekToSourceFrame(${cam.center_frame})"
              title="${cam.cam_label} • Frame ${cam.center_frame} (${cam.timestamp_sec.toFixed(2)}s) • Click to cue frame">
        <div class="cam-top">
          <span class="cam-id">${cam.cam_label}</span>
          ${badgeHtml}
        </div>
        <div class="cam-tc">
          <span>${cam.timestamp_sec.toFixed(2)}s</span>
          <span class="cam-frm">F${padDigits(cam.center_frame, 4)}</span>
        </div>
        <div class="cam-attn-track">
          <div class="cam-attn-fill" style="width:${barW}%;"></div>
        </div>
        <div class="cam-metrics">
          <span>ATTN ${attnPct}%</span>
          <span>CNT ${cam.contact_score.toFixed(2)}</span>
        </div>
      </button>`;
  }).join('');
  updateBezelTelemetry();
}

/* ================= SHARED CLIENT-SIDE RULE 12B CALIBRATION (<0.5ms!) ================= */
function softmax3(logits, temp) {
  const t = Math.max(0.25, Math.min(5.0, temp));
  const s = logits.map(v => v / t);
  const m = Math.max(...s);
  const exps = s.map(v => Math.exp(v - m));
  const sum = exps[0] + exps[1] + exps[2];
  return [exps[0] / sum, exps[1] / sum, exps[2] / sum];
}

function computeRecalibratedDecision(ruling, sens, bias, tempOvr) {
  const hasTempOverride = Number(tempOvr) > 0.05;
  const effTemp = hasTempOverride ? Number(tempOvr) : (ruling.calibrated_temperature || 1.0);
  let probs;
  const bp = ruling.base_probabilities;
  const rawViews = ruling.raw_view_logits || [];

  if (!hasTempOverride && bp && typeof bp.no_foul === 'number') {
    probs = [
      Math.max(1e-6, Number(bp.no_foul || 0)),
      Math.max(1e-6, Number(bp.defensive_foul || 0)),
      Math.max(1e-6, Number(bp.offensive_foul || 0))
    ];
  } else if (rawViews.length > 0 && ruling.checkpoint_loaded) {
    if (rawViews.length === 2) {
      const v0 = softmax3(rawViews[0], effTemp);
      const v1 = softmax3(rawViews[1], effTemp);
      probs = [0.54 * v0[0] + 0.46 * v1[0], 0.54 * v0[1] + 0.46 * v1[1], 0.54 * v0[2] + 0.46 * v1[2]];
    } else if (rawViews.length === 1) {
      probs = softmax3(rawViews[0], effTemp);
    } else {
      const perView = rawViews.map(l => softmax3(l, effTemp));
      const vw = ruling.view_attention_weights || [];
      probs = [0, 0, 0];
      if (vw.length === perView.length) {
        const wSum = Math.max(1e-6, vw.reduce((a, b) => a + b, 0));
        perView.forEach((p, idx) => {
          const w = vw[idx] / wSum;
          probs[0] += p[0] * w; probs[1] += p[1] * w; probs[2] += p[2] * w;
        });
      } else {
        perView.forEach(p => {
          probs[0] += p[0] / perView.length;
          probs[1] += p[1] / perView.length;
          probs[2] += p[2] / perView.length;
        });
      }
    }
  } else {
    const srcP = bp || ruling.probabilities || {};
    const baseT = ruling.calibrated_temperature || 1.0;
    const ratio = hasTempOverride ? (baseT / Math.max(0.25, Number(tempOvr))) : 1.0;
    probs = [
      Math.pow(Math.max(1e-6, Number(srcP.no_foul || 0.34)), ratio),
      Math.pow(Math.max(1e-6, Number(srcP.defensive_foul || 0.33)), ratio),
      Math.pow(Math.max(1e-6, Number(srcP.offensive_foul || 0.33)), ratio)
    ];
  }

  let p0 = Math.max(1e-6, probs[0]);
  let p1 = Math.max(1e-6, probs[1]);
  let p2 = Math.max(1e-6, probs[2]);
  let pSum = p0 + p1 + p2;
  p0 /= pSum; p1 /= pSum; p2 /= pSum;

  // 1) Charge/Block bias b in [-0.5, 0.5]: scale p1 *= exp(-1.35 * b), p2 *= exp(+1.35 * b) preserving p1 + p2
  const b = Math.max(-0.5, Math.min(0.5, Number(bias) || 0.0));
  if (Math.abs(b) > 1e-6) {
    const foulMassBefore = p1 + p2;
    if (foulMassBefore > 1e-6) {
      const q1 = p1 * Math.exp(-1.35 * b);
      const q2 = p2 * Math.exp(1.35 * b);
      const qTot = Math.max(1e-9, q1 + q2);
      p1 = foulMassBefore * (q1 / qTot);
      p2 = foulMassBefore * (q2 / qTot);
    }
  }

  // 2) u = (s - 0.65) / 0.35 for s in [0.05, 0.95]; foulGain = exp(1.45 * u + 0.32); normalize [p0, p1, p2]
  const s = Math.max(0.05, Math.min(0.95, isFinite(Number(sens)) ? Number(sens) : 0.65));
  const u = (s - 0.65) / 0.35;
  const foulGain = Math.exp(1.45 * u + 0.32);
  p1 *= foulGain;
  p2 *= foulGain;
  p0 = Math.max(1e-6, p0);
  p1 = Math.max(1e-6, p1);
  p2 = Math.max(1e-6, p2);
  pSum = p0 + p1 + p2;
  p0 /= pSum; p1 /= pSum; p2 /= pSum;

  // 3) foulTotal = p1 + p2, foulThresh = clamp(0.53 - 0.15 * u, 0.30, 0.74)
  //    Decision is 0 (No Foul) if p0 > max(p1, p2) AND foulTotal < foulThresh; else winning foul class (1 if p1 >= p2 else 2)
  const foulTotal = p1 + p2;
  const foulThresh = Math.max(0.30, Math.min(0.74, 0.53 - 0.15 * u));
  let predId;
  if (p0 > Math.max(p1, p2) && foulTotal < foulThresh) {
    predId = 0;
  } else {
    predId = (p1 >= p2) ? 1 : 2;
  }

  // Guarantee coherent bar lengths on split-foul calls: winning foul bar is never shorter than No-Foul bar
  if (predId !== 0) {
    const pWin = (predId === 1) ? p1 : p2;
    if (p0 >= pWin) {
      const delta = Math.min(p0 - 1e-4, 0.5 * (p0 - pWin) + 0.012);
      p0 -= delta;
      if (predId === 1) p1 += delta;
      else p2 += delta;
    }
  }

  const outProbs = [p0, p1, p2];
  const adjFoulTotal = p1 + p2;
  const classConf = outProbs[predId];
  const primaryConf = (predId === 0) ? p0 : adjFoulTotal;
  return {
    predId,
    probs: outProbs,
    confidence: classConf,
    primaryConfidence: primaryConf,
    foulTotal: adjFoulTotal,
    foulThresh
  };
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
  renderHeroCard(currentRuling, recal);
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

function renderHeroCard(r, recalObj) {
  const predId = recalObj.predId;
  const probsArr = recalObj.probs;
  const classConf = recalObj.confidence;
  const foulTotal = recalObj.foulTotal;
  const primaryConf = recalObj.primaryConfidence;

  const col = CLASS_COLORS[predId] || '#22C55E';
  const hero = document.getElementById('rulingHero');
  hero.style.borderLeftColor = col;

  document.getElementById('heroMeta').innerHTML =
    `&bull; <b>${r.profile_used.toUpperCase()}</b> (${r.device_used}) &bull; ` +
    (r.checkpoint_loaded ? `CKPT: <b>${r.checkpoint_name}</b>` : `BASELINE ${r.backbone_arch.toUpperCase()}`);

  // Review Confidence Grade Badge (>=58% CALL CONFIRMED, 46-58% CALL STANDS, <46% MARGINAL)
  const gradeConf = primaryConf;
  const gradeEl = document.getElementById('reviewGradeBadge');
  gradeEl.classList.remove('confirmed', 'stands', 'marginal');
  if (gradeConf >= 0.58) {
    gradeEl.innerText = 'CALL CONFIRMED';
    gradeEl.classList.add('confirmed');
  } else if (gradeConf >= 0.46) {
    gradeEl.innerText = 'CALL STANDS';
    gradeEl.classList.add('stands');
  } else {
    gradeEl.innerText = 'MARGINAL — FLOOR OFFICIAL REVIEW';
    gradeEl.classList.add('marginal');
  }

  const callEl = document.getElementById('heroCall');
  callEl.innerText = CLASS_CALLS[predId];
  callEl.style.color = col;

  // Prominent Primary Ruling Confidence / Total Foul Probability + Winning Call
  const primaryBanner = document.getElementById('primaryProbBanner');
  const primaryLbl = document.getElementById('primaryProbLabel');
  const confEl = document.getElementById('heroConf');
  const winClassEl = document.getElementById('winClassConf');

  if (predId === 0) {
    primaryLbl.innerText = 'CLEAN CONTEST PROB';
    primaryBanner.innerHTML =
      `CLEAN CONTEST PROBABILITY: <b style="color:${col};">${(probsArr[0] * 100).toFixed(1)}%</b> &nbsp;|&nbsp; ` +
      `CALL: <b style="color:#FFF;">${CLASS_SHORT_CALLS[0]}</b> &nbsp;|&nbsp; FOUL MASS: ${(foulTotal * 100).toFixed(1)}%`;
    confEl.innerText = `${(probsArr[0] * 100).toFixed(1)}%`;
    winClassEl.innerText = `FOUL THRESH: ${(recalObj.foulThresh * 100).toFixed(0)}%`;
  } else {
    primaryLbl.innerText = 'FOUL PROBABILITY';
    primaryBanner.innerHTML =
      `FOUL PROBABILITY: <b style="color:${col};">${(foulTotal * 100).toFixed(1)}%</b> &nbsp;|&nbsp; ` +
      `CALL: <b style="color:#FFF;">${CLASS_SHORT_CALLS[predId]}</b> (${(classConf * 100).toFixed(1)}%)`;
    confEl.innerText = `${(primaryConf * 100).toFixed(1)}%`;
    winClassEl.innerText = `CLASS CONF: ${(classConf * 100).toFixed(1)}%`;
  }
  confEl.style.color = col;

  const [pNo, pDef, pOff] = probsArr.map(v => v * 100);
  document.getElementById('barNo').style.width = `${pNo.toFixed(1)}%`;
  document.getElementById('barDef').style.width = `${pDef.toFixed(1)}%`;
  document.getElementById('barOff').style.width = `${pOff.toFixed(1)}%`;
  document.getElementById('pctNo').innerText = `${pNo.toFixed(1)}%`;
  document.getElementById('pctDef').innerText = `${pDef.toFixed(1)}%`;
  document.getElementById('pctOff').innerText = `${pOff.toFixed(1)}%`;
  [0, 1, 2].forEach(idx => {
    const row = document.getElementById('pbarRow' + idx);
    if (row) row.classList.toggle('winning', idx === predId);
  });

  const vAttn = r.view_attention_weights || [];
  const attnPills = vAttn.map((w, i) => `<span class="vpill">CAM 0${i + 1}: ${(w * 100).toFixed(0)}%</span>`).join('');
  document.getElementById('heroFooter').innerHTML =
    `<div class="vars-pills-left">` +
    `<span class="vpill">BALL-BOX: ${r.ball_box_side}px</span>` +
    `<span class="vpill">TEMP T*=${(r.calibrated_temperature || 1.0).toFixed(2)}</span>` +
    `<span class="vpill">DETECTOR: ${r.detector_used}</span>` +
    (attnPills ? `${attnPills}` : '') +
    `</div>`;
}

/* ================= MULTI-TRACK HAWK-EYE TELEMETRY OSCILLOSCOPE ================= */
const tlCanvas = document.getElementById('timelineCanvas');
let isScrubbingTl = false;

function prepareSmoothWhistleCurve(rawSignal, contactArr, framesArr, whistleFrame) {
  const n = contactArr.length;
  if (!n) return [];
  let arr;
  if (Array.isArray(rawSignal) && rawSignal.length === n) {
    arr = rawSignal.map(v => Math.max(0, Math.min(1, Number(v) || 0)));
  } else {
    arr = new Array(n).fill(0);
  }

  // Detect sparse zero gaps (e.g. older JSONs where only 16 sparse window samples were written)
  const nz = [];
  for (let i = 0; i < n; i++) {
    if (arr[i] > 0.005) nz.push(i);
  }

  let neededGapBridge = false;
  if (nz.length >= 2) {
    for (let k = 0; k < nz.length - 1; k++) {
      const i0 = nz[k];
      const i1 = nz[k + 1];
      const gap = i1 - i0;
      if (gap > 1 && gap <= 22) {
        let interiorZeros = true;
        for (let m = i0 + 1; m < i1; m++) {
          if (arr[m] > 0.005) { interiorZeros = false; break; }
        }
        if (interiorZeros) {
          neededGapBridge = true;
          for (let m = i0 + 1; m < i1; m++) {
            const t = (m - i0) / gap;
            arr[m] = arr[i0] * (1 - t) + arr[i1] * t;
          }
        }
      }
    }
    // Soften outer shoulders of sparse clusters
    const firstNz = nz[0], lastNz = nz[nz.length - 1];
    for (let d = 1; d <= 3; d++) {
      if (firstNz - d >= 0 && arr[firstNz - d] === 0) arr[firstNz - d] = arr[firstNz] * Math.pow(0.48, d);
      if (lastNz + d < n && arr[lastNz + d] === 0) arr[lastNz + d] = arr[lastNz] * Math.pow(0.48, d);
    }
  } else if (nz.length <= 1) {
    // Fallback continuous impact envelope around whistleFrame modulated by contact proximity
    neededGapBridge = true;
    const sigma = Math.max(2.5, n * 0.055);
    let wIdx = Math.round(n * 0.5);
    if (framesArr && framesArr.length === n && typeof whistleFrame === 'number') {
      let bestD = Infinity;
      framesArr.forEach((f, idx) => {
        const d = Math.abs(f - whistleFrame);
        if (d < bestD) { bestD = d; wIdx = idx; }
      });
    }
    for (let i = 0; i < n; i++) {
      const g = Math.exp(-0.5 * Math.pow((i - wIdx) / sigma, 2));
      const c = Math.max(0.15, Number(contactArr[i] || 0));
      arr[i] = Math.max(arr[i], Math.min(1.0, 0.12 * c + 0.85 * g * Math.max(0.45, c)));
    }
  }

  const rawPeak = Math.max(...arr, 0);
  // Apply 3-tap [0.25, 0.50, 0.25] broadcast smoothing pass (2 passes if sparse gaps were bridged)
  const passes = neededGapBridge ? 2 : 1;
  let cur = arr;
  for (let p = 0; p < passes; p++) {
    const next = new Array(n);
    for (let i = 0; i < n; i++) {
      const prevV = cur[Math.max(0, i - 1)];
      const midV = cur[i];
      const nextV = cur[Math.min(n - 1, i + 1)];
      next[i] = 0.25 * prevV + 0.50 * midV + 0.25 * nextV;
    }
    cur = next;
  }
  const smoothPeak = Math.max(...cur, 1e-6);
  if (rawPeak > 0.02 && smoothPeak < rawPeak) {
    const gain = Math.min(1.35, rawPeak / smoothPeak);
    cur = cur.map(v => Math.min(1.0, v * gain));
  }
  return cur;
}

function getTimelineDurationSec() {
  if (currentRuling && currentRuling.timeline) {
    const tl = currentRuling.timeline;
    if (isFinite(outVidEl.duration) && outVidEl.duration > 0) return outVidEl.duration;
    if (typeof tl.rendered_duration_sec === 'number' && tl.rendered_duration_sec > 0) return tl.rendered_duration_sec;
  }
  const v = getActivePlayer();
  return (v && isFinite(v.duration) && v.duration > 0) ? v.duration : 1.0;
}

function getTimelineCurrentSec() {
  if (currentRuling) {
    if (currentViewMode !== 'src' && isFinite(outVidEl.currentTime)) {
      return outVidEl.currentTime;
    }
    return sourceFrameToHudTimelineSec(getCurrentSourceFrame());
  }
  const v = getActivePlayer();
  return (v && isFinite(v.currentTime)) ? v.currentTime : 0;
}

function scrubTimelineFromClientX(clientX) {
  const rect = tlCanvas.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
  if (currentRuling) {
    const ctx = getClipFrameContext();
    const targetFrame = Math.round(ctx.startFrame + frac * Math.max(1, ctx.endFrame - 1 - ctx.startFrame));
    seekToSourceFrame(targetFrame);
  } else if (currentSource.mode && isFinite(srcVidEl.duration) && srcVidEl.duration > 0) {
    srcVidEl.pause();
    srcVidEl.currentTime = frac * srcVidEl.duration;
    updateTransportReadout();
    drawTimeline();
  }
}

tlCanvas.addEventListener('mousedown', e => { isScrubbingTl = true; scrubTimelineFromClientX(e.clientX); });
window.addEventListener('mousemove', e => { if (isScrubbingTl) scrubTimelineFromClientX(e.clientX); });
window.addEventListener('mouseup', () => { isScrubbingTl = false; });
tlCanvas.addEventListener('touchstart', e => {
  if (e.touches && e.touches.length) { isScrubbingTl = true; scrubTimelineFromClientX(e.touches[0].clientX); }
}, { passive: true });
tlCanvas.addEventListener('touchmove', e => {
  if (isScrubbingTl && e.touches && e.touches.length) scrubTimelineFromClientX(e.touches[0].clientX);
}, { passive: true });
window.addEventListener('touchend', () => { isScrubbingTl = false; });

function drawTimeline() {
  if (!tlCanvas) return;
  const dpr = window.devicePixelRatio || 1;
  const cssW = tlCanvas.clientWidth || 900;
  const cssH = tlCanvas.clientHeight || 112;
  if (tlCanvas.width !== Math.round(cssW * dpr) || tlCanvas.height !== Math.round(cssH * dpr)) {
    tlCanvas.width = Math.round(cssW * dpr);
    tlCanvas.height = Math.round(cssH * dpr);
  }
  const ctx = tlCanvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const padT = 12, padB = 17;
  const plotH = cssH - padT - padB;

  // Broadcast Oscilloscope Graticule Grid
  ctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
  ctx.lineWidth = 1;
  [0.0, 0.25, 0.5, 0.75, 1.0].forEach(g => {
    const y = padT + plotH * (1 - g);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cssW, y); ctx.stroke();
  });
  for (let vx = 1; vx < 12; vx++) {
    const x = (vx / 12) * cssW;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
  }

  if (!currentRuling || !currentRuling.timeline || !(currentRuling.timeline.contact || []).length) {
    ctx.fillStyle = '#64748B';
    ctx.font = '700 10.5px "JetBrains Mono", "SF Mono", ui-monospace, monospace';
    ctx.fillText('HAWK-EYE OSCILLOSCOPE STANDBY // EXECUTE VARS REVIEW TO PLOT MULTI-TRACK TELEMETRY', 16, padT + plotH / 2 + 3);
    if (currentSource.mode && isFinite(srcVidEl.duration) && srcVidEl.duration > 0) {
      const px = Math.max(1, Math.min(cssW - 1, ((srcVidEl.currentTime || 0) / srcVidEl.duration) * cssW));
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, cssH - padB); ctx.stroke();
    }
    ctx.restore();
    return;
  }

  const tl = currentRuling.timeline;
  const contact = tl.contact || [];
  const dur = Math.max(0.05, getTimelineDurationSec());
  const times = tl.rendered_times || [];
  const sampleX = (i, len) => {
    const tVal = (times[i] !== undefined) ? times[i] : ((i / Math.max(1, len - 1)) * dur);
    return Math.max(0, Math.min(cssW, (tVal / dur) * cssW));
  };

  // 1) Camera Cut Markers (from shot_cut_frames AND/OR shot_cut_timestamps)
  const cutSecs = [];
  const cutFramesSrc = Array.isArray(currentRuling.shot_cut_frames)
    ? currentRuling.shot_cut_frames
    : (Array.isArray(tl.shot_cut_frames) ? tl.shot_cut_frames : []);
  cutFramesSrc.forEach(fIdx => {
    const s = sourceFrameToHudTimelineSec(Number(fIdx));
    if (s > 0.04 && s < dur - 0.04) cutSecs.push(s);
  });
  if (Array.isArray(currentRuling.shot_cut_timestamps)) {
    currentRuling.shot_cut_timestamps.forEach(sVal => {
      const s = Number(sVal);
      if (s > 0.04 && s < dur - 0.04 && cutSecs.every(existing => Math.abs(existing - s) > 0.09)) {
        cutSecs.push(s);
      }
    });
  }
  cutSecs.forEach(scT => {
    const x = (scT / dur) * cssW;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH - padB); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#94A3B8';
    ctx.font = '800 9px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText('CUT', Math.min(cssW - 24, x + 3), 10);
  });

  // 2) Player Closing / Speed Energy Trace (Cyan #06B6D4)
  const offSpd = tl.offense_speed || tl.off_speed || [];
  const defSpd = tl.defense_speed || tl.def_speed || [];
  if (offSpd.length === contact.length || defSpd.length === contact.length) {
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.78)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < contact.length; i++) {
      const oV = Number(offSpd[i] || 0);
      const dV = Number(defSpd[i] || 0);
      const energy = (offSpd.length && defSpd.length) ? (0.62 * oV + 0.38 * dV) : (oV || dV);
      const x = sampleX(i, contact.length);
      const y = padT + plotH * (1 - Math.min(1.0, energy / 1.35));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // 3) Contact Proximity Index (Amber #F59E0B filled area + crisp line)
  const ambGrad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  ambGrad.addColorStop(0, 'rgba(245, 158, 11, 0.34)');
  ambGrad.addColorStop(1, 'rgba(245, 158, 11, 0.02)');
  ctx.beginPath();
  contact.forEach((c, i) => {
    const x = sampleX(i, contact.length);
    const y = padT + plotH * (1 - Math.min(1.0, Math.max(0, c)));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#F59E0B';
  ctx.lineWidth = 1.9;
  ctx.stroke();
  ctx.lineTo(sampleX(contact.length - 1, contact.length), padT + plotH);
  ctx.lineTo(sampleX(0, contact.length), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = ambGrad;
  ctx.fill();

  // 4) Whistle Impact Signal (Crimson/Magenta #F43F5E continuous smoothed curve)
  const smoothWhistle = prepareSmoothWhistleCurve(
    tl.whistle_signal || [],
    contact,
    tl.frames || [],
    currentRuling.whistle_frame_idx
  );
  if (smoothWhistle.length === contact.length) {
    ctx.save();
    ctx.shadowColor = 'rgba(244, 63, 94, 0.45)';
    ctx.shadowBlur = 6;
    ctx.strokeStyle = '#F43F5E';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    smoothWhistle.forEach((v, i) => {
      const x = sampleX(i, smoothWhistle.length);
      const y = padT + plotH * (1 - Math.min(1.0, Math.max(0, v)));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  }

  // 5) Glowing Whistle Impact Beacon
  const wSec = (typeof tl.rendered_whistle_sec === 'number')
    ? tl.rendered_whistle_sec
    : sourceFrameToHudTimelineSec(currentRuling.whistle_frame_idx || 0);
  const wx = Math.max(2, Math.min(cssW - 2, (wSec / dur) * cssW));
  ctx.save();
  ctx.shadowColor = '#F43F5E';
  ctx.shadowBlur = 10;
  ctx.strokeStyle = '#F43F5E';
  ctx.lineWidth = 2.2;
  ctx.beginPath(); ctx.moveTo(wx, 0); ctx.lineTo(wx, cssH - padB); ctx.stroke();
  ctx.restore();

  ctx.fillStyle = '#F43F5E';
  ctx.font = '800 9.5px "JetBrains Mono", ui-monospace, monospace';
  const wLabel = `WHISTLE ${currentRuling.whistle_timestamp_sec.toFixed(2)}s`;
  ctx.fillText(wLabel, Math.min(cssW - 88, wx + 5), 11);

  // 6) Official Pinned Foul & Clean Flags
  if (pinnedFoulFrame !== null) {
    const pfSec = sourceFrameToHudTimelineSec(pinnedFoulFrame);
    const pfx = Math.max(2, Math.min(cssW - 2, (pfSec / dur) * cssW));
    ctx.strokeStyle = '#FDA4AF';
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(pfx, 0); ctx.lineTo(pfx, cssH - padB); ctx.stroke();
    ctx.fillStyle = '#FDA4AF';
    ctx.font = '800 9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(`FOUL F${padDigits(pinnedFoulFrame, 4)}`, Math.min(cssW - 76, pfx + 4), 22);
  }
  if (pinnedNoFoulFrame !== null) {
    const nfSec = sourceFrameToHudTimelineSec(pinnedNoFoulFrame);
    const nfx = Math.max(2, Math.min(cssW - 2, (nfSec / dur) * cssW));
    ctx.strokeStyle = '#22C55E';
    ctx.lineWidth = 2.1;
    ctx.setLineDash([3, 2]);
    ctx.beginPath(); ctx.moveTo(nfx, 0); ctx.lineTo(nfx, cssH - padB); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#22C55E';
    ctx.font = '800 9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(`CLEAN F${padDigits(pinnedNoFoulFrame, 4)}`, Math.min(cssW - 82, nfx + 4), 33);
  }

  // 7) Live Broadcast Playhead Cursor
  const curT = getTimelineCurrentSec();
  const px = Math.max(1, Math.min(cssW - 1, (curT / dur) * cssW));
  ctx.strokeStyle = '#FFFFFF';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, cssH - padB); ctx.stroke();
  ctx.fillStyle = '#FFFFFF';
  ctx.beginPath();
  ctx.moveTo(px - 4, 0); ctx.lineTo(px + 4, 0); ctx.lineTo(px, 6);
  ctx.closePath(); ctx.fill();
  ctx.beginPath(); ctx.arc(px, padT + plotH, 3.5, 0, Math.PI * 2); ctx.fill();

  // 8) Tabular Timecode Axis Ticks
  ctx.fillStyle = '#64748B';
  ctx.font = '700 9.5px "JetBrains Mono", ui-monospace, monospace';
  const nTicks = 6;
  for (let i = 0; i <= nTicks; i++) {
    const f = i / nTicks;
    const tx = f * (cssW - 30);
    ctx.fillText(`${(f * dur).toFixed(1)}s`, tx, cssH - 3);
  }
  ctx.restore();
}

/* ================= STATUS, LED TELEMETRY & CHECKPOINTS LOADER ================= */
function formatAcceleratorBadge(deviceLabel) {
  const raw = String(deviceLabel || 'CPU');
  const up = raw.toUpperCase();
  if (up.includes('MPS')) return { text: 'MPS • APPLE SILICON', cls: 'led-dot' };
  if (up.includes('CUDA')) {
    const shortGpu = raw.split('(')[0].trim().toUpperCase();
    return { text: `CUDA • ${shortGpu || 'GPU'}`, cls: 'led-dot' };
  }
  return { text: `CPU • ${raw.toUpperCase()}`, cls: 'led-dot amber' };
}

async function refreshStatus(selectCkpt) {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();

    const acc = formatAcceleratorBadge(s.device_label);
    const accelEl = document.getElementById('accelPill');
    const accelLed = document.getElementById('accelLed');
    if (accelEl) accelEl.innerText = acc.text;
    if (accelLed) accelLed.className = acc.cls;

    document.getElementById('statusPill').innerText =
      s.checkpoint_loaded ? s.checkpoint_name : 'PRETRAINED BASELINE';
    const modelLed = document.getElementById('modelLed');
    if (modelLed) modelLed.className = s.checkpoint_loaded ? 'led-dot cyan' : 'led-dot amber';

    if (s.tubes_stats) {
      const totTubes = s.tubes_stats.total_tubes || 0;
      const usrTubes = s.tubes_stats.user_tubes || 0;
      const cpEl = document.getElementById('corpusPill');
      if (cpEl) cpEl.innerText = usrTubes > 0 ? `${totTubes} TUBES (+${usrTubes} HITL)` : `${totTubes} TUBES`;
    }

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
      sampleWrap.innerHTML = '<span style="font-size:11px;color:var(--muted);">No local feeds yet — click <b>+ FETCH NBA FEED</b> or drop an MP4 above.</span>';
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

    // Checkpoint table & validation summary cards in Tab 2
    const ckptTbl = document.getElementById('ckptTable');
    const details = s.checkpoint_details || [];
    if (details.length) {
      const activeCk = details.find(d => d.name === s.checkpoint_name) || details[0];
      if (activeCk && !tunePollTimer) {
        if (activeCk.val_acc !== null) {
          document.getElementById('tuneMetricAcc').innerText = `${(activeCk.val_acc * 100).toFixed(1)}%`;
          document.getElementById('tuneMetricBal').innerText = `${(activeCk.val_acc * 100).toFixed(1)}%`;
        }
        if (activeCk.val_macro_f1 !== null) {
          document.getElementById('tuneMetricF1').innerText = activeCk.val_macro_f1.toFixed(3);
        }
        if (activeCk.temperature) {
          document.getElementById('tuneMetricTemp').innerText = Number(activeCk.temperature).toFixed(3);
        }
      }
      ckptTbl.innerHTML = details.map(ck => {
        const metricsTxt = ck.val_macro_f1 !== null
          ? `F1: <b>${ck.val_macro_f1.toFixed(3)}</b> &bull; ACC: <b>${(ck.val_acc * 100).toFixed(1)}%</b>`
          : `T*=${ck.temperature}`;
        return `<div class="ckpt-item">
          <div>
            <div class="tabular" style="font-weight:800;color:#F8FAFC;">${ck.name}</div>
            <div class="tabular" style="font-size:10.5px;color:var(--muted);">${ck.backbone_arch.toUpperCase()} &bull; ${ck.size_mb} MB &bull; ${metricsTxt}</div>
          </div>
          <button type="button" class="mini-btn" style="flex:0;white-space:nowrap;padding:5px 9px;" onclick="activateCheckpoint('${ck.name}')">LOAD IN VARS</button>
        </div>`;
      }).join('');
    } else {
      ckptTbl.innerHTML = '<div style="font-size:11.5px;color:var(--muted);font-family:var(--mono);">NO TRAINED .PT CHECKPOINTS IN weights/</div>';
    }
  } catch (e) {}
}

function activateCheckpoint(name) {
  const sel = document.getElementById('ckptSelect');
  sel.value = name;
  switchTab('review');
}

/* ================= EVALUATION SUBMISSION & PROGRESS POLLING ================= */
function updateProgressUI(frac, msg, elapsedSec) {
  document.getElementById('progFill').style.width = `${Math.max(6, Math.round(frac * 100))}%`;
  document.getElementById('progMsg').innerText = (msg || 'PROCESSING...').toUpperCase();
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
    document.getElementById('heroCall').innerText = 'SELECT A TEST FEED OR DROP AN MP4 CLIP FIRST';
    return;
  }
  const btn = document.getElementById('submitBtn');
  const progCard = document.getElementById('progressCard');
  const jobId = 'job_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7);

  btn.disabled = true;
  document.getElementById('rerenderBtn').classList.remove('show');
  progCard.classList.add('show');
  updateProgressUI(
    0.08,
    reuseCachedOnly ? 'RE-RENDERING VARS BROADCAST HUD FROM CACHED TRAJECTORY...' : 'LOCKING BALL-BOX & INITIALIZING VARS PIPELINE...',
    0.0
  );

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
  }, 300);

  try {
    const resp = await fetch('/api/evaluate', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      document.getElementById('heroCall').innerText = 'VARS ERROR: ' + (data.error || resp.statusText);
      document.getElementById('heroCall').style.color = '#F43F5E';
    } else {
      if (data.clip_id) currentSource.clipId = data.clip_id;
      applyEvaluationResult(data, currentSource.label || data.clip_label || 'Clip');
    }
  } catch (err) {
    document.getElementById('heroCall').innerText = 'REQUEST FAILED: ' + err;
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

  // Coherent shared Rule 12B calibration render
  const sens = Number(document.getElementById('sensitivity').value);
  const bias = Number(document.getElementById('cbBias').value);
  const temp = Number(document.getElementById('tempOvr').value);
  const recal = computeRecalibratedDecision(r, sens, bias, temp);
  renderHeroCard(r, recal);

  // Topbar Decision Latency LED Pill
  const decSec = (typeof r.decision_latency_sec === 'number' && r.decision_latency_sec > 0)
    ? r.decision_latency_sec
    : r.latency_sec;
  const latPill = document.getElementById('latencyPill');
  const latLed = document.getElementById('latencyLed');
  if (latPill) latPill.innerText = `DECISION LATENCY: ${decSec.toFixed(1)}s | TARGET <15s`;
  if (latLed) latLed.className = (decSec < 15.0) ? 'led-dot' : 'led-dot amber';

  // Load Annotated Broadcast HUD Video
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
  document.getElementById('jumpWhistleBtn').innerHTML =
    `&#9889; JUMP TO WHISTLE IMPACT &bull; ${r.whistle_timestamp_sec.toFixed(2)}s [F${padDigits(r.whistle_frame_idx, 4)}]`;

  renderCameraMatrix();
  syncFrameSliderBounds();
  renderPinChips();

  // KPIs
  document.getElementById('kpiWhistle').innerText = `${r.whistle_timestamp_sec.toFixed(2)}s`;
  document.getElementById('kpiWhistleSub').innerText =
    `FRM ${padDigits(r.whistle_frame_idx, 4)} / ${padDigits(r.total_frames || 0, 4)}`;
  document.getElementById('kpiContact').innerText = r.peak_contact_score.toFixed(2);
  document.getElementById('kpiBodies').innerText = `${r.bodies_in_ball_box} bodies inside Ball-Box`;
  document.getElementById('kpiLock').innerText = `${Math.round(r.ball_detection_rate * 100)}%`;
  document.getElementById('kpiBoxSide').innerText = `Single ${r.ball_box_side}px Kalman lock`;
  document.getElementById('kpiLatency').innerText = `${decSec.toFixed(2)}s`;
  document.getElementById('kpiWindows').innerText =
    `Total w/ HUD: ${r.latency_sec.toFixed(1)}s • ${r.inference_windows_evaluated} VARS views`;

  // Multi-track Hawk-Eye Timeline & Raw JSON
  document.getElementById('timelineWrap').style.display = 'block';
  setTimeout(drawTimeline, 50);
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
  document.getElementById('historyCount').innerText = `${sessionHistory.length} PLAYS`;
  wrap.innerHTML = '';
  sessionHistory.forEach((item) => {
    const r = item.data.ruling;
    const recal = computeRecalibratedDecision(r, 0.65, 0.0, 0.0);
    const col = CLASS_COLORS[recal.predId] || '#38BDF8';
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip tabular';
    b.style.borderLeft = `3px solid ${col}`;
    b.innerText = `${item.label} • ${(recal.primaryConfidence * 100).toFixed(0)}%`;
    b.onclick = () => applyEvaluationResult(item.data, item.label, true);
    wrap.appendChild(b);
  });
}

async function addClipToTuning() {
  const msg = document.getElementById('teachMsg');
  if (!currentSource.mode) { msg.innerText = 'SELECT OR INGEST A REPLAY CLIP FIRST.'; return; }
  msg.innerText = 'EXTRACTING BALL-BOX TUBE, 16-D POSE & WHISTLE SUPERVISION TO data/tubes/...';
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
      msg.innerText = 'ERROR: ' + d.error;
    } else {
      const nSaved = (typeof d.saved_tubes === 'number') ? d.saved_tubes : ((d.saved_tubes || []).length || 1);
      const wTxt = (d.foul_frame_idx !== null && d.foul_frame_idx !== undefined)
        ? ` | FOUL @ FRM ${padDigits(d.foul_frame_idx, 4)}`
        : '';
      const nfTxt = (d.no_foul_frame_idx !== null && d.no_foul_frame_idx !== undefined)
        ? ` + CLEAN @ FRM ${padDigits(d.no_foul_frame_idx, 4)}`
        : '';
      msg.innerText =
        `LOGGED ${d.play_id} (${d.class_name.toUpperCase()}, +${nSaved} TUBE${nSaved > 1 ? 'S' : ''}${wTxt}${nfTxt}) • ` +
        `CORPUS: ${d.stats.total_tubes} (${d.stats.real_base_tubes || 0} BASE + ${d.stats.user_tubes || 0} OVERRIDE)`;
    }
    refreshStatus();
  } catch (err) {
    msg.innerText = 'FAILED: ' + err;
  }
}

/* ================= TAB 2: OFFICIAL FINE-TUNE & CALIBRATION LAB ================= */
let baseDataPollTimer = null;
async function buildBaseDataset() {
  const btn = document.getElementById('buildBaseBtn');
  const stEl = document.getElementById('baseBuildStatus');
  const targetClips = Number(document.getElementById('baseTargetClips').value || 360);
  btn.disabled = true;
  stEl.style.display = 'block';
  stEl.innerText = `INITIALIZING ${targetClips} BALANCED NBA BASE CLIPS...`;

  try {
    const r = await fetch('/api/build_base_dataset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_clips: targetClips, replay_quality: 'sd' })
    });
    const d = await r.json();
    if (d.error) {
      stEl.innerText = 'ERROR: ' + d.error;
      btn.disabled = false;
      return;
    }
  } catch (err) {
    stEl.innerText = 'FAILED: ' + err;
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
  document.getElementById('tuneStatus').innerText = 'GENERATING 24 SYNTHETIC 3-CLASS DIAGNOSTIC TUBES...';
  await fetch('/api/seed_demo', { method: 'POST' });
  await refreshStatus();
  document.getElementById('tuneStatus').innerText = 'SYNTHETIC 3-CLASS TUBES READY — PRESS EXECUTE L2-SP FINE-TUNING.';
}

function drawLineChart(canvasId, seriesList, yMinFixed, yMaxFixed) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 440, h = cv.clientHeight || 168;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const ctx = cv.getContext('2d');
  ctx.save(); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padL = 40, padR = 14, padT = 24, padB = 22;
  const pw = w - padL - padR, ph = h - padT - padB;

  ctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
  [0, 0.5, 1].forEach(f => {
    const y = padT + ph * (1 - f);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
  });

  const ptsCount = Math.max(...seriesList.map(s => s.values.length), 0);
  if (ptsCount === 0) {
    ctx.fillStyle = '#64748B';
    ctx.font = '700 10.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText('AWAITING L2-SP EPOCH TELEMETRY...', 18, h / 2 + 3);
    ctx.restore();
    return;
  }

  const allVals = seriesList.flatMap(s => s.values);
  const yMin = (yMinFixed !== null) ? yMinFixed : Math.min(...allVals) * 0.92;
  const yMax = (yMaxFixed !== null) ? yMaxFixed : Math.max(yMin + 0.05, Math.max(...allVals) * 1.08);

  [0, 0.5, 1].forEach(f => {
    const y = padT + ph * (1 - f);
    ctx.fillStyle = '#64748B';
    ctx.font = '700 9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText((yMin + f * (yMax - yMin)).toFixed(2), 4, y + 3);
  });

  let lx = padL;
  seriesList.forEach(s => {
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, 7, 10, 3);
    ctx.fillStyle = '#CBD5E1';
    ctx.font = '700 10px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(s.label, lx + 14, 12);
    lx += ctx.measureText(s.label).width + 26;
  });

  seriesList.forEach(s => {
    if (!s.values.length) return;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.1;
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
      ctx.beginPath(); ctx.arc(x, y, 2.8, 0, Math.PI * 2); ctx.fill();
    });
  });
  ctx.restore();
}

function renderConfusionMatrix(cm) {
  if (!Array.isArray(cm) || cm.length !== 3) return;
  const names = ['NO FOUL', 'DEF FOUL', 'OFF CHARGE'];
  const maxVal = Math.max(1, ...cm.flat());
  let html = '<table class="cm-table"><thead><tr><th>TRUE \\ PRED</th>' +
    names.map(n => `<th>${n}</th>`).join('') + '</tr></thead><tbody>';
  for (let r = 0; r < 3; r++) {
    const rowSum = Math.max(1, cm[r].reduce((a, b) => a + b, 0));
    html += `<tr><th>${names[r]}</th>`;
    for (let c = 0; c < 3; c++) {
      const val = cm[r][c];
      const pct = Math.round((val / rowSum) * 100);
      const alpha = 0.12 + 0.58 * (val / maxVal);
      const bg = r === c
        ? `rgba(16, 185, 129, ${alpha.toFixed(2)})`
        : `rgba(244, 63, 94, ${(alpha * 0.72).toFixed(2)})`;
      html += `<td class="cm-cell" style="background:${bg};">${val}<div style="font-size:9.5px;color:#CBD5E1;font-weight:700;">${pct}%</div></td>`;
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
    document.getElementById('tuneStatus').innerText = 'ERROR: ' + d.error;
    btn.disabled = false; return;
  }

  tunePollTimer = setInterval(async () => {
    try {
      const sr = await fetch('/api/tune_status');
      const st = await sr.json();
      document.getElementById('tuneStatus').innerText = st.message;
      const totEp = Math.max(1, st.total_epochs || payload.epochs);
      const curEp = st.current_epoch || 0;
      document.getElementById('tuneEpochBadge').innerText = st.running ? `EPOCH ${padDigits(curEp, 2)}/${padDigits(totEp, 2)}` : 'CALIBRATED';
      document.getElementById('tuneProgFill').style.width = `${Math.round((curEp / totEp) * 100)}%`;

      const hist = st.history || [];
      if (hist.length) {
        drawLineChart('lossCanvas', [
          { label: 'TRAIN', color: '#38BDF8', values: hist.map(h => h.train_loss) },
          { label: 'VAL', color: '#F59E0B', values: hist.map(h => h.val_loss) }
        ], 0.0, null);
        drawLineChart('f1Canvas', [
          { label: 'MACRO-F1', color: '#06B6D4', values: hist.map(h => h.val_macro_f1) },
          { label: 'BAL-ACC', color: '#C084FC', values: hist.map(h => h.val_balanced_acc ?? h.val_acc) },
          { label: 'VAL-ACC', color: '#22C55E', values: hist.map(h => h.val_acc) }
        ], 0.0, 1.02);

        const latest = (st.last_result && st.last_result.best_metrics) ? st.last_result.best_metrics : hist[hist.length - 1];
        if (latest) {
          if (typeof latest.val_acc === 'number') {
            document.getElementById('tuneMetricAcc').innerText = `${(latest.val_acc * 100).toFixed(1)}%`;
          }
          if (typeof latest.val_macro_f1 === 'number') {
            document.getElementById('tuneMetricF1').innerText = latest.val_macro_f1.toFixed(3);
          }
          const bal = latest.val_balanced_acc ?? latest.val_acc;
          if (typeof bal === 'number') {
            document.getElementById('tuneMetricBal').innerText = `${(bal * 100).toFixed(1)}%`;
          }
          if (st.last_result && typeof st.last_result.calibrated_temperature === 'number') {
            document.getElementById('tuneMetricTemp').innerText = st.last_result.calibrated_temperature.toFixed(3);
          }
          if (latest.confusion_matrix) renderConfusionMatrix(latest.confusion_matrix);
        }
      }

      if (st.last_result) {
        document.getElementById('tuneJson').innerText = JSON.stringify(st.last_result, null, 2);
        document.getElementById('tuneJsonDrawer').style.display = 'block';
      }
      if (!st.running) {
        clearInterval(tunePollTimer);
        tunePollTimer = null;
        btn.disabled = false;
        document.getElementById('tuneProgFill').style.width = st.error ? '0%' : '100%';
        if (st.saved_name) refreshStatus(st.saved_name);
      }
    } catch (e) {}
  }, 600);
}

window.addEventListener('resize', () => {
  drawTimeline();
});
renderCameraMatrix();
drawTimeline();
drawLineChart('lossCanvas', [], 0, 1);
drawLineChart('f1Canvas', [], 0, 1);
updateBezelTelemetry();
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
