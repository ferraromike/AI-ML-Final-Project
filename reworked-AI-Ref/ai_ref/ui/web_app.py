"""Product Web App: Full Referee Controls + Interactive Model Fine-Tuning (Tornado & Gradio)."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import json
import logging
import socket
import tempfile
import threading
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai_ref.constants import (
    ANNOTATED_DIR,
    CLASS_HEX_COLORS,
    TUBES_DIR,
    WEIGHTS_DIR,
    ensure_data_directories,
    list_available_checkpoints,
)
from ai_ref.data.preprocess import (
    add_labeled_clip_for_tuning,
    generate_synthetic_demo_tubes,
    get_tubes_dataset_stats,
)
from ai_ref.inference.referee import AIRefereeEngine, select_default_checkpoint
from ai_ref.profiles import configure_runtime_environment, get_hardware_profile, is_running_in_colab
from ai_ref.training.trainer import train_ai_referee

logger = logging.getLogger("ai_ref.ui")

_ENGINE_CACHE: Dict[str, AIRefereeEngine] = {}
_UPLOAD_CACHE: OrderedDict[str, Path] = OrderedDict()
_UPLOAD_LOCK = threading.Lock()
_LAST_UPLOADED_VIDEO: Optional[Path] = None


def _get_or_store_uploaded_clip(filename: str, body: bytes) -> Path:
    """Persist up to 3 recent uploaded clips by content hash so slider tweaks & tuning reuse cached tracking/logits."""
    suffix = Path(filename or "clip.mp4").suffix or ".mp4"
    digest = hashlib.blake2b(body, digest_size=12).hexdigest()
    with _UPLOAD_LOCK:
        cached_p = _UPLOAD_CACHE.get(digest)
        if cached_p is not None and cached_p.exists() and cached_p.stat().st_size == len(body):
            _UPLOAD_CACHE.move_to_end(digest)
            return cached_p
        dest = Path(tempfile.gettempdir()) / f"ai_ref_upload_{digest}{suffix}"
        dest.write_bytes(body)
        _UPLOAD_CACHE[digest] = dest
        while len(_UPLOAD_CACHE) > 3:
            _, old_p = _UPLOAD_CACHE.popitem(last=False)
            old_p.unlink(missing_ok=True)
        return dest
_TUNE_LOCK = threading.Lock()
_TUNE_STATE: Dict[str, Any] = {
    "running": False,
    "message": "Idle — ready to fine-tune.",
    "current_epoch": 0,
    "total_epochs": 0,
    "last_result": None,
    "error": None,
}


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


def _get_cached_engine(
    profile_name: str,
    detector_mode: str = "basketball_yolo11s",
    checkpoint_choice: Optional[str] = None,
) -> AIRefereeEngine:
    ckpt_str = (checkpoint_choice or "auto").strip()
    key = f"{profile_name}::{detector_mode}::{ckpt_str}"
    if key not in _ENGINE_CACHE:
        prof = get_hardware_profile(profile_name, detector_mode=detector_mode)
        configure_runtime_environment(prof)
        ckpt_arg: Optional[Path | str] = None if ckpt_str in ("", "auto") else ckpt_str
        _ENGINE_CACHE[key] = AIRefereeEngine(profile=prof, checkpoint_path=ckpt_arg)
    return _ENGINE_CACHE[key]


def _invalidate_engine_cache() -> None:
    _ENGINE_CACHE.clear()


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
        f"<div style='padding:16px 20px;border-radius:12px;border-left:6px solid {color};"
        f"background:#161a26;color:#f2f4f8;font-family:system-ui,sans-serif;'>"
        f"<div style='font-size:12px;text-transform:uppercase;letter-spacing:0.08em;color:#9aa4b8;'>"
        f"AI Referee Ball-Box Call &bull; {ruling_dict['profile_used'].upper()} ({ruling_dict['device_used']})"
        f"</div>"
        f"<div style='font-size:22px;font-weight:700;color:{color};margin:6px 0;'>"
        f"{ruling_dict['predicted_display_call']} ({ruling_dict['confidence'] * 100:.1f}%)"
        f"</div>"
        f"<div style='font-size:13px;color:#64dfdf;margin-bottom:6px;'>"
        f"Single Ball Watch Box: <b>{ruling_dict.get('ball_box_side', 0)}px</b> &nbsp;|&nbsp; "
        f"<span style='color:#ffd166;'>Bodies Inside Ball Box @ Peak: <b>{ruling_dict.get('bodies_in_ball_box', 0)}</b></span>"
        f"{attn_str}"
        f"</div>"
        f"<div style='font-size:13px;color:#cfd6e4;margin-bottom:8px;'>"
        f"No Foul: <b>{p_no:.1f}%</b> &bull; Defensive Foul: <b>{p_def:.1f}%</b> &bull; Offensive Foul: <b>{p_off:.1f}%</b>"
        f"</div>"
        f"<div style='font-size:12px;color:#b8c2d6;'>"
        f"In-Box Peak / Whistle @ <b>{ruling_dict['whistle_timestamp_sec']:.2f}s</b> "
        f"(Frame {ruling_dict['whistle_frame_idx']}) &bull; "
        f"In-Box Contact: <b>{ruling_dict['peak_contact_score']:.2f}</b> &bull; "
        f"Ball Lock: <b>{ruling_dict['ball_detection_rate'] * 100:.0f}%</b> &bull; "
        f"Latency: <b>{ruling_dict['latency_sec']:.2f}s</b><br/>"
        f"<span style='font-size:11px;color:#8892a6;'>{ckpt_note}</span>"
        f"</div></div>"
    )


def build_gradio_interface(default_checkpoint: Optional[str] = None) -> Any:
    """Build the 2-Tab Gradio `Blocks` application (Review Play + Tune Model)."""
    import gradio as gr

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
            return None, "Please upload or drop a basketball video clip first.", {}, {}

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

    def _gradio_add_sample(video_file: Any, cls_choice: str, start_s: float, end_s: float, box_scale: float) -> str:
        if isinstance(video_file, dict):
            video_file = video_file.get("name") or video_file.get("video") or video_file.get("path")
        if not video_file:
            return "Upload a video clip in the player first before adding it to the tuning set."
        cls_map = {"0: No Foul": 0, "1: Defensive Foul": 1, "2: Offensive Foul": 2}
        engine = _get_cached_engine("auto", "basketball_yolo11s", default_checkpoint)
        s_val, e_val, bs_val = float(start_s or 0.0), float(end_s or 0.0), float(box_scale)
        cached_tt = engine.get_cached_track_and_peak_tube(video_file, s_val, e_val, bs_val)
        res = add_labeled_clip_for_tuning(
            video_path=video_file,
            class_id=cls_map.get(cls_choice, 0),
            profile=engine.profile,
            start_sec=s_val,
            end_sec=e_val,
            ball_box_scale=bs_val,
            shared_tracker=engine.tracker,
            cached_track_and_tube=cached_tt,
        )
        return f"Saved `{res['play_id']}` ({res['class_name']}). Dataset now has {res['stats']['total_tubes']} tubes: {res['stats']['by_class']}"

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

    with gr.Blocks(title="AI Referee — Studio & Model Tuner") as demo:
        gr.Markdown(
            "# AI Referee Studio: Ball-Focused On-Ball Officiating & Model Tuner\n"
            "Powered by **Basketball-Fine-Tuned `YOLO11s`** + **`Swin3D-S` (49.8M)** + **`YOLOv11-Pose` Contact Kinematics**."
        )
        with gr.Tabs():
            with gr.TabItem("1. Review Play & Referee Controls"):
                with gr.Row():
                    with gr.Column(scale=5):
                        video_in = gr.Video(label="Basketball Video Clip")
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
                                label="Replay Speed",
                            )
                        sens_sl = gr.Slider(0.20, 0.80, value=0.50, step=0.05, label="Whistle Sensitivity")
                        bias_sl = gr.Slider(
                            -0.30,
                            0.30,
                            value=0.0,
                            step=0.05,
                            label="Charge <-> Block Balance (-Def / +Off)",
                        )
                        temp_sl = gr.Slider(
                            0.0,
                            2.50,
                            value=0.0,
                            step=0.10,
                            label="Temperature Override (0 = Calibrated Default)",
                        )
                        box_scale_sl = gr.Slider(
                            0.70,
                            1.40,
                            value=1.00,
                            step=0.05,
                            label="Ball Box Size Multiplier",
                        )
                        with gr.Row():
                            ball_box_cb = gr.Checkbox(True, label="Show Ball Box")
                            spot_cb = gr.Checkbox(True, label="Ball Spotlight & Trail")
                            hud_cb = gr.Checkbox(True, label="Referee HUD")
                        run_btn = gr.Button("Review Play with AI Referee", variant="primary")

                        with gr.Accordion("Teach Referee: Add This Clip to Tuning Dataset", open=False):
                            lbl_dd = gr.Dropdown(
                                ["0: No Foul", "1: Defensive Foul", "2: Offensive Foul"],
                                value="1: Defensive Foul",
                                label="True On-Ball Ruling",
                            )
                            add_btn = gr.Button("Save Clip to Tuning Set")
                            add_msg = gr.Markdown()

                    with gr.Column(scale=6):
                        banner_html = gr.HTML()
                        video_out = gr.Video(label="Annotated Ball-Focused Referee HUD")
                        probs_label = gr.Label(num_top_classes=3, label="3-Class Referee Probabilities")
                        telemetry_json = gr.JSON(label="Detailed Frame & Ball Telemetry")

            with gr.TabItem("2. Fine-Tune / Adapt Model"):
                gr.Markdown(
                    "Fine-tune the AI Referee directly on your scraped/added tubes in `data/tubes/` "
                    "and hot-reload the resulting `.pt` checkpoint into Tab 1."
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
                    ep_sl = gr.Slider(1, 30, value=8, step=1, label="Epochs")
                    lr_num = gr.Number(value=0.0003, label="Learning Rate")
                    gamma_sl = gr.Slider(0.5, 3.0, value=1.5, step=0.25, label="Focal Loss Gamma")
                    drop_sl = gr.Slider(0.10, 0.60, value=0.35, step=0.05, label="Head Dropout")
                save_txt = gr.Textbox(value="tuned_ai_ref.pt", label="Output Checkpoint Filename (in weights/)")
                tune_btn = gr.Button("Start Model Fine-Tuning", variant="primary")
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
            inputs=[video_in, lbl_dd, start_num, end_num, box_scale_sl],
            outputs=[add_msg],
        )
        tune_btn.click(
            fn=_gradio_tune,
            inputs=[init_dd, arch_dd, bmode_dd, ep_sl, lr_num, gamma_sl, drop_sl, save_txt],
            outputs=[tune_json, ckpt_dd],
        )

    return demo


_LOCAL_STUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AI Referee Studio — Review &amp; Model Tuner</title>
<style>
  :root { --bg:#0b0e14; --panel:#141925; --border:#263047; --accent:#2563eb; --text:#eef2f8; --muted:#95a2b8; }
  body { background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,sans-serif; margin:0; padding:22px; }
  .wrap { max-width:1220px; margin:0 auto; }
  .header { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:14px; }
  h1 { margin:0; font-size:23px; letter-spacing:-0.01em; }
  .pill { background:#162238; border:1px solid #2b4570; color:#8ecae6; padding:6px 13px; border-radius:999px; font-size:12px; }
  .tabs { display:flex; gap:8px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:10px; }
  .tab-btn { background:#151b28; color:var(--muted); border:1px solid var(--border); padding:9px 18px; border-radius:8px; cursor:pointer; font-weight:600; font-size:14px; }
  .tab-btn.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  .tab-pane { display:none; }
  .tab-pane.active { display:block; }
  .grid { display:grid; grid-template-columns:430px 1fr; gap:20px; align-items:start; }
  @media (max-width:920px) { .grid { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px; }
  .sec-title { font-size:12px; text-transform:uppercase; letter-spacing:0.08em; color:#7ea8ff; margin:14px 0 8px 0; font-weight:700; }
  .sec-title:first-child { margin-top:0; }
  .row2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .row3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; }
  label { display:block; font-size:12px; color:#c3cde0; margin-top:8px; margin-bottom:4px; font-weight:600; }
  input[type=file], input[type=number], input[type=text], select {
    width:100%; background:#0b0e14; color:#fff; border:1px solid #33405c; border-radius:7px; padding:7px 9px; box-sizing:border-box; font-size:13px;
  }
  input[type=range] { width:100%; accent-color:var(--accent); margin:4px 0; }
  .checks { display:grid; grid-template-columns:1fr 1fr; gap:6px; margin-top:8px; font-size:12px; color:#cbd5e8; }
  .checks label { display:flex; align-items:center; gap:6px; font-weight:500; margin:2px 0; cursor:pointer; }
  .btn { margin-top:14px; width:100%; padding:11px; background:var(--accent); color:#fff; font-weight:700; border:none; border-radius:8px; cursor:pointer; font-size:14px; }
  .btn:hover { background:#1d4ed8; }
  .btn.secondary { background:#23304a; border:1px solid #384c73; margin-top:10px; padding:9px; font-size:13px; }
  .btn:disabled { opacity:0.55; cursor:wait; }
  video { width:100%; border-radius:10px; margin-top:14px; background:#000; border:1px solid #28324a; }
  pre { background:#0b0e14; padding:12px; border-radius:8px; overflow:auto; font-size:12px; color:#b9c8e2; margin-top:12px; max-height:260px; }
  .status-box { color:#a8b4ca; font-size:13px; padding:12px 14px; border-radius:9px; background:#0f1420; border:1px solid #222b40; }
  .teach-bar { margin-top:14px; padding-top:12px; border-top:1px solid var(--border); }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>AI Referee Studio &mdash; Ball-Focused On-Ball Foul Detector</h1>
    <div class="pill" id="statusPill">Loading status...</div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('review', this)">1. Review Play &amp; Live Controls</button>
    <button class="tab-btn" onclick="switchTab('tune', this)">2. Fine-Tune / Train Model</button>
  </div>

  <!-- TAB 1: REVIEW PLAY -->
  <div id="tab-review" class="tab-pane active">
    <div class="grid">
      <div class="card">
        <form id="refForm">
          <div class="sec-title">Clip &amp; Trim</div>
          <label>Basketball Video (.mp4, .mov, .webm)</label>
          <input type="file" id="videoFile" accept="video/*" required />
          <div class="row2">
            <div><label>Start Trim (sec)</label><input type="number" id="startSec" value="0" min="0" step="0.5" /></div>
            <div><label>End Trim (0 = full)</label><input type="number" id="endSec" value="0" min="0" step="0.5" /></div>
          </div>

          <div class="sec-title">Model &amp; Ball Tracker</div>
          <label>Checkpoint (.pt in weights/)</label>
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
                <option value="basketball_yolo11s" selected>Basketball-YOLO11s (Locked)</option>
                <option value="yolo11n">YOLOv11n (Ultra-Lite)</option>
              </select>
            </div>
          </div>

          <div class="sec-title">Live Decision Calibration</div>
          <label>Whistle Sensitivity: <span id="sVal">0.50</span></label>
          <input type="range" id="sensitivity" min="0.20" max="0.80" step="0.05" value="0.50" oninput="document.getElementById('sVal').innerText=Number(this.value).toFixed(2)" />
          <label>Charge &harr; Block Balance (-Def / +Off): <span id="bVal">0.00</span></label>
          <input type="range" id="cbBias" min="-0.30" max="0.30" step="0.05" value="0.00" oninput="document.getElementById('bVal').innerText=Number(this.value).toFixed(2)" />
          <label>Temperature Override (0 = Auto): <span id="tVal">0.00</span></label>
          <input type="range" id="tempOvr" min="0.00" max="2.50" step="0.10" value="0.00" oninput="document.getElementById('tVal').innerText=Number(this.value).toFixed(2)" />

          <div class="sec-title">Ball Box &amp; Replay Overlays</div>
          <label>Ball Box Size Multiplier: <span id="bbVal">1.00</span>x</label>
          <input type="range" id="ballBoxScale" min="0.70" max="1.40" step="0.05" value="1.00" oninput="document.getElementById('bbVal').innerText=Number(this.value).toFixed(2)" />
          <div class="checks">
            <label><input type="checkbox" id="ballBoxOn" checked /> Show Single Ball Box</label>
            <label><input type="checkbox" id="spotOn" checked /> Ball Spotlight &amp; Trail</label>
            <label><input type="checkbox" id="hudOn" checked /> Referee HUD Panel</label>
          </div>
          <label>Playback Export Speed</label>
          <select id="playSpeed">
            <option value="1.0" selected>1.0x Real-Time Broadcast</option>
            <option value="0.5">0.5x Slow-Motion Instant Replay</option>
          </select>

          <button type="submit" class="btn" id="submitBtn">Review Play with AI Referee</button>
        </form>

        <div class="teach-bar">
          <div class="sec-title">Teach Referee (Add Clip to Tuning Set)</div>
          <div class="row2">
            <select id="trueLabel">
              <option value="0">0: No Foul (Legal)</option>
              <option value="1" selected>1: Defensive On-Ball Foul</option>
              <option value="2">2: Offensive On-Ball Foul</option>
            </select>
            <button type="button" class="btn secondary" style="margin-top:0;" onclick="addClipToTuning()">+ Save to Tuning Set</button>
          </div>
          <div id="teachMsg" style="font-size:12px;color:#8ecae6;margin-top:6px;"></div>
        </div>
      </div>

      <div class="card">
        <div id="banner" class="status-box">Choose an on-ball basketball clip and click <b>Review Play with AI Referee</b>.</div>
        <video id="outVideo" controls playsinline style="display:none;"></video>
        <pre id="jsonOut" style="display:none;"></pre>
      </div>
    </div>
  </div>

  <!-- TAB 2: FINE-TUNE MODEL -->
  <div id="tab-tune" class="tab-pane">
    <div class="grid">
      <div class="card">
        <div class="sec-title">Tuning Dataset (`data/tubes/`)</div>
        <div id="datasetStats" class="status-box">Checking tubes...</div>
        <button type="button" class="btn secondary" onclick="seedDemoTubes()">Generate Synthetic Demo Tubes (for quick test)</button>

        <div class="sec-title">Fine-Tuning Hyperparameters</div>
        <label>Initialize Weights From</label>
        <select id="tuneInit">
          <option value="warm" selected>Current Checkpoint in weights/ (Warm-Start)</option>
          <option value="fresh">Fresh Pretrained Video Backbone</option>
        </select>
        <div class="row2">
          <div>
            <label>Video Backbone</label>
            <select id="tuneArch">
              <option value="swin3d_s" selected>Swin3D-S (49.8M Strong)</option>
              <option value="r2plus1d_18">R(2+1)D-18 (31.5M Lite)</option>
            </select>
          </div>
          <div>
            <label>Tuning Depth</label>
            <select id="tuneMode">
              <option value="frozen_cached" selected>Fast Head + Role/Pose (Seconds!)</option>
              <option value="partial_finetune">Partial 3D Stage + Head</option>
              <option value="full_finetune">Full End-to-End Fine-Tune</option>
            </select>
          </div>
        </div>
        <div class="row2">
          <div><label>Epochs</label><input type="number" id="tuneEpochs" value="8" min="1" max="40" /></div>
          <div><label>Learning Rate</label><input type="number" id="tuneLr" value="0.0003" step="0.00005" /></div>
        </div>
        <div class="row2">
          <div><label>Focal Loss Gamma</label><input type="number" id="tuneGamma" value="1.5" min="0.5" max="3.5" step="0.25" /></div>
          <div><label>Head Dropout</label><input type="number" id="tuneDropout" value="0.35" min="0.05" max="0.65" step="0.05" /></div>
        </div>
        <label>Save Tuned Checkpoint As (inside weights/)</label>
        <input type="text" id="tuneSaveName" value="tuned_ai_ref.pt" />
        <button type="button" class="btn" id="tuneBtn" onclick="startModelTuning()">Run Model Fine-Tuning</button>
      </div>

      <div class="card">
        <div class="sec-title">Live Training &amp; Validation Results</div>
        <div id="tuneStatus" class="status-box">Idle &mdash; configure hyperparameters on the left and click <b>Run Model Fine-Tuning</b>.</div>
        <pre id="tuneJson" style="display:none;"></pre>
      </div>
    </div>
  </div>
</div>

<script>
function switchTab(name, btnEl) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btnEl.classList.add('active');
  if (name === 'tune') refreshStatus();
}

async function refreshStatus(selectCkpt) {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    document.getElementById('statusPill').innerText =
      (s.checkpoint_loaded ? ('Active: ' + s.checkpoint_name) : 'Baseline') + ' • ' + s.device_label;
    const sel = document.getElementById('ckptSelect');
    const prev = selectCkpt || sel.value;
    sel.innerHTML = '';
    (s.checkpoints || ['auto']).forEach(c => {
      const opt = document.createElement('option');
      opt.value = c; opt.innerText = c === 'auto' ? 'auto (Best Available)' : c;
      if (c === prev) opt.selected = true;
      sel.appendChild(opt);
    });
    if (s.tubes_stats) {
      const bc = s.tubes_stats.by_class || {};
      document.getElementById('datasetStats').innerHTML =
        `Total Preprocessed Tubes: <b>${s.tubes_stats.total_tubes}</b><br/>` +
        `No Foul: <b>${bc.no_foul || 0}</b> &bull; Defensive Foul: <b>${bc.defensive_foul || 0}</b> &bull; Offensive Foul: <b>${bc.offensive_foul || 0}</b>`;
    }
  } catch (e) {}
}
refreshStatus();

document.getElementById('refForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const fInput = document.getElementById('videoFile');
  if (!fInput.files.length) return;
  const btn = document.getElementById('submitBtn');
  const banner = document.getElementById('banner');
  btn.disabled = true; btn.innerText = 'Tracking Ball Box & Evaluating...';
  banner.className = 'status-box';
  banner.innerText = 'Locking single Ball Box onto basketball & evaluating in-box foul contact...';

  const fd = new FormData();
  fd.append('video', fInput.files[0]);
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

  try {
    const resp = await fetch('/api/evaluate', { method:'POST', body:fd });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      banner.innerText = 'Error: ' + (data.error || resp.statusText);
    } else {
      banner.className = ''; banner.innerHTML = data.banner_html;
      const vid = document.getElementById('outVideo');
      vid.src = data.video_url + '?t=' + Date.now();
      vid.style.display = 'block'; vid.load();
      const pre = document.getElementById('jsonOut');
      pre.innerText = JSON.stringify(data.ruling, null, 2); pre.style.display = 'block';
    }
  } catch (err) {
    banner.innerText = 'Request failed: ' + err;
  } finally {
    btn.disabled = false; btn.innerText = 'Review Play with AI Referee';
  }
});

async function addClipToTuning() {
  const fInput = document.getElementById('videoFile');
  const msg = document.getElementById('teachMsg');
  if (!fInput.files.length) { msg.innerText = 'Choose a video file above first.'; return; }
  msg.innerText = 'Extracting single Ball-Box tube & 16-D in-box contact features...';
  const fd = new FormData();
  fd.append('video', fInput.files[0]);
  fd.append('class_id', document.getElementById('trueLabel').value);
  fd.append('start_sec', document.getElementById('startSec').value);
  fd.append('end_sec', document.getElementById('endSec').value);
  fd.append('ball_box_scale', document.getElementById('ballBoxScale').value);
  const r = await fetch('/api/add_sample', { method:'POST', body:fd });
  const d = await r.json();
  msg.innerText = d.error ? ('Error: ' + d.error) : (`Saved ${d.play_id} (${d.class_name})! Total tubes: ${d.stats.total_tubes}`);
  refreshStatus();
}

async function seedDemoTubes() {
  document.getElementById('tuneStatus').innerText = 'Generating synthetic 3-class ball-focused tubes...';
  await fetch('/api/seed_demo', { method:'POST' });
  await refreshStatus();
  document.getElementById('tuneStatus').innerText = 'Demo tubes ready! Click Run Model Fine-Tuning.';
}

let pollTimer = null;
async function startModelTuning() {
  const btn = document.getElementById('tuneBtn');
  btn.disabled = true;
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
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)
  });
  const d = await r.json();
  if (d.error) { document.getElementById('tuneStatus').innerText = 'Error: ' + d.error; btn.disabled = false; return; }
  pollTimer = setInterval(async () => {
    const sr = await fetch('/api/tune_status');
    const st = await sr.json();
    document.getElementById('tuneStatus').innerText = st.message;
    if (st.last_result) {
      const pre = document.getElementById('tuneJson');
      pre.innerText = JSON.stringify(st.last_result, null, 2);
      pre.style.display = 'block';
    }
    if (!st.running) {
      clearInterval(pollTimer);
      btn.disabled = false;
      if (st.saved_name) refreshStatus(st.saved_name);
    }
  }, 800);
}
</script>
</body>
</html>
"""


def _launch_tornado_fallback_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    default_checkpoint: Optional[str] = None,
    open_browser: bool = True,
) -> None:
    import tornado.httpserver
    import tornado.web

    ensure_data_directories()
    actual_port = _find_available_port(host, port)
    prof_preview = get_hardware_profile("auto")

    class IndexHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.write(_LOCAL_STUDIO_HTML)

    class StatusHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            ckpt_p = select_default_checkpoint(
                prof_preview,
                Path(default_checkpoint) if default_checkpoint else None,
            )
            self.write(
                json.dumps(
                    {
                        "status": "ok",
                        "profile": prof_preview.name,
                        "device_label": prof_preview.device_label,
                        "checkpoint_loaded": ckpt_p is not None,
                        "checkpoint_name": ckpt_p.name if ckpt_p is not None else "none",
                        "checkpoints": _checkpoint_choices(default_checkpoint),
                        "tubes_stats": get_tubes_dataset_stats(TUBES_DIR),
                    }
                )
            )

    class EvaluateHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            files = self.request.files.get("video")
            if not files:
                self.set_status(400)
                self.write(json.dumps({"error": "No video file uploaded."}))
                return

            file_info = files[0]
            suffix = Path(file_info["filename"]).suffix or ".mp4"
            ckpt_choice = self.get_body_argument("checkpoint", default_checkpoint or "auto")
            profile_choice = self.get_body_argument("profile", "auto")
            detector_choice = self.get_body_argument("detector", "basketball_yolo11s")
            start_sec = float(self.get_body_argument("start_sec", "0") or 0.0)
            end_sec = float(self.get_body_argument("end_sec", "0") or 0.0)
            sensitivity = float(self.get_body_argument("sensitivity", "0.50") or 0.50)
            cb_bias = float(self.get_body_argument("charge_block_bias", "0.0") or 0.0)
            temp_val = float(self.get_body_argument("temperature", "0.0") or 0.0)
            ball_box_scale = float(self.get_body_argument("ball_box_scale", "1.0") or 1.0)
            ball_box_on = self.get_body_argument("ball_box_on", "1") == "1"
            spot_on = self.get_body_argument("spot_on", "1") == "1"
            hud_on = self.get_body_argument("hud_on", "1") == "1"
            play_speed = float(self.get_body_argument("playback_speed", "1.0") or 1.0)

            tmp_in = _get_or_store_uploaded_clip(file_info["filename"], file_info["body"])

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
                )
                return {"out_name": out_name, "ruling": ruling.to_dict()}

            try:
                loop = asyncio.get_running_loop()
                out = await loop.run_in_executor(None, _run_sync)
                r_dict = out["ruling"]
                self.write(
                    json.dumps(
                        {
                            "banner_html": _format_ruling_markdown(r_dict),
                            "video_url": f"/annotated/{out['out_name']}",
                            "ruling": r_dict,
                        }
                    )
                )
            except Exception as exc:
                logger.exception("Web evaluation failed")
                self.set_status(500)
                self.write(json.dumps({"error": str(exc)}))

    class AddSampleHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            files = self.request.files.get("video")
            if not files:
                self.set_status(400)
                self.write(json.dumps({"error": "No video uploaded."}))
                return
            file_info = files[0]
            cls_id = int(self.get_body_argument("class_id", "1"))
            start_sec = float(self.get_body_argument("start_sec", "0") or 0.0)
            end_sec = float(self.get_body_argument("end_sec", "0") or 0.0)
            ball_box_scale = float(self.get_body_argument("ball_box_scale", "1.0") or 1.0)
            tmp_in = _get_or_store_uploaded_clip(file_info["filename"], file_info["body"])

            def _add_sync() -> Dict[str, Any]:
                engine = _get_cached_engine("auto", "basketball_yolo11s", default_checkpoint)
                cached_tt = engine.get_cached_track_and_peak_tube(tmp_in, start_sec, end_sec, ball_box_scale)
                return add_labeled_clip_for_tuning(
                    video_path=tmp_in,
                    class_id=cls_id,
                    profile=engine.profile,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    ball_box_scale=ball_box_scale,
                    shared_tracker=engine.tracker,
                    cached_track_and_tube=cached_tt,
                )

            try:
                loop = asyncio.get_running_loop()
                res = await loop.run_in_executor(None, _add_sync)
                self.write(json.dumps(res))
            except Exception as exc:
                self.set_status(500)
                self.write(json.dumps({"error": str(exc)}))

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
                _TUNE_STATE["running"] = True
                _TUNE_STATE["error"] = None
                _TUNE_STATE["last_result"] = None
                _TUNE_STATE["saved_name"] = None
                _TUNE_STATE["message"] = "Initializing model & dataset..."

            def _bg_train() -> None:
                try:
                    stats = get_tubes_dataset_stats(TUBES_DIR)
                    if stats["total_tubes"] < 3:
                        _TUNE_STATE["message"] = "No tubes found — generating synthetic 3-class tubes first..."
                        generate_synthetic_demo_tubes(num_samples_per_class=8, output_dir=TUBES_DIR)

                    arch = str(params.get("backbone_arch") or "swin3d_s")
                    bmode = str(params.get("backbone_mode") or "frozen_cached")
                    epochs = int(params.get("epochs") or 8)
                    lr = float(params.get("lr") or 3e-4)
                    gamma = float(params.get("focal_gamma") or 1.5)
                    drop = float(params.get("dropout") or 0.35)
                    max_samples = int(params.get("max_samples") or 0)
                    raw_name = Path(str(params.get("save_name") or "tuned_ai_ref.pt").strip()).name
                    if not raw_name.endswith(".pt"):
                        raw_name += ".pt"

                    prof = get_hardware_profile("auto", backbone_arch=arch)
                    configure_runtime_environment(prof)
                    init_ckpt = select_default_checkpoint(prof) if params.get("init_mode") == "warm" else None

                    def _on_epoch(rec: Dict[str, Any]) -> None:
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
                    _TUNE_STATE["saved_name"] = raw_name
                    _TUNE_STATE["message"] = (
                        f"Completed! Saved weights/{raw_name} (Best Acc: {bm.get('val_acc', 0) * 100:.1f}%, "
                        f"Macro-F1: {bm.get('val_macro_f1', 0):.3f}) — active in Tab 1!"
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

    app = tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/status", StatusHandler),
            (r"/api/evaluate", EvaluateHandler),
            (r"/api/add_sample", AddSampleHandler),
            (r"/api/seed_demo", SeedDemoHandler),
            (r"/api/tune", TuneHandler),
            (r"/api/tune_status", TuneStatusHandler),
            (r"/annotated/(.*)", tornado.web.StaticFileHandler, {"path": str(ANNOTATED_DIR)}),
        ]
    )

    url_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{url_host}:{actual_port}"

    async def _serve_forever() -> None:
        server = tornado.httpserver.HTTPServer(app, max_buffer_size=512 * 1024 * 1024)
        server.listen(actual_port, address=host)
        ckpt_p = select_default_checkpoint(prof_preview)
        ckpt_msg = ckpt_p.name if ckpt_p is not None else "Pretrained Baseline"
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


def launch_web_app(
    host: str = "127.0.0.1",
    port: int = 7860,
    share: Optional[bool] = None,
    checkpoint_path: Optional[str] = None,
    open_browser: bool = True,
) -> None:
    ensure_data_directories()
    in_colab = is_running_in_colab()
    use_share = in_colab if share is None else bool(share)

    try:
        import gradio as gr

        try:
            gr.close_all()
        except Exception:
            pass
        demo = build_gradio_interface(default_checkpoint=checkpoint_path)
        effective_port = None if in_colab else _find_available_port(host, port)
        demo.launch(
            server_name=host,
            server_port=effective_port,
            share=use_share,
            inbrowser=(open_browser and not in_colab),
        )
    except ImportError:
        logger.info("Launching built-in AI Referee Studio Web App...")
        _launch_tornado_fallback_server(
            host=host,
            port=port,
            default_checkpoint=checkpoint_path,
            open_browser=open_browser,
        )
