"""Lightweight Local & Colab Web App (Gradio Blocks + Fixed Async Tornado Local UI)."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import tempfile
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ai_ref.constants import ANNOTATED_DIR, CLASS_HEX_COLORS, ensure_data_directories
from ai_ref.inference.referee import AIRefereeEngine, select_default_checkpoint
from ai_ref.profiles import configure_runtime_environment, get_hardware_profile, is_running_in_colab

logger = logging.getLogger("ai_ref.ui")

_ENGINE_CACHE: Dict[str, AIRefereeEngine] = {}


def _find_available_port(host: str, preferred_port: int, max_tries: int = 15) -> int:
    """Return `preferred_port` if free, or the next open TCP port."""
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


def _get_cached_engine(profile_name: str, checkpoint_path: Optional[str] = None) -> AIRefereeEngine:
    key = f"{profile_name}::{checkpoint_path or 'default'}"
    if key not in _ENGINE_CACHE:
        prof = get_hardware_profile(profile_name)
        configure_runtime_environment(prof)
        ckpt = Path(checkpoint_path) if checkpoint_path else None
        _ENGINE_CACHE[key] = AIRefereeEngine(profile=prof, checkpoint_path=ckpt)
    return _ENGINE_CACHE[key]


def _format_ruling_markdown(ruling_dict: Dict[str, Any]) -> str:
    cls_id = int(ruling_dict["predicted_class_id"])
    color = CLASS_HEX_COLORS.get(cls_id, "#41d250")
    ckpt_note = (
        f"Checkpoint: <b>{ruling_dict.get('checkpoint_name', 'best_ai_ref.pt')}</b> (Colab-Trained Weights Active)"
        if ruling_dict.get("checkpoint_loaded")
        else "Pretrained Kinetics-400 Baseline (drop Colab .pt into weights/ for trained foul weights)"
    )
    probs = ruling_dict.get("probabilities", {})
    p_no = float(probs.get("no_foul", 0.0)) * 100.0
    p_def = float(probs.get("defensive_foul", 0.0)) * 100.0
    p_off = float(probs.get("offensive_foul", 0.0)) * 100.0

    return (
        f"<div style='padding:16px 20px;border-radius:12px;border-left:6px solid {color};"
        f"background:#161922;color:#f2f4f8;font-family:system-ui,sans-serif;'>"
        f"<div style='font-size:12px;text-transform:uppercase;letter-spacing:0.08em;color:#9aa4b8;'>"
        f"AI Referee Official Call &bull; {ruling_dict['profile_used'].upper()} ({ruling_dict['device_used']})"
        f"</div>"
        f"<div style='font-size:22px;font-weight:700;color:{color};margin:6px 0;'>"
        f"{ruling_dict['predicted_display_call']} ({ruling_dict['confidence'] * 100:.1f}%)"
        f"</div>"
        f"<div style='font-size:13px;color:#ffd166;margin-bottom:6px;'>"
        f"Offense (Ball): <b>{ruling_dict.get('offense_team', 'Offense')}</b> &nbsp;|&nbsp; "
        f"<span style='color:#64dfdf;'>Defense (Contest): <b>{ruling_dict.get('defense_team', 'Defense')}</b></span>"
        f"</div>"
        f"<div style='font-size:13px;color:#cfd6e4;margin-bottom:8px;'>"
        f"No Foul: <b>{p_no:.1f}%</b> &bull; Defensive Foul: <b>{p_def:.1f}%</b> &bull; Offensive Foul: <b>{p_off:.1f}%</b>"
        f"</div>"
        f"<div style='font-size:12px;color:#b8c2d6;'>"
        f"Peak On-Ball Contact @ <b>{ruling_dict['whistle_timestamp_sec']:.2f}s</b> "
        f"(Frame {ruling_dict['whistle_frame_idx']}) &bull; "
        f"Contact Score: <b>{ruling_dict['peak_contact_score']:.2f}</b> &bull; "
        f"Latency: <b>{ruling_dict['latency_sec']:.2f}s</b><br/>"
        f"<span style='font-size:11px;color:#8892a6;'>{ckpt_note}</span>"
        f"</div></div>"
    )


def build_gradio_interface(default_checkpoint: Optional[str] = None) -> Any:
    """Build and return the Gradio `Blocks` application."""
    import gradio as gr

    def _run_gradio_inference(
        video_file: Any,
        profile_choice: str,
        sensitivity: float,
    ) -> Tuple[Optional[str], str, Dict[str, float], Dict[str, Any]]:
        if isinstance(video_file, dict):
            video_file = video_file.get("name") or video_file.get("video") or video_file.get("path")
        if not video_file:
            return None, "Please upload or drop a basketball video clip first.", {}, {}

        engine = _get_cached_engine(profile_choice, default_checkpoint)
        out_name = f"ui_{Path(video_file).stem}_{uuid.uuid4().hex[:6]}_ai_ref.mp4"
        out_path = ANNOTATED_DIR / out_name
        ruling = engine.evaluate_video(
            video_path=video_file,
            render_annotated=True,
            output_video_path=out_path,
            foul_sensitivity=float(sensitivity),
        )
        r_dict = ruling.to_dict()
        probs_pretty = {
            "No Foul (Legal Guarding)": r_dict["probabilities"]["no_foul"],
            "Defensive On-Ball Foul": r_dict["probabilities"]["defensive_foul"],
            "Offensive On-Ball Foul": r_dict["probabilities"]["offensive_foul"],
        }
        return r_dict["annotated_video_path"], _format_ruling_markdown(r_dict), probs_pretty, r_dict

    with gr.Blocks(title="AI Referee — Ball-Focused On-Ball Foul Detector") as demo:
        gr.Markdown(
            "# AI Referee: Ball-Focused On-Ball Foul Detection\n"
            "Continuously locks onto the **Basketball**, separates **Offense vs. Defense** teams, and classifies "
            "**on-ball fouls** with **YOLO + Pretrained `R(2+1)D-18`**."
        )
        with gr.Row():
            with gr.Column(scale=5):
                video_in = gr.Video(label="Drop Basketball Clip (On-Ball Drive / Shot / Contest)")
                with gr.Row():
                    profile_dd = gr.Dropdown(
                        choices=["auto", "local-lite", "colab-t4"],
                        value="auto",
                        label="Hardware Runtime Profile",
                    )
                    sens_slider = gr.Slider(
                        minimum=0.25,
                        maximum=0.75,
                        value=0.50,
                        step=0.05,
                        label="Whistle Sensitivity (0.50 = Calibrated Default)",
                    )
                run_btn = gr.Button("Review Play with AI Referee", variant="primary")
            with gr.Column(scale=6):
                banner_html = gr.HTML(label="Official Ruling")
                video_out = gr.Video(label="Annotated Ball-Focused Referee HUD Output")
                probs_label = gr.Label(num_top_classes=3, label="3-Class Referee Probabilities")
                telemetry_json = gr.JSON(label="Detailed Frame, Ball & Team Telemetry")

        run_btn.click(
            fn=_run_gradio_inference,
            inputs=[video_in, profile_dd, sens_slider],
            outputs=[video_out, banner_html, probs_label, telemetry_json],
        )

    return demo


_FALLBACK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AI Referee — On-Ball Foul Detector</title>
<style>
  body { background:#0d1017; color:#eef1f7; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:26px; }
  .wrap { max-width:1120px; margin:0 auto; }
  .top { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:18px; }
  h1 { margin:0; font-size:25px; }
  .pill { background:#182235; border:1px solid #2d436b; color:#8ecae6; padding:6px 12px; border-radius:999px; font-size:12px; }
  .sub { color:#9aa4b8; margin-bottom:20px; font-size:14px; line-height:1.45; }
  .grid { display:grid; grid-template-columns:1fr 1.28fr; gap:22px; }
  @media (max-width:850px) { .grid { grid-template-columns:1fr; } }
  .card { background:#161a24; border:1px solid #262e42; border-radius:12px; padding:20px; }
  label { display:block; font-size:13px; color:#c2cbe0; margin-top:14px; margin-bottom:6px; font-weight:600; }
  input[type=file], select, input[type=range] { width:100%; background:#0d1017; color:#fff; border:1px solid #35405a; border-radius:8px; padding:9px; box-sizing:border-box; }
  button { margin-top:20px; width:100%; padding:13px; background:#2563eb; color:#fff; font-weight:700; border:none; border-radius:9px; cursor:pointer; font-size:15px; transition:background 0.15s; }
  button:hover { background:#1d4ed8; }
  button:disabled { opacity:0.6; cursor:wait; }
  video { width:100%; border-radius:10px; margin-top:14px; background:#000; border:1px solid #283147; }
  pre { background:#0d1017; padding:12px; border-radius:8px; overflow:auto; font-size:12px; color:#b8c7e0; margin-top:12px; max-height:240px; }
  .status-msg { color:#a8b3c7; font-size:14px; padding:12px; border-radius:8px; background:#111520; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <h1>AI Referee: Ball-Focused On-Ball Foul Detector</h1>
    <div class="pill" id="statusPill">Checking model &amp; device...</div>
  </div>
  <div class="sub">
    Tracks the <b>basketball</b> continuously, separates <b>Offense (ball-handler)</b> from <b>Defense (primary contester)</b>,
    and classifies <b>on-ball plays</b> using <b>YOLO + Pretrained R(2+1)D-18</b>.
  </div>
  <div class="grid">
    <div class="card">
      <form id="refForm">
        <label style="margin-top:0;">Basketball Video Clip (.mp4, .mov, .webm)</label>
        <input type="file" id="videoFile" name="video" accept="video/*" required />
        <label>Hardware Runtime Profile</label>
        <select id="profile" name="profile">
          <option value="auto" selected>auto (Auto-Detect Local-Lite vs Colab-T4)</option>
          <option value="local-lite">local-lite (Fast 112x112 Laptop Mode)</option>
          <option value="colab-t4">colab-t4 (High-Res 224x224 3-Window Mode)</option>
        </select>
        <label>Whistle Sensitivity: <span id="sVal">0.50</span></label>
        <input type="range" id="sensitivity" name="sensitivity" min="0.25" max="0.75" step="0.05" value="0.50"
               oninput="document.getElementById('sVal').innerText=Number(this.value).toFixed(2)" />
        <button type="submit" id="submitBtn">Review Play with AI Referee</button>
      </form>
    </div>
    <div class="card">
      <div id="banner" class="status-msg">Drop or choose a basketball clip on the left and click <b>Review Play with AI Referee</b>.</div>
      <video id="outVideo" controls playsinline style="display:none;"></video>
      <pre id="jsonOut" style="display:none;"></pre>
    </div>
  </div>
</div>
<script>
fetch('/api/status').then(r => r.json()).then(s => {
  const pill = document.getElementById('statusPill');
  pill.innerText = (s.checkpoint_loaded ? ('Loaded: ' + s.checkpoint_name) : 'Baseline Weights') + ' • ' + s.device_label;
}).catch(() => {});

document.getElementById('refForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('submitBtn');
  const fileInput = document.getElementById('videoFile');
  const banner = document.getElementById('banner');
  if (!fileInput.files.length) return;

  btn.disabled = true;
  btn.innerText = 'Tracking Ball, Teams & Running R(2+1)D-18...';
  banner.className = 'status-msg';
  banner.innerHTML = 'Analyzing ball trajectory, Offense/Defense roles, and rendering H.264 HUD video...';

  const fd = new FormData();
  fd.append('video', fileInput.files[0]);
  fd.append('profile', document.getElementById('profile').value);
  fd.append('sensitivity', document.getElementById('sensitivity').value);

  try {
    const resp = await fetch('/api/evaluate', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      banner.innerText = 'Error: ' + (data.error || resp.statusText);
    } else {
      banner.className = '';
      banner.innerHTML = data.banner_html;
      const vid = document.getElementById('outVideo');
      vid.src = data.video_url + '?t=' + Date.now();
      vid.style.display = 'block';
      vid.load();
      const pre = document.getElementById('jsonOut');
      pre.innerText = JSON.stringify(data.ruling, null, 2);
      pre.style.display = 'block';
    }
  } catch (err) {
    banner.innerText = 'Request failed: ' + err;
  } finally {
    btn.disabled = false;
    btn.innerText = 'Review Play with AI Referee';
  }
});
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
    """Launch async Tornado HTML5 Web App (binding INSIDE the active asyncio event loop)."""
    import tornado.httpserver
    import tornado.ioloop
    import tornado.web

    ensure_data_directories()
    actual_port = _find_available_port(host, port)
    prof_preview = get_hardware_profile("auto")
    ckpt_preview = select_default_checkpoint(
        prof_preview,
        Path(default_checkpoint) if default_checkpoint else None,
    )

    class IndexHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.write(_FALLBACK_HTML)

    class StatusHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            self.write(
                json.dumps(
                    {
                        "status": "ok",
                        "profile": prof_preview.name,
                        "device_label": prof_preview.device_label,
                        "checkpoint_loaded": ckpt_preview is not None,
                        "checkpoint_name": ckpt_preview.name if ckpt_preview is not None else "none",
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
            profile_choice = self.get_body_argument("profile", "auto")
            sensitivity = float(self.get_body_argument("sensitivity", "0.50"))

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_info["body"])
                tmp_in = Path(tmp.name)

            def _run_sync() -> Dict[str, Any]:
                engine = _get_cached_engine(profile_choice, default_checkpoint)
                out_name = f"web_{uuid.uuid4().hex[:8]}_ai_ref.mp4"
                out_path = ANNOTATED_DIR / out_name
                ruling = engine.evaluate_video(
                    video_path=tmp_in,
                    render_annotated=True,
                    output_video_path=out_path,
                    foul_sensitivity=sensitivity,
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
            finally:
                tmp_in.unlink(missing_ok=True)

    app = tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/status", StatusHandler),
            (r"/api/evaluate", EvaluateHandler),
            (r"/annotated/(.*)", tornado.web.StaticFileHandler, {"path": str(ANNOTATED_DIR)}),
        ]
    )

    url_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{url_host}:{actual_port}"

    async def _serve_forever() -> None:
        # Must bind `server.listen()` INSIDE the running asyncio loop on Python 3.9+ / Tornado 6.5!
        server = tornado.httpserver.HTTPServer(app, max_buffer_size=512 * 1024 * 1024)
        server.listen(actual_port, address=host)
        ckpt_msg = ckpt_preview.name if ckpt_preview is not None else "Kinetics-400 baseline"
        logger.info("AI Referee Web UI live at %s | Model: %s | Device: %s", url, ckpt_msg, prof_preview.device_label)
        if open_browser and not is_running_in_colab():
            try:
                webbrowser.open(url)
            except Exception:
                pass
        await asyncio.Event().wait()

    try:
        asyncio.run(_serve_forever())
    except KeyboardInterrupt:
        logger.info("Shutting down AI Referee Web UI.")


def launch_web_app(
    host: str = "127.0.0.1",
    port: int = 7860,
    share: Optional[bool] = None,
    checkpoint_path: Optional[str] = None,
    open_browser: bool = True,
) -> None:
    """Launch Gradio Web UI if installed, or run the built-in async Tornado Local Web App."""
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
        logger.info("Launching built-in AI Referee Local Web App...")
        _launch_tornado_fallback_server(
            host=host,
            port=port,
            default_checkpoint=checkpoint_path,
            open_browser=open_browser,
        )
