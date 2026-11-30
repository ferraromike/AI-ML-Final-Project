"""Lightweight Local & Colab Web App (Gradio Blocks with Zero-Dependency Tornado Fallback)."""

from __future__ import annotations

import json
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ai_ref.constants import ANNOTATED_DIR, CLASS_HEX_COLORS, ensure_data_directories
from ai_ref.inference.referee import AIRefereeEngine
from ai_ref.profiles import configure_runtime_environment, get_hardware_profile, is_running_in_colab

logger = logging.getLogger("ai_ref.ui")

_ENGINE_CACHE: Dict[str, AIRefereeEngine] = {}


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
        "Trained Checkpoint Loaded"
        if ruling_dict.get("checkpoint_loaded")
        else "Pretrained Kinetics-400 Baseline (train Stage 3 for calibrated foul weights)"
    )
    return (
        f"<div style='padding:14px 18px;border-radius:10px;border-left:6px solid {color};"
        f"background:#161922;color:#f2f4f8;font-family:system-ui,sans-serif;'>"
        f"<div style='font-size:12px;text-transform:uppercase;letter-spacing:0.08em;color:#9aa4b8;'>"
        f"AI Referee Official Call &bull; Profile: {ruling_dict['profile_used'].upper()} ({ruling_dict['device_used']})"
        f"</div>"
        f"<div style='font-size:22px;font-weight:700;color:{color};margin:6px 0;'>"
        f"{ruling_dict['predicted_display_call']} ({ruling_dict['confidence'] * 100:.1f}%)"
        f"</div>"
        f"<div style='font-size:13px;color:#cfd6e4;'>"
        f"Peak On-Ball Contact @ <b>{ruling_dict['whistle_timestamp_sec']:.2f}s</b> "
        f"(Frame {ruling_dict['whistle_frame_idx']}) &bull; "
        f"Contact Score: <b>{ruling_dict['peak_contact_score']:.2f}</b> &bull; "
        f"Ball Lock: <b>{ruling_dict['ball_detection_rate'] * 100:.0f}%</b> &bull; "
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

    with gr.Blocks(title="AI Referee — On-Ball Foul Detector") as demo:
        gr.Markdown(
            "# AI Referee: Ball-Centric On-Ball Foul Detection\n"
            "Powered by **YOLO Ball-Following** + **Pretrained Kinetics-400 `R(2+1)D-18`**. "
            "Automatically scales between **Google Colab T4 GPU (`colab-t4`)** and **Any Local Device (`local-lite`)**."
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
                video_out = gr.Video(label="Annotated Ball-Tracking Referee HUD Output")
                probs_label = gr.Label(num_top_classes=3, label="3-Class Referee Probabilities")
                telemetry_json = gr.JSON(label="Detailed Frame & Ball-Tracking Telemetry")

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
<title>AI Referee — Local-Lite Web App</title>
<style>
  body { background:#0f1117; color:#eef1f7; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:28px; }
  .wrap { max-width:1080px; margin:0 auto; }
  h1 { margin:0 0 6px 0; font-size:26px; }
  .sub { color:#9aa4b8; margin-bottom:22px; font-size:14px; }
  .grid { display:grid; grid-template-columns:1fr 1.2fr; gap:22px; }
  .card { background:#171b26; border:1px solid #283044; border-radius:12px; padding:20px; }
  label { display:block; font-size:13px; color:#b8c1d4; margin-top:12px; margin-bottom:6px; }
  input[type=file], select, input[type=range] { width:100%; background:#0f1117; color:#fff; border:1px solid #343e56; border-radius:8px; padding:8px; box-sizing:border-box; }
  button { margin-top:18px; width:100%; padding:12px; background:#2b6ef2; color:#fff; font-weight:700; border:none; border-radius:8px; cursor:pointer; font-size:15px; }
  button:disabled { opacity:0.55; cursor:wait; }
  video { width:100%; border-radius:8px; margin-top:12px; background:#000; }
  pre { background:#0f1117; padding:12px; border-radius:8px; overflow:auto; font-size:12px; color:#b8c7e0; }
</style>
</head>
<body>
<div class="wrap">
  <h1>AI Referee: Ball-Centric On-Ball Foul Detector</h1>
  <div class="sub">Zero-dependency Local Web UI (install <code>gradio</code> for full Colab shareable UI). Follows the basketball with YOLO + Pretrained R(2+1)D-18.</div>
  <div class="grid">
    <div class="card">
      <form id="refForm">
        <label>Basketball Video Clip (.mp4, .mov)</label>
        <input type="file" id="videoFile" name="video" accept="video/*" required />
        <label>Hardware Profile</label>
        <select id="profile" name="profile">
          <option value="auto" selected>auto (Detect T4 vs Local-Lite)</option>
          <option value="local-lite">local-lite (Fast Universal Laptop Mode)</option>
          <option value="colab-t4">colab-t4 (High-Res Multi-Window Mode)</option>
        </select>
        <label>Whistle Sensitivity: <span id="sVal">0.50</span></label>
        <input type="range" id="sensitivity" name="sensitivity" min="0.25" max="0.75" step="0.05" value="0.50" oninput="document.getElementById('sVal').innerText=Number(this.value).toFixed(2)" />
        <button type="submit" id="submitBtn">Review Play with AI Referee</button>
      </form>
    </div>
    <div class="card">
      <div id="banner">Upload an on-ball basketball clip and click <b>Review Play</b>.</div>
      <video id="outVideo" controls style="display:none;"></video>
      <pre id="jsonOut" style="display:none;"></pre>
    </div>
  </div>
</div>
<script>
document.getElementById('refForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('submitBtn');
  const fileInput = document.getElementById('videoFile');
  if (!fileInput.files.length) return;
  btn.disabled = true;
  btn.innerText = 'Analyzing Ball Trajectory & R(2+1)D-18...';
  const fd = new FormData();
  fd.append('video', fileInput.files[0]);
  fd.append('profile', document.getElementById('profile').value);
  fd.append('sensitivity', document.getElementById('sensitivity').value);
  try {
    const resp = await fetch('/api/evaluate', { method:'POST', body: fd });
    const data = await resp.json();
    if (data.error) {
      document.getElementById('banner').innerText = 'Error: ' + data.error;
    } else {
      document.getElementById('banner').innerHTML = data.banner_html;
      const vid = document.getElementById('outVideo');
      vid.src = data.video_url + '?t=' + Date.now();
      vid.style.display = 'block';
      const pre = document.getElementById('jsonOut');
      pre.innerText = JSON.stringify(data.ruling, null, 2);
      pre.style.display = 'block';
    }
  } catch (err) {
    document.getElementById('banner').innerText = 'Request failed: ' + err;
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
) -> None:
    """Launch built-in Tornado HTML5 drag-and-drop server when `gradio` is not installed."""
    import asyncio
    import tornado.httpserver
    import tornado.web

    ensure_data_directories()

    class IndexHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.write(_FALLBACK_HTML)

    class EvaluateHandler(tornado.web.RequestHandler):
        def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            files = self.request.files.get("video")
            if not files:
                self.set_status(400)
                self.write(json.dumps({"error": "No video uploaded."}))
                return

            file_info = files[0]
            suffix = Path(file_info["filename"]).suffix or ".mp4"
            profile_choice = self.get_body_argument("profile", "auto")
            sensitivity = float(self.get_body_argument("sensitivity", "0.50"))

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_info["body"])
                tmp_in = Path(tmp.name)

            try:
                engine = _get_cached_engine(profile_choice, default_checkpoint)
                out_name = f"web_{uuid.uuid4().hex[:8]}_ai_ref.mp4"
                out_path = ANNOTATED_DIR / out_name
                ruling = engine.evaluate_video(
                    video_path=tmp_in,
                    render_annotated=True,
                    output_video_path=out_path,
                    foul_sensitivity=sensitivity,
                )
                r_dict = ruling.to_dict()
                self.write(
                    json.dumps(
                        {
                            "banner_html": _format_ruling_markdown(r_dict),
                            "video_url": f"/annotated/{out_name}",
                            "ruling": r_dict,
                        }
                    )
                )
            except Exception as exc:
                self.set_status(500)
                self.write(json.dumps({"error": str(exc)}))
            finally:
                tmp_in.unlink(missing_ok=True)

    app = tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/evaluate", EvaluateHandler),
            (r"/annotated/(.*)", tornado.web.StaticFileHandler, {"path": str(ANNOTATED_DIR)}),
        ]
    )
    server = tornado.httpserver.HTTPServer(app, max_buffer_size=512 * 1024 * 1024)
    server.listen(port, address=host)
    logger.info("AI Referee Local Web UI running at http://%s:%d (Ctrl+C to stop)", host, port)

    async def _serve_forever() -> None:
        await asyncio.Event().wait()

    asyncio.run(_serve_forever())


def launch_web_app(
    host: str = "127.0.0.1",
    port: int = 7860,
    share: Optional[bool] = None,
    checkpoint_path: Optional[str] = None,
) -> None:
    """Launch Gradio Web UI if installed, or seamlessly fall back to built-in Tornado UI."""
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
        effective_port = None if in_colab else port
        demo.launch(server_name=host, server_port=effective_port, share=use_share)
    except ImportError:
        logger.info("`gradio` package not detected; launching built-in Tornado Local Web UI instead.")
        _launch_tornado_fallback_server(host=host, port=port, default_checkpoint=checkpoint_path)
