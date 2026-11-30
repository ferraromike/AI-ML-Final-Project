"""End-to-End AI Referee Video Inference Engine & Ball-Following HUD Renderer."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from ai_ref.constants import (
    ANNOTATED_DIR,
    CLASS_BGR_COLORS,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    CLASS_SHORT_BADGES,
    DEFAULT_CHECKPOINT_PATH,
    ID_TO_CLASS,
    LOCAL_LITE_CHECKPOINT_PATH,
    TEST_DIR,
    ensure_data_directories,
    resolve_path,
)
from ai_ref.data.dataset import normalize_rgb_tube
from ai_ref.models.r2plus1d_referee import load_referee_checkpoint
from ai_ref.profiles import HardwareProfile, get_hardware_profile
from ai_ref.tracking.ball_tracker import BallCentricTracker, VideoTrackingResult

logger = logging.getLogger("ai_ref.inference")


@dataclass
class RefereeRuling:
    """Structured ruling returned by `AIRefereeEngine` for a single basketball video clip."""

    video_path: str
    annotated_video_path: Optional[str]
    profile_used: str
    device_used: str
    checkpoint_loaded: bool
    predicted_class_id: int
    predicted_class_name: str
    predicted_display_call: str
    confidence: float
    probabilities: Dict[str, float]
    whistle_frame_idx: int
    whistle_timestamp_sec: float
    peak_contact_score: float
    ball_detection_rate: float
    inference_Windows_evaluated: int
    latency_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _select_default_checkpoint(profile: HardwareProfile, custom_ckpt: Optional[Path] = None) -> Optional[Path]:
    if custom_ckpt is not None:
        resolved = resolve_path(custom_ckpt)
        if resolved.exists():
            return resolved
    candidates = (
        [LOCAL_LITE_CHECKPOINT_PATH, DEFAULT_CHECKPOINT_PATH]
        if profile.name == "local-lite"
        else [DEFAULT_CHECKPOINT_PATH, LOCAL_LITE_CHECKPOINT_PATH]
    )
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _remux_h264_for_browsers(mp4_path: Path) -> None:
    """
    If `ffmpeg` is installed on the host/Colab, transcode OpenCV's `mp4v` output into H.264
    (`yuv420p`, `+faststart`) so Chrome, Safari, Gradio, and Colab `<video>` play natively.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not mp4_path.exists():
        return
    tmp_h264 = mp4_path.with_suffix(".h264.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(mp4_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_h264),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=90)
        if tmp_h264.exists() and tmp_h264.stat().st_size > 1024:
            tmp_h264.replace(mp4_path)
    except Exception as exc:
        logger.debug("Optional ffmpeg H.264 remux skipped (%s); keeping mp4v output.", exc)
        tmp_h264.unlink(missing_ok=True)


class AIRefereeEngine:
    """
    Unified on-ball foul refereeing engine combining YOLO ball-following with pretrained
    `R(2+1)D-18` spatiotemporal action classification across `colab-t4` and `local-lite`.
    """

    def __init__(
        self,
        profile: Optional[HardwareProfile] = None,
        checkpoint_path: Optional[Path] = None,
    ) -> None:
        self.profile = profile or get_hardware_profile("auto")
        self.tracker = BallCentricTracker(profile=self.profile)
        ckpt = _select_default_checkpoint(self.profile, checkpoint_path)
        self.model, self.model_meta = load_referee_checkpoint(
            checkpoint_path=ckpt,
            device=self.profile.device,
            pretrained_fallback=True,
            quantize_cpu=self.profile.quantize_cpu,
        )
        self._exec_device = "cpu" if self.model_meta.get("quantized_cpu_int8") else self.profile.device

    @torch.no_grad()
    def evaluate_video(
        self,
        video_path: str | Path,
        render_annotated: bool = True,
        output_video_path: Optional[str | Path] = None,
        foul_sensitivity: float = 0.50,
    ) -> RefereeRuling:
        """
        Follow the ball across `video_path`, classify the peak on-ball interaction into
        `no_foul`, `defensive_foul`, or `offensive_foul`, and optionally render an annotated MP4.
        """
        ensure_data_directories()
        t0 = time.perf_counter()
        vpath = resolve_path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video clip not found: {vpath}")

        track_res = self.tracker.analyze_video(vpath)
        centers = self.tracker.select_window_centers(track_res, num_windows=self.profile.inference_windows)

        tubes_norm: List[torch.Tensor] = []
        win_weights: List[float] = []
        for c_idx in centers:
            raw_tube = self.tracker.extract_ball_centered_tube(
                vpath,
                track_res,
                center_frame=c_idx,
                tube_frames=self.profile.tube_frames,
                tube_size=self.profile.tube_size,
            )
            tubes_norm.append(normalize_rgb_tube(raw_tube, target_size=self.profile.tube_size))
            c_score = track_res.frame_tracks[min(c_idx, len(track_res.frame_tracks) - 1)].contact_score
            win_weights.append(max(0.15, float(c_score)))

        batch = torch.stack(tubes_norm, dim=0).to(self._exec_device)
        use_amp = bool(self.profile.amp_fp16 and self._exec_device.startswith("cuda"))
        with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
            probs_batch = self.model.predict_proba(batch).float().cpu().numpy()

        weights_arr = np.array(win_weights, dtype=np.float64)
        weights_arr = weights_arr / weights_arr.sum()
        avg_probs = (probs_batch * weights_arr[:, None]).sum(axis=0)
        avg_probs = avg_probs / max(1e-8, float(avg_probs.sum()))

        # Sensitivity slider (0.50 = neutral standard argmax; higher nudges borderline whistles)
        foul_prob_total = float(avg_probs[1] + avg_probs[2])
        foul_threshold = float(np.clip(1.0 - foul_sensitivity, 0.20, 0.80))
        if foul_prob_total >= foul_threshold and max(avg_probs[1], avg_probs[2]) >= 0.25:
            pred_id = 1 if avg_probs[1] >= avg_probs[2] else 2
        else:
            pred_id = int(np.argmax(avg_probs))
            if pred_id in (1, 2) and foul_prob_total < foul_threshold:
                pred_id = 0

        probs_dict = {CLASS_NAMES[i]: round(float(avg_probs[i]), 4) for i in range(len(CLASS_NAMES))}
        whistle_frame = int(track_res.peak_frame_idx)

        annotated_str: Optional[str] = None
        if render_annotated:
            dest_mp4 = (
                resolve_path(output_video_path)
                if output_video_path is not None
                else (ANNOTATED_DIR / f"{vpath.stem}_ai_ref.mp4")
            )
            self.render_annotated_video(
                source_video=vpath,
                dest_video=dest_mp4,
                track_result=track_res,
                predicted_class_id=pred_id,
                probabilities=probs_dict,
                whistle_frame_idx=whistle_frame,
            )
            annotated_str = str(dest_mp4)

        elapsed = round(time.perf_counter() - t0, 3)
        return RefereeRuling(
            video_path=str(vpath),
            annotated_video_path=annotated_str,
            profile_used=self.profile.name,
            device_used=self.profile.device_label,
            checkpoint_loaded=bool(self.model_meta.get("checkpoint_loaded", False)),
            predicted_class_id=pred_id,
            predicted_class_name=ID_TO_CLASS[pred_id],
            predicted_display_call=CLASS_DISPLAY_NAMES[pred_id],
            confidence=round(float(avg_probs[pred_id]), 4),
            probabilities=probs_dict,
            whistle_frame_idx=whistle_frame,
            whistle_timestamp_sec=round(float(track_res.peak_timestamp_sec), 2),
            peak_contact_score=round(float(track_res.peak_contact_score), 3),
            ball_detection_rate=round(float(track_res.ball_detection_rate), 3),
            inference_Windows_evaluated=len(centers),
            latency_sec=elapsed,
        )

    def render_annotated_video(
        self,
        source_video: Path,
        dest_video: Path,
        track_result: VideoTrackingResult,
        predicted_class_id: int,
        probabilities: Dict[str, float],
        whistle_frame_idx: int,
    ) -> Path:
        """
        Render broadcast-grade annotated MP4 featuring:
          1. Continuous basketball tracking reticle + 18-frame comet trajectory tail
          2. Dynamic on-ball interaction bounding box (Green before whistle -> Red/Orange on foul)
          3. Top-left translucent AI Referee HUD with 3-class probabilities & contact meter
        """
        dest_video.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(source_video))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source video for rendering: {source_video}")

        fps = track_result.fps
        w = track_result.width
        h = track_result.height
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dest_video), fourcc, fps, (w, h))

        scale = max(0.55, min(1.35, w / 1280.0))
        font = cv2.FONT_HERSHEY_SIMPLEX
        trail_len = 18
        tracks = track_result.frame_tracks
        n_tracked = len(tracks)

        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            ft = tracks[min(f_idx, n_tracked - 1)]
            is_foul_active = (predicted_class_id != 0) and (f_idx >= max(0, whistle_frame_idx - 2))
            active_cls = predicted_class_id if is_foul_active else 0
            box_color = CLASS_BGR_COLORS[active_cls]

            # 1. Draw smooth basketball comet trajectory tail (staying within current camera shot)
            t_start = max(0, f_idx - trail_len)
            for k in range(t_start + 1, min(f_idx + 1, n_tracked)):
                p_prev = tracks[k - 1].ball_xy
                p_curr = tracks[k].ball_xy
                if np.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]) < 0.18 * w:
                    alpha_k = (k - t_start) / float(max(1, trail_len))
                    thickness = max(1, int(round(4 * alpha_k * scale)))
                    cv2.line(
                        frame,
                        (int(round(p_prev[0])), int(round(p_prev[1]))),
                        (int(round(p_curr[0])), int(round(p_curr[1]))),
                        (30, 175, 255),
                        thickness,
                        cv2.LINE_AA,
                    )

            # 2. Draw basketball tracking reticle
            bx_i, by_i = int(round(ft.ball_xy[0])), int(round(ft.ball_xy[1]))
            b_rad = max(8, int(round(ft.ball_radius * 1.25)))
            ball_ring_color = (0, 215, 255) if ft.ball_source == "yolo" else (180, 200, 255)
            cv2.circle(frame, (bx_i, by_i), b_rad, ball_ring_color, max(2, int(round(2 * scale))), cv2.LINE_AA)
            cv2.circle(frame, (bx_i, by_i), 3, (255, 255, 255), -1, cv2.LINE_AA)

            # 3. Draw on-ball interaction bounding box enclosing ball + handler + defender
            ix1, iy1, ix2, iy2 = ft.interaction_box
            box_thick = max(2, int(round((4 if is_foul_active else 2) * scale)))
            cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), box_color, box_thick)

            badge_txt = CLASS_SHORT_BADGES[active_cls]
            (tw, th), _ = cv2.getTextSize(badge_txt, font, 0.54 * scale, max(1, int(round(2 * scale))))
            by_top = max(th + 10, iy1)
            cv2.rectangle(frame, (ix1, by_top - th - 10), (ix1 + tw + 14, by_top), box_color, -1)
            cv2.putText(
                frame,
                badge_txt,
                (ix1 + 7, by_top - 6),
                font,
                0.54 * scale,
                (255, 255, 255),
                max(1, int(round(2 * scale))),
                cv2.LINE_AA,
            )

            # 4. Draw Top-Left Broadcast AI Referee HUD Panel
            hud_x, hud_y = int(16 * scale), int(16 * scale)
            hud_w = int(430 * scale)
            hud_h = int(205 * scale)
            overlay = frame.copy()
            cv2.rectangle(overlay, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (18, 20, 26), -1)
            cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
            cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), box_color, 2)

            prof_tag = f"AI REFEREE [{self.profile.name.upper()}] | ON-BALL ONLY"
            cv2.putText(
                frame,
                prof_tag,
                (hud_x + int(12 * scale), hud_y + int(24 * scale)),
                font,
                0.48 * scale,
                (190, 205, 225),
                1,
                cv2.LINE_AA,
            )

            ruling_headline = (
                CLASS_DISPLAY_NAMES[predicted_class_id]
                if (predicted_class_id == 0 or is_foul_active)
                else f"MONITORING ON-BALL PLAY (Whistle @ {whistle_frame_idx / fps:.2f}s)"
            )
            cv2.putText(
                frame,
                ruling_headline[:46],
                (hud_x + int(12 * scale), hud_y + int(50 * scale)),
                font,
                0.52 * scale,
                CLASS_BGR_COLORS[predicted_class_id if is_foul_active else 0],
                max(1, int(round(2 * scale))),
                cv2.LINE_AA,
            )

            # 3-Class probability bars
            bar_labels = [
                ("No Foul", probabilities.get("no_foul", 0.0), CLASS_BGR_COLORS[0]),
                ("Def Foul", probabilities.get("defensive_foul", 0.0), CLASS_BGR_COLORS[1]),
                ("Off Foul", probabilities.get("offensive_foul", 0.0), CLASS_BGR_COLORS[2]),
            ]
            for row_i, (lbl, p_val, b_col) in enumerate(bar_labels):
                ry = hud_y + int((78 + row_i * 28) * scale)
                cv2.putText(
                    frame,
                    f"{lbl:<8} {p_val * 100:5.1f}%",
                    (hud_x + int(12 * scale), ry),
                    font,
                    0.46 * scale,
                    (235, 235, 240),
                    1,
                    cv2.LINE_AA,
                )
                bx_start = hud_x + int(158 * scale)
                bx_max_w = int(245 * scale)
                cv2.rectangle(
                    frame,
                    (bx_start, ry - int(11 * scale)),
                    (bx_start + bx_max_w, ry + int(3 * scale)),
                    (55, 60, 72),
                    -1,
                )
                fill_w = int(round(bx_max_w * float(np.clip(p_val, 0.0, 1.0))))
                if fill_w > 0:
                    cv2.rectangle(
                        frame,
                        (bx_start, ry - int(11 * scale)),
                        (bx_start + fill_w, ry + int(3 * scale)),
                        b_col,
                        -1,
                    )

            # Bottom telemetry line: Ball Lock + Contact Score
            telem_txt = (
                f"Ball: {ft.ball_source.upper()} | Contact: {ft.contact_score:.2f} | "
                f"t={ft.timestamp_sec:.2f}s"
            )
            cv2.putText(
                frame,
                telem_txt,
                (hud_x + int(12 * scale), hud_y + int(186 * scale)),
                font,
                0.44 * scale,
                (175, 190, 205),
                1,
                cv2.LINE_AA,
            )

            writer.write(frame)
            f_idx += 1

        cap.release()
        writer.release()
        _remux_h264_for_browsers(dest_video)
        logger.info("Rendered annotated AI Referee video -> %s", dest_video)
        return dest_video


def evaluate_test_directory(
    profile: HardwareProfile,
    test_dir: Path = TEST_DIR,
    checkpoint_path: Optional[Path] = None,
    foul_sensitivity: float = 0.50,
) -> List[Dict[str, Any]]:
    """Run batch AI Referee inference + video annotation across all clips in `data/test/`."""
    resolved_dir = resolve_path(test_dir)
    if not resolved_dir.exists():
        return []

    clips: List[Path] = []
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm"):
        clips.extend(sorted(resolved_dir.glob(ext)))

    if not clips:
        logger.warning("No video clips found in %s", resolved_dir)
        return []

    engine = AIRefereeEngine(profile=profile, checkpoint_path=checkpoint_path)
    results: List[Dict[str, Any]] = []
    for clip in clips:
        ruling = engine.evaluate_video(clip, render_annotated=True, foul_sensitivity=foul_sensitivity)
        results.append(ruling.to_dict())

    summary_json = ANNOTATED_DIR / "test_rulings.json"
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved %d test rulings -> %s", len(results), summary_json)
    return results
