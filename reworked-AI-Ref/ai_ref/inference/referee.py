"""End-to-End AI Referee Video Inference Engine: Single Ball-Box Lock & VARS Multi-View Foul Detection."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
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
    DEFAULT_CHECKPOINT_PATH,
    ID_TO_CLASS,
    LOCAL_LITE_CHECKPOINT_PATH,
    TEST_DIR,
    WEIGHTS_DIR,
    ensure_data_directories,
    resolve_path,
)
from ai_ref.data.dataset import normalize_rgb_tube
from ai_ref.models.r2plus1d_referee import load_referee_checkpoint
from ai_ref.profiles import HardwareProfile, get_hardware_profile
from ai_ref.tracking.ball_tracker import BallCentricTracker, VideoTrackingResult

logger = logging.getLogger("ai_ref.inference")

_BALL_BOX_BADGES: Dict[int, str] = {
    0: "BALL BOX | NO FOUL",
    1: "FOUL IN BOX: DEFENSIVE FOUL",
    2: "FOUL IN BOX: OFFENSIVE FOUL",
}
_DIM_LUT_76: np.ndarray = (np.arange(256, dtype=np.float32) * 0.76).round().astype(np.uint8)
_FFMPEG_LIBX264_CACHE: Dict[str, bool] = {}


def _ffmpeg_supports_libx264(ffmpeg_bin: str) -> bool:
    if ffmpeg_bin in _FFMPEG_LIBX264_CACHE:
        return _FFMPEG_LIBX264_CACHE[ffmpeg_bin]
    try:
        res = subprocess.run([ffmpeg_bin, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5)
        ok = res.returncode == 0 and "libx264" in (res.stdout or "")
    except Exception:
        ok = False
    _FFMPEG_LIBX264_CACHE[ffmpeg_bin] = ok
    return ok


class _FFmpegPipeWriter:
    """Single-pass raw BGR24 -> libx264 browser-compatible MP4 pipe (eliminates double video encoding)."""

    def __init__(self, ffmpeg_bin: str, dest_video: Path, fps: float, width: int, height: int) -> None:
        self._broken = False
        self._proc = subprocess.Popen(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps:.4f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest_video),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write(self, frame: np.ndarray) -> None:
        if not self._broken and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            except BrokenPipeError:
                self._broken = True

    def release(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
        try:
            self._proc.wait(timeout=90)
        except Exception:
            self._proc.kill()


@dataclass
class RefereeRuling:
    """Structured ruling returned by `AIRefereeEngine` for an on-ball basketball clip."""

    video_path: str
    annotated_video_path: Optional[str]
    profile_used: str
    device_used: str
    backbone_arch: str
    detector_used: str
    checkpoint_loaded: bool
    checkpoint_name: str
    ball_box_side: int
    bodies_in_ball_box: int
    predicted_class_id: int
    predicted_class_name: str
    predicted_display_call: str
    confidence: float
    probabilities: Dict[str, float]
    whistle_frame_idx: int
    whistle_timestamp_sec: float
    peak_contact_score: float
    ball_detection_rate: float
    inference_windows_evaluated: int
    latency_sec: float
    view_attention_weights: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_default_checkpoint(profile: HardwareProfile, custom_ckpt: Optional[Path | str] = None) -> Optional[Path]:
    """Select an explicit checkpoint or the best available `.pt` file inside `weights/`."""
    if custom_ckpt is not None and str(custom_ckpt).strip() not in ("", "auto", "default"):
        cand_arg = str(custom_ckpt).strip()
        direct = Path(cand_arg)
        if direct.exists():
            return direct.resolve()
        in_weights = WEIGHTS_DIR / Path(cand_arg).name
        if in_weights.exists():
            return in_weights.resolve()
        resolved = resolve_path(cand_arg)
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


def _open_browser_compatible_writer(
    dest_video: Path,
    fps: float,
    width: int,
    height: int,
) -> tuple[Any, bool]:
    even_w = width if width % 2 == 0 else width - 1
    even_h = height if height % 2 == 0 else height - 1

    if sys.platform == "darwin":
        avc_writer = cv2.VideoWriter(
            str(dest_video),
            cv2.VideoWriter_fourcc(*"avc1"),
            fps,
            (even_w, even_h),
        )
        if avc_writer.isOpened():
            return avc_writer, True

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and _ffmpeg_supports_libx264(ffmpeg_bin):
        try:
            return _FFmpegPipeWriter(ffmpeg_bin, dest_video, fps, even_w, even_h), True
        except Exception:
            pass

    mp4v_writer = cv2.VideoWriter(
        str(dest_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (even_w, even_h),
    )
    return mp4v_writer, False


def _remux_h264_for_browsers(mp4_path: Path) -> None:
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
        logger.debug("Optional ffmpeg H.264 remux skipped (%s).", exc)
        tmp_h264.unlink(missing_ok=True)


class AIRefereeEngine:
    """
    Pure Single Ball-Box Referee Engine (`Basketball-YOLO11s` + `Swin3D-S` + `YOLOv11-Pose` + VARS Attention):
      - Renders ONLY ONE smooth bounding box around the basketball (`ball_box`).
      - Aggregates multiple replay angles / temporal windows via VARS Gated Attention Pooling.
    """

    def __init__(
        self,
        profile: Optional[HardwareProfile] = None,
        checkpoint_path: Optional[Path | str] = None,
    ) -> None:
        self.profile = profile or get_hardware_profile("auto")
        self.tracker = BallCentricTracker(profile=self.profile)
        self.checkpoint_file = select_default_checkpoint(self.profile, checkpoint_path)
        self.model, self.model_meta = load_referee_checkpoint(
            checkpoint_path=self.checkpoint_file,
            device=self.profile.device,
            default_backbone_arch=self.profile.backbone_arch,
            pretrained_fallback=True,
            quantize_cpu=self.profile.quantize_cpu,
        )
        self.backbone_arch = str(self.model_meta.get("backbone_arch") or self.profile.backbone_arch)
        self._exec_device = "cpu" if self.model_meta.get("quantized_cpu_int8") else self.profile.device
        self._clip_cache: OrderedDict[Tuple[Any, ...], Dict[str, Any]] = OrderedDict()

    def _make_clip_cache_key(
        self,
        vpath: Path,
        start_sec: float,
        end_sec: float,
        ball_box_scale: float,
    ) -> Tuple[Any, ...]:
        st = vpath.stat()
        return (
            str(vpath),
            int(st.st_size),
            int(st.st_mtime_ns),
            round(float(start_sec), 3),
            round(float(end_sec), 3),
            round(float(ball_box_scale), 3),
            int(self.profile.inference_windows),
        )

    def get_cached_track_and_peak_tube(
        self,
        video_path: str | Path,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        ball_box_scale: float = 1.0,
    ) -> Optional[Tuple[VideoTrackingResult, torch.Tensor, torch.Tensor]]:
        """Return `(track_res, peak_rgb_tube, peak_role_kin)` if `video_path` was just evaluated."""
        vpath = resolve_path(video_path)
        if not vpath.exists():
            return None
        key = self._make_clip_cache_key(vpath, start_sec, end_sec, ball_box_scale)
        cached = self._clip_cache.get(key)
        if cached is None or not cached["extracted_windows"]:
            return None
        tr_res: VideoTrackingResult = cached["track_res"]
        centers: List[int] = cached["centers"]
        best_w = int(np.argmin([abs(int(c) - int(tr_res.peak_frame_idx)) for c in centers])) if centers else 0
        raw_tube, role_kin = cached["extracted_windows"][min(best_w, len(cached["extracted_windows"]) - 1)]
        return tr_res, raw_tube, role_kin

    def _logits_to_probs(self, raw_logits: torch.Tensor, temperature_override: Optional[float]) -> np.ndarray:
        if temperature_override is not None and temperature_override > 0.0:
            eff_temp = float(max(0.25, min(5.0, temperature_override)))
        else:
            eff_temp = float(torch.clamp(self.model.temperature.float(), min=0.25, max=5.0).item())
        return torch.softmax(raw_logits.float() / eff_temp, dim=-1).cpu().numpy()

    @torch.no_grad()
    def evaluate_video(
        self,
        video_path: str | Path,
        render_annotated: bool = True,
        output_video_path: Optional[str | Path] = None,
        foul_sensitivity: float = 0.50,
        charge_block_bias: float = 0.0,
        temperature_override: Optional[float] = None,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        ball_box_scale: float = 1.0,
        show_ball_box: bool = True,
        show_ball_spotlight: bool = True,
        show_hud: bool = True,
        playback_speed: float = 1.0,
        **_ignored_legacy: Any,
    ) -> RefereeRuling:
        ensure_data_directories()
        t0 = time.perf_counter()
        vpath = resolve_path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video clip not found: {vpath}")

        cache_key = self._make_clip_cache_key(vpath, start_sec, end_sec, ball_box_scale)
        use_tta = self.profile.name == "colab-t4"
        use_vars = bool(self.model_meta.get("use_vars_multiview", False))
        use_amp = bool(self.profile.amp_fp16 and self._exec_device.startswith("cuda"))
        amp_dtype = torch.bfloat16 if self.profile.amp_dtype_name == "bfloat16" else torch.float16

        if cache_key in self._clip_cache:
            cached = self._clip_cache[cache_key]
            self._clip_cache.move_to_end(cache_key)
            track_res = cached["track_res"]
            centers = cached["centers"]
            contact_priors = cached["contact_priors"]
            raw_logits = cached["raw_logits"]
            view_weights_arr = cached["view_weights_arr"]
            probs_batch = self._logits_to_probs(raw_logits, temperature_override)
            if cached["mode"] == "vars":
                avg_probs = (
                    (0.54 * probs_batch[0] + 0.46 * probs_batch[1])
                    if (use_tta and probs_batch.shape[0] == 2)
                    else probs_batch[0].copy()
                )
            else:
                w_arr = cached["legacy_win_weights"]
                avg_probs = (probs_batch * w_arr[:, None]).sum(axis=0)
        else:
            track_res = self.tracker.analyze_video(
                vpath,
                start_sec=start_sec,
                end_sec=end_sec,
                ball_box_scale=ball_box_scale,
            )
            centers = self.tracker.select_window_centers(track_res, num_windows=self.profile.inference_windows)

            extracted_windows = self.tracker.extract_multi_window_tubes_and_poses(
                video_path=vpath,
                track_result=track_res,
                center_frames=centers,
                tube_frames=self.profile.tube_frames,
                tube_size=self.profile.tube_size,
                run_pose=True,
            )

            norm_views: List[torch.Tensor] = []
            role_views: List[torch.Tensor] = []
            contact_priors = []

            for c_idx, (raw_tube, role_kin) in zip(centers, extracted_windows):
                norm_t = normalize_rgb_tube(
                    raw_tube,
                    target_size=self.profile.tube_size,
                    backbone_arch=self.backbone_arch,
                )
                norm_views.append(norm_t)
                role_views.append(role_kin)
                c_score = track_res.frame_tracks[min(c_idx, len(track_res.frame_tracks) - 1)].contact_score
                contact_priors.append(max(0.15, float(c_score)))

            if use_vars and len(norm_views) >= 1:
                bag_orig = torch.stack(norm_views, dim=0)
                rk_orig = torch.stack(role_views, dim=0)
                if use_tta:
                    bag_flip = torch.flip(bag_orig, dims=[-1])
                    batch_bags = torch.stack([bag_orig, bag_flip], dim=0).to(self._exec_device)
                    batch_rks = torch.stack([rk_orig, rk_orig], dim=0).to(self._exec_device)
                else:
                    batch_bags = bag_orig.unsqueeze(0).to(self._exec_device)
                    batch_rks = rk_orig.unsqueeze(0).to(self._exec_device)

                with torch.amp.autocast(
                    device_type="cuda" if use_amp else "cpu",
                    dtype=amp_dtype if use_amp else torch.float32,
                    enabled=use_amp,
                ):
                    logits_out, attn_out = self.model.forward_with_attention(
                        batch_bags,
                        role_kinematics=batch_rks,
                    )

                raw_logits = logits_out.float().cpu()
                attn_np = attn_out.float().cpu().numpy()
                probs_np = self._logits_to_probs(raw_logits, temperature_override)
                if use_tta and probs_np.shape[0] == 2:
                    avg_probs = 0.54 * probs_np[0] + 0.46 * probs_np[1]
                    view_weights_arr = 0.54 * attn_np[0] + 0.46 * attn_np[1]
                else:
                    avg_probs = probs_np[0].copy()
                    view_weights_arr = attn_np[0]
                cache_entry = {
                    "mode": "vars",
                    "track_res": track_res,
                    "centers": centers,
                    "extracted_windows": extracted_windows,
                    "contact_priors": contact_priors,
                    "raw_logits": raw_logits,
                    "view_weights_arr": view_weights_arr,
                    "legacy_win_weights": None,
                }
            else:
                tubes_flat: List[torch.Tensor] = []
                roles_flat: List[torch.Tensor] = []
                win_weights: List[float] = []
                for norm_t, role_kin, w_val in zip(norm_views, role_views, contact_priors):
                    tubes_flat.append(norm_t)
                    roles_flat.append(role_kin)
                    win_weights.append(w_val)
                    if use_tta:
                        tubes_flat.append(torch.flip(norm_t, dims=[-1]))
                        roles_flat.append(role_kin)
                        win_weights.append(w_val * 0.85)

                batch_tubes = torch.stack(tubes_flat, dim=0).to(self._exec_device)
                batch_roles = torch.stack(roles_flat, dim=0).to(self._exec_device)
                with torch.amp.autocast(
                    device_type="cuda" if use_amp else "cpu",
                    dtype=amp_dtype if use_amp else torch.float32,
                    enabled=use_amp,
                ):
                    logits_out = self.model(batch_tubes, role_kinematics=batch_roles)
                raw_logits = logits_out.float().cpu()
                probs_batch = self._logits_to_probs(raw_logits, temperature_override)
                weights_arr = np.array(win_weights, dtype=np.float64)
                weights_arr = weights_arr / weights_arr.sum()
                avg_probs = (probs_batch * weights_arr[:, None]).sum(axis=0)
                cp_arr = np.array(contact_priors, dtype=np.float64)
                view_weights_arr = cp_arr / cp_arr.sum()
                cache_entry = {
                    "mode": "legacy",
                    "track_res": track_res,
                    "centers": centers,
                    "extracted_windows": extracted_windows,
                    "contact_priors": contact_priors,
                    "raw_logits": raw_logits,
                    "view_weights_arr": view_weights_arr,
                    "legacy_win_weights": weights_arr,
                }

            self._clip_cache[cache_key] = cache_entry
            while len(self._clip_cache) > 3:
                self._clip_cache.popitem(last=False)

        # Select decisive whistle frame guided by VARS view attention * contact intensity
        decisive_view_idx = int(np.argmax(view_weights_arr * np.array(contact_priors)))
        decisive_center = int(centers[decisive_view_idx])
        win_indices = self.tracker._compute_window_indices(track_res, center_frame=decisive_center)
        win_contacts = [track_res.frame_tracks[int(fi)].contact_score for fi in win_indices]
        whistle_frame = int(win_indices[int(np.argmax(win_contacts))]) if win_contacts else int(track_res.peak_frame_idx)

        peak_ft = track_res.frame_tracks[min(whistle_frame, len(track_res.frame_tracks) - 1)]

        # Apply biomechanical heuristic prior ONLY when no trained foul checkpoint is loaded (untrained baseline)
        if not self.model_meta.get("checkpoint_loaded", False):
            peak_kin = np.array(peak_ft.role_kinematics, dtype=np.float64)
            carrier_speed, contester_speed = float(peak_kin[4]), float(peak_kin[5])
            contester_stationary, carrier_into_contester = float(peak_kin[7]), float(peak_kin[8])
            if contester_stationary >= 0.75 and carrier_into_contester >= 0.55 and carrier_speed >= 0.32:
                avg_probs[2] += 0.10
            elif contester_speed >= 0.35 and contester_stationary <= 0.45:
                avg_probs[1] += 0.08

        if abs(charge_block_bias) > 1e-4:
            shift = float(np.clip(charge_block_bias, -0.40, 0.40)) * float(avg_probs[1] + avg_probs[2]) * 0.5
            avg_probs[2] = max(1e-4, avg_probs[2] + shift)
            avg_probs[1] = max(1e-4, avg_probs[1] - shift)

        avg_probs = np.clip(avg_probs, 1e-5, None)
        avg_probs = avg_probs / float(avg_probs.sum())

        foul_prob_total = float(avg_probs[1] + avg_probs[2])
        foul_threshold = float(np.clip(1.0 - foul_sensitivity, 0.18, 0.82))
        if abs(foul_sensitivity - 0.50) < 1e-4 and self.model_meta.get("checkpoint_loaded", False):
            # Respect calibrated 3-class argmax when user leaves sensitivity at neutral 0.50
            pred_id = int(np.argmax(avg_probs))
        elif foul_prob_total >= foul_threshold and max(avg_probs[1], avg_probs[2]) >= 0.22:
            pred_id = 1 if avg_probs[1] >= avg_probs[2] else 2
        else:
            pred_id = int(np.argmax(avg_probs))
            if pred_id in (1, 2) and foul_prob_total < foul_threshold:
                pred_id = 0

        probs_dict = {CLASS_NAMES[i]: round(float(avg_probs[i]), 4) for i in range(len(CLASS_NAMES))}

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
                start_sec=start_sec,
                end_sec=end_sec,
                show_ball_box=show_ball_box,
                show_ball_spotlight=show_ball_spotlight,
                show_hud=show_hud,
                playback_speed=playback_speed,
            )
            annotated_str = str(dest_mp4)

        elapsed = round(time.perf_counter() - t0, 3)
        ckpt_name = self.checkpoint_file.name if self.checkpoint_file is not None else f"{self.backbone_arch}_baseline"

        return RefereeRuling(
            video_path=str(vpath),
            annotated_video_path=annotated_str,
            profile_used=self.profile.name,
            device_used=self.profile.device_label,
            backbone_arch=self.backbone_arch,
            detector_used=self.profile.yolo_model_name,
            checkpoint_loaded=bool(self.model_meta.get("checkpoint_loaded", False)),
            checkpoint_name=ckpt_name,
            ball_box_side=int(track_res.ball_box_side),
            bodies_in_ball_box=int(peak_ft.bodies_in_box),
            predicted_class_id=pred_id,
            predicted_class_name=ID_TO_CLASS[pred_id],
            predicted_display_call=CLASS_DISPLAY_NAMES[pred_id],
            confidence=round(float(avg_probs[pred_id]), 4),
            probabilities=probs_dict,
            whistle_frame_idx=whistle_frame,
            whistle_timestamp_sec=round(float(whistle_frame / max(1.0, track_res.fps)), 2),
            peak_contact_score=round(float(track_res.peak_contact_score), 3),
            ball_detection_rate=round(float(track_res.ball_detection_rate), 3),
            inference_windows_evaluated=len(centers),
            latency_sec=elapsed,
            view_attention_weights=[round(float(w), 4) for w in view_weights_arr.tolist()],
        )

    def render_annotated_video(
        self,
        source_video: Path,
        dest_video: Path,
        track_result: VideoTrackingResult,
        predicted_class_id: int,
        probabilities: Dict[str, float],
        whistle_frame_idx: int,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        show_ball_box: bool = True,
        show_ball_spotlight: bool = True,
        show_hud: bool = True,
        playback_speed: float = 1.0,
        **_ignored_legacy: Any,
    ) -> Path:
        """
        Render ONLY the single smooth `ball_box` around the basketball (ZERO individual player boxes)
        and highlight when a foul occurs inside that box (`whistle_frame_idx`).
        """
        dest_video.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(source_video))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source video for rendering: {source_video}")

        fps = track_result.fps
        render_stride = 2 if (fps > 45.0 and playback_speed >= 0.9) else 1
        eff_in_fps = fps / float(render_stride)
        out_fps = max(8.0, eff_in_fps * float(np.clip(playback_speed, 0.25, 2.0)))
        even_w = track_result.width if track_result.width % 2 == 0 else track_result.width - 1
        even_h = track_result.height if track_result.height % 2 == 0 else track_result.height - 1
        writer, is_native_h264 = _open_browser_compatible_writer(dest_video, out_fps, even_w, even_h)

        start_f = max(0, int(round(start_sec * fps))) if start_sec > 0.0 else 0
        end_f = int(round(end_sec * fps)) if (end_sec > start_sec and end_sec > 0.0) else track_result.total_frames

        scale = max(0.55, min(1.35, even_w / 1280.0))
        font = cv2.FONT_HERSHEY_SIMPLEX
        trail_len = 18
        tracks = track_result.frame_tracks
        n_tracked = len(tracks)

        spot_r = max(4, int(round(0.74 * track_result.ball_box_side)))
        circle_mask_u8 = np.zeros((2 * spot_r + 1, 2 * spot_r + 1), dtype=np.uint8)
        cv2.circle(circle_mask_u8, (spot_r, spot_r), spot_r, 255, -1)
        circle_mask_bool = circle_mask_u8 > 0

        hud_x, hud_y = int(16 * scale), int(16 * scale)
        hud_w = min(even_w - hud_x, int(470 * scale))
        hud_h = min(even_h - hud_y, int(225 * scale))
        hud_bg = np.full((max(1, hud_h), max(1, hud_w), 3), (16, 18, 24), dtype=np.uint8)

        f_idx = 0
        while True:
            if f_idx >= end_f:
                break
            if not cap.grab():
                break
            if f_idx < start_f or (render_stride > 1 and (f_idx - start_f) % render_stride != 0):
                f_idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                f_idx += 1
                continue
            if frame.shape[1] != even_w or frame.shape[0] != even_h:
                frame = frame[:even_h, :even_w].copy()

            ft = tracks[min(f_idx, n_tracked - 1)]
            is_foul_active = (predicted_class_id != 0) and (f_idx >= max(0, whistle_frame_idx - 2))
            active_cls = predicted_class_id if is_foul_active else 0
            box_color = CLASS_BGR_COLORS[active_cls]
            bx_i, by_i = int(round(ft.ball_xy[0])), int(round(ft.ball_xy[1]))
            ix1, iy1, ix2, iy2 = ft.ball_box
            ix1 = int(np.clip(ix1, 0, even_w - 2))
            iy1 = int(np.clip(iy1, 0, even_h - 2))
            ix2 = int(np.clip(ix2, ix1 + 2, even_w))
            iy2 = int(np.clip(iy2, iy1 + 2, even_h))

            # 1. Ball-Zone Spotlight (in-place SIMD LUT + small ROI restore) & Smooth Trajectory Trail
            if show_ball_spotlight:
                cx1 = max(0, bx_i - spot_r)
                cy1 = max(0, by_i - spot_r)
                cx2 = min(even_w, bx_i + spot_r + 1)
                cy2 = min(even_h, by_i + spot_r + 1)
                sx1, sy1 = min(ix1, cx1), min(iy1, cy1)
                sx2, sy2 = max(ix2, cx2), max(iy2, cy2)
                bright_roi = frame[sy1:sy2, sx1:sx2].copy()

                cv2.LUT(frame, _DIM_LUT_76, dst=frame)

                if cx2 > cx1 and cy2 > cy1:
                    mx1 = cx1 - (bx_i - spot_r)
                    my1 = cy1 - (by_i - spot_r)
                    sub_m = circle_mask_bool[my1 : my1 + (cy2 - cy1), mx1 : mx1 + (cx2 - cx1)]
                    dst_c = frame[cy1:cy2, cx1:cx2]
                    src_c = bright_roi[cy1 - sy1 : cy2 - sy1, cx1 - sx1 : cx2 - sx1]
                    dst_c[sub_m] = src_c[sub_m]

                frame[iy1:iy2, ix1:ix2] = bright_roi[iy1 - sy1 : iy2 - sy1, ix1 - sx1 : ix2 - sx1]

                t_start = max(start_f, f_idx - trail_len)
                for k in range(t_start + 1, min(f_idx + 1, n_tracked)):
                    p_prev = tracks[k - 1].ball_xy
                    p_curr = tracks[k].ball_xy
                    if np.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]) < 0.14 * even_w:
                        alpha_k = (k - t_start) / float(max(1, trail_len))
                        thickness = max(1, int(round(4 * alpha_k * scale)))
                        cv2.line(
                            frame,
                            (int(round(p_prev[0])), int(round(p_prev[1]))),
                            (int(round(p_curr[0])), int(round(p_curr[1]))),
                            (25, 175, 255),
                            thickness,
                            cv2.LINE_AA,
                        )

                b_rad = max(9, int(round(ft.ball_radius * 1.25)))
                cv2.circle(frame, (bx_i, by_i), b_rad, (0, 225, 255), max(2, int(round(2.2 * scale))), cv2.LINE_AA)
                cv2.circle(frame, (bx_i, by_i), 3, (255, 255, 255), -1, cv2.LINE_AA)

            # 2. Single Smooth Bounding Box Around the Ball (`ft.ball_box`) — NO Player Boxes!
            if show_ball_box:
                box_thick = max(2, int(round((4 if is_foul_active else 2) * scale)))
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), box_color, box_thick)

                corner_len = max(12, int(round(0.14 * (ix2 - ix1))))
                c_thick = max(3, int(round((5 if is_foul_active else 3) * scale)))
                for (cx, cy), (dx, dy) in (
                    ((ix1, iy1), (1, 1)),
                    ((ix2, iy1), (-1, 1)),
                    ((ix1, iy2), (1, -1)),
                    ((ix2, iy2), (-1, -1)),
                ):
                    cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), box_color, c_thick, cv2.LINE_AA)
                    cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), box_color, c_thick, cv2.LINE_AA)

                if predicted_class_id != 0 and not is_foul_active:
                    badge_txt = "BALL BOX | WATCHING CONTACT"
                else:
                    badge_txt = _BALL_BOX_BADGES[active_cls]

                (tw, th), _ = cv2.getTextSize(badge_txt, font, 0.50 * scale, max(1, int(round(2 * scale))))
                by_top = max(th + 10, iy1)
                bx_right = min(even_w - 2, ix1 + tw + 14)
                cv2.rectangle(frame, (ix1, by_top - th - 10), (bx_right, by_top), box_color, -1)
                cv2.putText(
                    frame,
                    badge_txt,
                    (ix1 + 7, by_top - 6),
                    font,
                    0.50 * scale,
                    (255, 255, 255),
                    max(1, int(round(2 * scale))),
                    cv2.LINE_AA,
                )

            # 3. Broadcast AI Referee HUD (sub-ROI alpha blend instead of full-frame copy)
            if show_hud and hud_w > 10 and hud_h > 10:
                hud_roi = frame[hud_y : hud_y + hud_h, hud_x : hud_x + hud_w]
                cv2.addWeighted(hud_bg, 0.82, hud_roi, 0.18, 0, dst=hud_roi)
                cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), box_color, 2)

                prof_tag = f"AI REFEREE [{self.backbone_arch.upper()} | {self.profile.name.upper()}]"
                cv2.putText(
                    frame,
                    prof_tag,
                    (hud_x + int(12 * scale), hud_y + int(22 * scale)),
                    font,
                    0.45 * scale,
                    (190, 205, 225),
                    1,
                    cv2.LINE_AA,
                )

                zone_line = (
                    f"BALL BOX: {track_result.ball_box_side}px  |  "
                    f"BODIES IN BOX: {ft.bodies_in_box}  |  CONTACT: {ft.contact_score:.2f}"
                )
                cv2.putText(
                    frame,
                    zone_line[:56],
                    (hud_x + int(12 * scale), hud_y + int(43 * scale)),
                    font,
                    0.44 * scale,
                    (130, 220, 255),
                    1,
                    cv2.LINE_AA,
                )

                if predicted_class_id == 0:
                    ruling_headline = "NO FOUL IN BALL BOX (Legal Play)"
                elif is_foul_active:
                    ruling_headline = f"FOUL IN BOX @ {whistle_frame_idx / fps:.2f}s: {CLASS_DISPLAY_NAMES[predicted_class_id]}"
                else:
                    ruling_headline = f"WATCHING BALL BOX (Whistle @ {whistle_frame_idx / fps:.2f}s)"

                cv2.putText(
                    frame,
                    ruling_headline[:48],
                    (hud_x + int(12 * scale), hud_y + int(68 * scale)),
                    font,
                    0.49 * scale,
                    CLASS_BGR_COLORS[predicted_class_id if is_foul_active else 0],
                    max(1, int(round(2 * scale))),
                    cv2.LINE_AA,
                )

                bar_labels = [
                    ("No Foul", probabilities.get("no_foul", 0.0), CLASS_BGR_COLORS[0]),
                    ("Def Foul", probabilities.get("defensive_foul", 0.0), CLASS_BGR_COLORS[1]),
                    ("Off Foul", probabilities.get("offensive_foul", 0.0), CLASS_BGR_COLORS[2]),
                ]
                for row_i, (lbl, p_val, b_col) in enumerate(bar_labels):
                    ry = hud_y + int((96 + row_i * 28) * scale)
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
                    bx_start = hud_x + int(162 * scale)
                    bx_max_w = int(275 * scale)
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

                telem_txt = (
                    f"Ball Lock: {ft.ball_source.upper()} | Whistle Frame: {whistle_frame_idx} | "
                    f"t={ft.timestamp_sec:.2f}s"
                )
                cv2.putText(
                    frame,
                    telem_txt,
                    (hud_x + int(12 * scale), hud_y + int(206 * scale)),
                    font,
                    0.43 * scale,
                    (175, 190, 205),
                    1,
                    cv2.LINE_AA,
                )

            writer.write(frame)
            f_idx += 1

        cap.release()
        writer.release()
        if not is_native_h264:
            _remux_h264_for_browsers(dest_video)
        logger.info("Rendered annotated Ball-Box AI Referee video -> %s", dest_video)
        return dest_video


def evaluate_test_directory(
    profile: HardwareProfile,
    test_dir: Path = TEST_DIR,
    checkpoint_path: Optional[Path] = None,
    foul_sensitivity: float = 0.50,
    ball_box_scale: float = 1.0,
) -> List[Dict[str, Any]]:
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
        ruling = engine.evaluate_video(
            clip,
            render_annotated=True,
            foul_sensitivity=foul_sensitivity,
            ball_box_scale=ball_box_scale,
        )
        results.append(ruling.to_dict())

    summary_json = ANNOTATED_DIR / "test_rulings.json"
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved %d test rulings -> %s", len(results), summary_json)
    return results
