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
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from ai_ref.constants import (
    ANNOTATED_DIR,
    CLASS_BGR_COLORS,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_WHISTLE_SENSITIVITY,
    ID_TO_CLASS,
    LOCAL_LITE_CHECKPOINT_PATH,
    MAX_WHISTLE_SENSITIVITY,
    MIN_WHISTLE_SENSITIVITY,
    TEST_DIR,
    TEST_METADATA_CSV,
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
            except (BrokenPipeError, OSError):
                self._broken = True

    def release(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
        try:
            self._proc.wait(timeout=60)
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
    fps: float = 30.0
    total_frames: int = 0
    duration_sec: float = 0.0
    calibrated_temperature: float = 1.0
    base_probabilities: Dict[str, float] = field(default_factory=dict)
    raw_view_logits: List[List[float]] = field(default_factory=list)
    shot_cut_timestamps: List[float] = field(default_factory=list)
    timeline: Dict[str, List[float]] = field(default_factory=dict)
    decision_latency_sec: float = 0.0
    stage_timings_sec: Dict[str, float] = field(default_factory=dict)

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

    if DEFAULT_CHECKPOINT_PATH.exists() and LOCAL_LITE_CHECKPOINT_PATH.exists():
        # Prefer full-precision FP32 `best_ai_ref.pt` unless `best_ai_ref_local_lite.pt` is strictly newer
        if LOCAL_LITE_CHECKPOINT_PATH.stat().st_mtime > DEFAULT_CHECKPOINT_PATH.stat().st_mtime + 60.0:
            return LOCAL_LITE_CHECKPOINT_PATH
        return DEFAULT_CHECKPOINT_PATH

    for cand in (DEFAULT_CHECKPOINT_PATH, LOCAL_LITE_CHECKPOINT_PATH):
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


def apply_whistle_calibration(
    base_probs: np.ndarray,
    foul_sensitivity: float = DEFAULT_WHISTLE_SENSITIVITY,
    charge_block_bias: float = 0.0,
) -> Tuple[np.ndarray, int, float]:
    """
    Smoothly recalibrate 3-class probabilities and ruling around `DEFAULT_WHISTLE_SENSITIVITY` (0.65):
      - Maps `[0.25, 0.95]` asymmetrically around `0.65` (`u in [-1.0, +1.0]`, `u = 0` at `0.65`)
        so tightening (`0.65 -> 0.95`) and loosening (`0.65 -> 0.25`) each span full dynamic range.
      - Modulates foul-vs-legal odds via `exp(1.30 * u + 0.12)` so all 3 probability bars scale
        smoothly and monotonically with zero discontinuity, while shifting Def <-> Off via `charge_block_bias`.
      - Applies hierarchical foul threshold `clip(0.50 - 0.16 * u, 0.28, 0.74)` (`0.50` at `0.65`).
    """
    probs = np.clip(np.asarray(base_probs, dtype=np.float64).copy(), 1e-5, None)
    probs = probs / float(probs.sum())

    if abs(charge_block_bias) > 1e-4:
        shift = float(np.clip(charge_block_bias, -0.45, 0.45)) * float(probs[1] + probs[2]) * 0.5
        probs[2] = max(1e-4, probs[2] + shift)
        probs[1] = max(1e-4, probs[1] - shift)
        probs = probs / float(probs.sum())

    s = float(np.clip(foul_sensitivity, 0.20, 0.95))
    anchor = DEFAULT_WHISTLE_SENSITIVITY
    if s <= anchor:
        u = (s - anchor) / max(1e-4, anchor - MIN_WHISTLE_SENSITIVITY)
    else:
        u = (s - anchor) / max(1e-4, MAX_WHISTLE_SENSITIVITY - anchor)
    u = float(np.clip(u, -1.15, 1.0))

    foul_gain = float(np.exp(1.35 * u + 0.02))
    probs[1] *= foul_gain
    probs[2] *= foul_gain
    probs = np.clip(probs, 1e-5, None)
    probs = probs / float(probs.sum())

    foul_prob_total = float(probs[1] + probs[2])
    top_foul_prob = float(max(probs[1], probs[2]))
    foul_threshold = float(np.clip(0.545 - 0.16 * u, 0.30, 0.74))
    max_nofoul_lead = float(np.clip(0.075 + 0.08 * u, -0.02, 0.16))

    if foul_prob_total >= foul_threshold and (top_foul_prob + max_nofoul_lead) >= float(probs[0]):
        pred_id = 1 if probs[1] >= probs[2] else 2
    else:
        pred_id = 0

    return probs, pred_id, foul_threshold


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

    def get_cached_tracking(
        self,
        video_path: str | Path,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        ball_box_scale: float = 1.0,
    ) -> Optional[VideoTrackingResult]:
        """Return cached `VideoTrackingResult` for `video_path` if recently evaluated."""
        vpath = resolve_path(video_path)
        if not vpath.exists():
            return None
        key = self._make_clip_cache_key(vpath, start_sec, end_sec, ball_box_scale)
        cached = self._clip_cache.get(key)
        if cached is not None:
            return cached["track_res"]
        # Fallback: check any cached entry matching file path + mtime + start/end
        st = vpath.stat()
        for k, entry in reversed(self._clip_cache.items()):
            if k[0] == str(vpath) and k[1] == int(st.st_size) and k[2] == int(st.st_mtime_ns):
                if k[3] == round(float(start_sec), 3) and k[4] == round(float(end_sec), 3):
                    return entry["track_res"]
        return None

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

    def _resolve_eval_tube_size(self) -> int:
        """
        Match checkpoint's trained spatial tube resolution (e.g. `224` for Colab Swin3D-S) on GPU/MPS
        accelerators to avoid Swin3D shifted-window relative-position bias distortion at `112px`.
        """
        trained_sz = int(self.model_meta.get("tube_size_trained") or 0)
        if trained_sz >= 112 and self._exec_device != "cpu":
            return trained_sz
        return int(self.profile.tube_size)

    @torch.no_grad()
    def evaluate_video(
        self,
        video_path: str | Path,
        render_annotated: bool = True,
        output_video_path: Optional[str | Path] = None,
        foul_sensitivity: float = DEFAULT_WHISTLE_SENSITIVITY,
        charge_block_bias: float = 0.0,
        temperature_override: Optional[float] = None,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        ball_box_scale: float = 1.0,
        show_ball_box: bool = True,
        show_ball_spotlight: bool = True,
        show_hud: bool = True,
        playback_speed: float = 1.0,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **_ignored_legacy: Any,
    ) -> RefereeRuling:
        def _report(frac: float, msg: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(float(frac), msg)
                except Exception:
                    pass

        ensure_data_directories()
        t0 = time.perf_counter()
        vpath = resolve_path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video clip not found: {vpath}")

        cache_key = self._make_clip_cache_key(vpath, start_sec, end_sec, ball_box_scale)
        eval_tube_size = self._resolve_eval_tube_size()
        use_tta = (self.profile.name == "colab-t4") or (self._exec_device in ("cuda", "mps"))
        use_vars = bool(self.model_meta.get("use_vars_multiview", False))
        use_amp = bool(self.profile.amp_fp16 and self._exec_device.startswith("cuda"))
        amp_dtype = torch.bfloat16 if self.profile.amp_dtype_name == "bfloat16" else torch.float16

        stage_timings: Dict[str, float] = {
            "tracking_sec": 0.0,
            "pose_crop_sec": 0.0,
            "neural_vars_sec": 0.0,
            "decision_total_sec": 0.0,
            "hud_render_sec": 0.0,
            "cache_hit": 0.0,
        }
        if cache_key in self._clip_cache:
            _report(0.55, "Reusing cached Ball-Box trajectory & Swin3D-S multi-view logits...")
            stage_timings["cache_hit"] = 1.0
            cached = self._clip_cache[cache_key]
            self._clip_cache.move_to_end(cache_key)
            track_res = cached["track_res"]
            centers = cached["centers"]
            contact_priors = cached["contact_priors"]
            raw_logits = cached["raw_logits"]
            per_view_logits = cached["per_view_logits"]
            frame_whistle_probs = cached["frame_whistle_probs"]
            view_weights_arr = cached["view_weights_arr"]
            probs_batch = self._logits_to_probs(raw_logits, temperature_override)
            if cached["mode"] == "vars":
                avg_probs = (
                    (0.54 * probs_batch[0] + 0.46 * probs_batch[1])
                    if probs_batch.shape[0] == 2
                    else probs_batch[0].copy()
                )
            else:
                w_arr = cached["legacy_win_weights"]
                avg_probs = (probs_batch * w_arr[:, None]).sum(axis=0)
        else:
            t_s1 = time.perf_counter()
            _report(0.12, "Scanning court & locking single Ball Box (Basketball-YOLO11s + RTS Kalman)...")
            track_res = self.tracker.analyze_video(
                vpath,
                start_sec=start_sec,
                end_sec=end_sec,
                ball_box_scale=ball_box_scale,
            )
            centers = self.tracker.select_window_centers(track_res, num_windows=self.profile.inference_windows)
            t_s2 = time.perf_counter()
            stage_timings["tracking_sec"] = round(t_s2 - t_s1, 3)

            _report(0.42, "Extracting 1:1 Ball-Box crops & confidence-gated 16-D Pose contact mechanics...")
            extracted_windows = self.tracker.extract_multi_window_tubes_and_poses(
                video_path=vpath,
                track_result=track_res,
                center_frames=centers,
                tube_frames=self.profile.tube_frames,
                tube_size=eval_tube_size,
                run_pose=True,
            )
            t_s3 = time.perf_counter()
            stage_timings["pose_crop_sec"] = round(t_s3 - t_s2, 3)

            _report(0.64, f"Evaluating {self.backbone_arch.upper()} + VARS Multi-View Referee Head...")
            norm_views: List[torch.Tensor] = []
            role_views: List[torch.Tensor] = []
            contact_priors = []

            for c_idx, (raw_tube, role_kin) in zip(centers, extracted_windows):
                norm_t = normalize_rgb_tube(
                    raw_tube,
                    target_size=eval_tube_size,
                    backbone_arch=self.backbone_arch,
                )
                norm_views.append(norm_t)
                role_views.append(role_kin)
                c_score = track_res.frame_tracks[min(c_idx, len(track_res.frame_tracks) - 1)].contact_score
                contact_priors.append(max(0.15, float(c_score)))

            if use_vars and len(norm_views) >= 1:
                bag_orig = torch.stack(norm_views, dim=0)
                rk_orig = torch.stack(role_views, dim=0)
                fps_v_pre = max(1.0, float(track_res.fps))
                n_tr_pre = max(1, len(track_res.frame_tracks))
                single_long_pre = (len(track_res.shot_boundaries) <= 1) and ((float(n_tr_pre) / fps_v_pre) >= 13.5)
                eff_priors_list: List[float] = []
                for c_f_i, cp_v in zip(centers, contact_priors):
                    if not single_long_pre or n_tr_pre <= 1:
                        tp_v = 1.0
                    else:
                        fr_v = float(c_f_i) / float(max(1, n_tr_pre - 1))
                        if fr_v < 0.36:
                            tp_v = 0.32 + 0.68 * (fr_v / 0.36)
                        elif fr_v > 0.82:
                            tp_v = 1.00 - 0.52 * ((fr_v - 0.82) / 0.18)
                        else:
                            tp_v = 1.0
                    eff_priors_list.append(float(cp_v) * tp_v)
                k_active = 1 if len(track_res.shot_boundaries) <= 1 else min(2, len(norm_views))
                top_view_set = set(np.argsort(-np.asarray(eff_priors_list))[:k_active].tolist())
                vm_1d = torch.tensor([ idx_v in top_view_set for idx_v in range(len(norm_views)) ], dtype=torch.bool)
                if use_tta:
                    bag_flip = torch.flip(bag_orig, dims=[-1])
                    batch_bags = torch.stack([bag_orig, bag_flip], dim=0).to(self._exec_device)
                    batch_rks = torch.stack([rk_orig, rk_orig], dim=0).to(self._exec_device)
                    batch_vms = torch.stack([vm_1d, vm_1d], dim=0).to(self._exec_device)
                else:
                    batch_bags = bag_orig.unsqueeze(0).to(self._exec_device)
                    batch_rks = rk_orig.unsqueeze(0).to(self._exec_device)
                    batch_vms = vm_1d.unsqueeze(0).to(self._exec_device)

                with torch.amp.autocast(
                    device_type="cuda" if use_amp else "cpu",
                    dtype=amp_dtype if use_amp else torch.float32,
                    enabled=use_amp,
                ):
                    logits_out, attn_out, pv_logits_out, frame_logits_out = (
                        self.model.forward_with_attention_and_frames(
                            batch_bags,
                            role_kinematics=batch_rks,
                            view_mask=batch_vms,
                        )
                    )

                vars_logits_cpu = logits_out.float().cpu()
                attn_cpu = attn_out.float().cpu()
                pv_cpu = pv_logits_out.float().cpu()
                fprobs_all = torch.softmax(frame_logits_out.float(), dim=-1).cpu().numpy()

                # Contact-prior-gated view logit fusion over active action-core views
                cp_t = torch.tensor(eff_priors_list, dtype=torch.float32)
                cp_rel = cp_t / torch.clamp(cp_t.max(), min=1e-5)
                gated_vw = attn_cpu * (0.35 + 0.65 * cp_rel.unsqueeze(0))
                gated_vw = gated_vw / torch.clamp(gated_vw.sum(dim=-1, keepdim=True), min=1e-6)
                contact_pooled_logits = (gated_vw.unsqueeze(-1) * pv_cpu).sum(dim=1)
                raw_logits = 0.68 * vars_logits_cpu + 0.32 * contact_pooled_logits
                attn_np = gated_vw.numpy()

                probs_np = self._logits_to_probs(raw_logits, temperature_override)
                if use_tta and probs_np.shape[0] == 2:
                    avg_probs = 0.54 * probs_np[0] + 0.46 * probs_np[1]
                    view_weights_arr = 0.54 * attn_np[0] + 0.46 * attn_np[1]
                    per_view_logits = 0.54 * pv_cpu[0] + 0.46 * pv_cpu[1]
                    frame_whistle_probs = 0.54 * fprobs_all[0] + 0.46 * fprobs_all[1]
                else:
                    avg_probs = probs_np[0].copy()
                    view_weights_arr = attn_np[0]
                    per_view_logits = pv_cpu[0]
                    frame_whistle_probs = fprobs_all[0]
                cache_entry = {
                    "mode": "vars",
                    "track_res": track_res,
                    "centers": centers,
                    "extracted_windows": extracted_windows,
                    "contact_priors": contact_priors,
                    "raw_logits": raw_logits,
                    "per_view_logits": per_view_logits,
                    "frame_whistle_probs": frame_whistle_probs,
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
                    logits_out, _, _, frame_logits_out = self.model.forward_with_attention_and_frames(
                        batch_tubes,
                        role_kinematics=batch_roles,
                    )
                raw_logits = logits_out.float().cpu()
                fprobs_flat = torch.softmax(frame_logits_out.float().squeeze(1), dim=-1).cpu().numpy()
                if use_tta and raw_logits.shape[0] == 2 * len(norm_views):
                    per_view_logits = 0.54 * raw_logits[0::2] + 0.46 * raw_logits[1::2]
                    frame_whistle_probs = 0.54 * fprobs_flat[0::2] + 0.46 * fprobs_flat[1::2]
                else:
                    per_view_logits = raw_logits
                    frame_whistle_probs = fprobs_flat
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
                    "per_view_logits": per_view_logits,
                    "frame_whistle_probs": frame_whistle_probs,
                    "view_weights_arr": view_weights_arr,
                    "legacy_win_weights": weights_arr,
                }

            self._clip_cache[cache_key] = cache_entry
            while len(self._clip_cache) > 6:
                self._clip_cache.popitem(last=False)
            stage_timings["neural_vars_sec"] = round(time.perf_counter() - t_s3, 3)

        # Apply biomechanical heuristic prior ONLY when no trained foul checkpoint is loaded (untrained baseline)
        is_ckpt_loaded = bool(self.model_meta.get("checkpoint_loaded", False))
        if not is_ckpt_loaded:
            global_peak_ft = track_res.frame_tracks[min(int(track_res.peak_frame_idx), len(track_res.frame_tracks) - 1)]
            peak_kin = np.array(global_peak_ft.role_kinematics, dtype=np.float64)
            carrier_speed, contester_speed = float(peak_kin[4]), float(peak_kin[5])
            contester_stationary, carrier_into_contester = float(peak_kin[7]), float(peak_kin[8])
            if contester_stationary >= 0.75 and carrier_into_contester >= 0.55 and carrier_speed >= 0.32:
                avg_probs[2] += 0.10
            elif contester_speed >= 0.35 and contester_stationary <= 0.45:
                avg_probs[1] += 0.08

        base_unbiased = np.clip(avg_probs.copy(), 1e-5, None)
        base_unbiased = base_unbiased / float(base_unbiased.sum())
        base_probs_dict = {CLASS_NAMES[i]: round(float(base_unbiased[i]), 4) for i in range(len(CLASS_NAMES))}
        cal_temp = round(float(torch.clamp(self.model.temperature.float(), min=0.25, max=5.0).item()), 4)
        raw_logits_list = [[round(float(v), 4) for v in row] for row in raw_logits.tolist()]

        avg_probs, pred_id, _ = apply_whistle_calibration(
            base_unbiased,
            foul_sensitivity=foul_sensitivity,
            charge_block_bias=charge_block_bias,
        )

        # Select decisive whistle window + exact temporal whistle frame using neural foul & frame attention
        fps_val = max(1.0, float(track_res.fps))
        n_total_tr = max(1, len(track_res.frame_tracks))
        clip_dur_total = float(n_total_tr) / fps_val
        single_long_bcast = (len(track_res.shot_boundaries) <= 1) and (clip_dur_total >= 13.5)

        def _broadcast_action_prior(frame_i: int) -> float:
            if not single_long_bcast or n_total_tr <= 1:
                return 1.0
            fr = float(frame_i) / float(max(1, n_total_tr - 1))
            if fr < 0.36:
                return 0.32 + 0.68 * (fr / 0.36)
            if fr > 0.82:
                return 1.00 - 0.52 * ((fr - 0.82) / 0.18)
            return 1.0

        per_view_probs = self._logits_to_probs(per_view_logits, temperature_override)
        cp_arr_f = np.array(contact_priors, dtype=np.float64)
        cp_norm = cp_arr_f / max(1e-6, float(np.max(cp_arr_f)))
        vw_arr_f = np.asarray(view_weights_arr, dtype=np.float64).reshape(-1)
        vw_norm = vw_arr_f / max(1e-6, float(np.max(vw_arr_f)))
        temporal_priors = np.array([_broadcast_action_prior(int(c)) for c in centers], dtype=np.float64)

        if frame_whistle_probs.ndim == 2 and frame_whistle_probs.shape[0] == len(centers):
            fw_peaks = np.max(frame_whistle_probs, axis=1).astype(np.float64)
            fw_peak_norm = fw_peaks / max(1e-6, float(np.max(fw_peaks)))
        else:
            fw_peak_norm = np.ones(len(centers), dtype=np.float64)

        if pred_id in (1, 2) and per_view_probs.shape[0] == len(centers):
            win_foul_likelihood = 0.72 * per_view_probs[:, pred_id] + 0.28 * (
                per_view_probs[:, 1] + per_view_probs[:, 2]
            )
            win_scores = (
                win_foul_likelihood
                * (0.45 + 0.55 * vw_norm)
                * (0.38 + 0.62 * cp_norm)
                * (0.72 + 0.28 * fw_peak_norm)
                * temporal_priors
            )
        else:
            win_foul_likelihood = (
                (per_view_probs[:, 1] + per_view_probs[:, 2])
                if per_view_probs.shape[0] == len(centers)
                else np.ones(len(centers), dtype=np.float64)
            )
            win_scores = vw_norm * cp_norm * temporal_priors

        decisive_view_idx = int(np.argmax(win_scores)) if len(win_scores) > 0 else 0
        decisive_center = int(centers[decisive_view_idx])
        win_indices = self.tracker._compute_window_indices(track_res, center_frame=decisive_center)
        win_contacts = np.array(
            [float(track_res.frame_tracks[int(fi)].contact_score) for fi in win_indices],
            dtype=np.float64,
        )
        if len(win_indices) > 0:
            c_max = float(np.max(win_contacts))
            c_frame_norm = (win_contacts / c_max) if c_max > 1e-4 else np.full_like(win_contacts, 0.5)
            if (
                frame_whistle_probs.ndim == 2
                and decisive_view_idx < frame_whistle_probs.shape[0]
                and frame_whistle_probs.shape[1] == len(win_indices)
            ):
                p_whistle = np.asarray(frame_whistle_probs[decisive_view_idx], dtype=np.float64)
                p_frame_norm = p_whistle / max(1e-6, float(np.max(p_whistle)))
                neural_w = 0.68 if is_ckpt_loaded else 0.25
                frame_scores = neural_w * p_frame_norm + (1.0 - neural_w) * c_frame_norm
            else:
                frame_scores = c_frame_norm
            whistle_frame = int(win_indices[int(np.argmax(frame_scores))])
        else:
            whistle_frame = int(track_res.peak_frame_idx)

        peak_ft = track_res.frame_tracks[min(whistle_frame, len(track_res.frame_tracks) - 1)]
        probs_dict = {CLASS_NAMES[i]: round(float(avg_probs[i]), 4) for i in range(len(CLASS_NAMES))}

        # Project continuous neural whistle likelihood curve onto full video frame timeline
        full_whistle_signal = np.zeros(n_total_tr, dtype=np.float64)
        for v_i, c_val in enumerate(centers):
            v_indices = self.tracker._compute_window_indices(track_res, center_frame=int(c_val))
            v_foul_prob = float(win_foul_likelihood[v_i]) if v_i < len(win_foul_likelihood) else 0.5
            v_tprior = float(temporal_priors[v_i]) if v_i < len(temporal_priors) else 1.0
            if (
                frame_whistle_probs.ndim == 2
                and v_i < frame_whistle_probs.shape[0]
                and frame_whistle_probs.shape[1] == len(v_indices)
            ):
                v_fp = np.asarray(frame_whistle_probs[v_i], dtype=np.float64)
                v_fp_norm = v_fp / max(1e-6, float(np.max(v_fp)))
                for t_k, fi_raw in enumerate(v_indices):
                    fi_clamped = min(max(0, int(fi_raw)), n_total_tr - 1)
                    sig_val = min(
                        1.0,
                        v_tprior
                        * v_foul_prob
                        * (0.65 * float(v_fp_norm[t_k]) + 0.35 * float(track_res.frame_tracks[fi_clamped].contact_score)),
                    )
                    if sig_val > full_whistle_signal[fi_clamped]:
                        full_whistle_signal[fi_clamped] = sig_val

        decision_elapsed = round(time.perf_counter() - t0, 3)
        stage_timings["decision_total_sec"] = decision_elapsed

        start_f_tl = max(0, int(round(start_sec * fps_val))) if start_sec > 0.0 else 0
        end_f_tl = (
            min(track_res.total_frames, int(round(end_sec * fps_val)))
            if (end_sec > start_sec and end_sec > 0.0)
            else track_res.total_frames
        )
        end_f_tl = max(start_f_tl + 1, min(len(track_res.frame_tracks), end_f_tl))
        n_span = max(1, end_f_tl - start_f_tl)
        step_tl = max(1, int(np.ceil(n_span / 160.0)))
        tl_indices = list(range(start_f_tl, end_f_tl, step_tl))
        eff_speed = float(np.clip(playback_speed, 0.25, 2.0))
        render_stride_tl = 2 if fps_val > 45.0 else 1
        out_fps_tl = max(8.0, (fps_val / float(render_stride_tl)) * eff_speed)
        n_rendered_tl = max(1, (end_f_tl - start_f_tl + render_stride_tl - 1) // render_stride_tl)
        eff_src_rate = out_fps_tl * float(render_stride_tl)
        rendered_whistle_sec = round(max(0.0, float(whistle_frame - start_f_tl) / eff_src_rate), 3)
        rendered_duration_sec = round(max(0.05, float(n_rendered_tl) / out_fps_tl), 3)

        shot_cuts_sec = [
            round(max(0.0, float(s_f - start_f_tl) / eff_src_rate), 3)
            for s_f, _ in track_res.shot_boundaries[1:]
            if start_f_tl < s_f < end_f_tl
        ]
        timeline_dict: Dict[str, Any] = {
            "rendered_whistle_sec": rendered_whistle_sec,
            "rendered_duration_sec": rendered_duration_sec,
            "whistle_source_frame": int(whistle_frame),
            "start_source_frame": int(start_f_tl),
            "end_source_frame": int(end_f_tl),
            "source_fps": round(fps_val, 4),
            "render_stride": int(render_stride_tl),
            "rendered_fps": round(out_fps_tl, 4),
            "playback_speed": round(eff_src_rate / fps_val, 4),
            "rendered_times": [round(float(i - start_f_tl) / eff_src_rate, 3) for i in tl_indices],
            "source_times": [round(float(track_res.frame_tracks[i].timestamp_sec), 3) for i in tl_indices],
            "frames": [int(i) for i in tl_indices],
            "contact": [round(float(track_res.frame_tracks[i].contact_score), 3) for i in tl_indices],
            "whistle_signal": [round(float(full_whistle_signal[i]), 3) for i in tl_indices],
            "bodies": [int(track_res.frame_tracks[i].bodies_in_box) for i in tl_indices],
            "ball_conf": [round(float(track_res.frame_tracks[i].ball_conf), 3) for i in tl_indices],
            "off_speed": [
                round(
                    float(track_res.frame_tracks[i].role_kinematics[4])
                    if len(track_res.frame_tracks[i].role_kinematics) > 5
                    else 0.0,
                    3,
                )
                for i in tl_indices
            ],
            "def_speed": [
                round(
                    float(track_res.frame_tracks[i].role_kinematics[5])
                    if len(track_res.frame_tracks[i].role_kinematics) > 5
                    else 0.0,
                    3,
                )
                for i in tl_indices
            ],
        }

        annotated_str: Optional[str] = None
        if render_annotated:
            t_rend0 = time.perf_counter()
            _report(0.76, "Rendering single Ball-Box Broadcast VAR HUD MP4...")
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
                progress_callback=progress_callback,
            )
            annotated_str = str(dest_mp4)
            stage_timings["hud_render_sec"] = round(time.perf_counter() - t_rend0, 3)

        _report(1.0, "Complete")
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
            whistle_timestamp_sec=round(float(whistle_frame / fps_val), 2),
            peak_contact_score=round(float(track_res.peak_contact_score), 3),
            ball_detection_rate=round(float(track_res.ball_detection_rate), 3),
            inference_windows_evaluated=len(centers),
            latency_sec=elapsed,
            view_attention_weights=[round(float(w), 4) for w in view_weights_arr.tolist()],
            fps=round(fps_val, 3),
            total_frames=int(track_res.total_frames),
            duration_sec=round(float(track_res.total_frames / fps_val), 2),
            calibrated_temperature=cal_temp,
            base_probabilities=base_probs_dict,
            raw_view_logits=raw_logits_list,
            shot_cut_timestamps=shot_cuts_sec,
            timeline=timeline_dict,
            decision_latency_sec=decision_elapsed,
            stage_timings_sec=stage_timings,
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
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **_ignored_legacy: Any,
    ) -> Path:
        """
        Render ONLY the single smooth `ball_box` around the basketball (ZERO individual player boxes)
        with a broadcast VAR scoreboard overlay and whistle impact pulse at `whistle_frame_idx`.
        """
        dest_video.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(source_video))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source video for rendering: {source_video}")

        fps = track_result.fps
        render_stride = 2 if fps > 45.0 else 1
        eff_in_fps = fps / float(render_stride)
        out_fps = max(8.0, eff_in_fps * float(np.clip(playback_speed, 0.25, 2.0)))

        src_w = max(2, int(track_result.width))
        src_h = max(2, int(track_result.height))
        max_render_w = 960
        render_scale = min(1.0, float(max_render_w) / float(src_w)) if src_w > max_render_w else 1.0
        raw_out_w = int(round(src_w * render_scale))
        raw_out_h = int(round(src_h * render_scale))
        even_w = raw_out_w if raw_out_w % 2 == 0 else raw_out_w - 1
        even_h = raw_out_h if raw_out_h % 2 == 0 else raw_out_h - 1
        rx_scale = float(even_w) / float(src_w)
        ry_scale = float(even_h) / float(src_h)
        r_iso = 0.5 * (rx_scale + ry_scale)

        writer, is_native_h264 = _open_browser_compatible_writer(dest_video, out_fps, even_w, even_h)

        start_f = max(0, int(round(start_sec * fps))) if start_sec > 0.0 else 0
        end_f = int(round(end_sec * fps)) if (end_sec > start_sec and end_sec > 0.0) else track_result.total_frames
        total_span = max(1, end_f - start_f)

        scale = max(0.42, min(1.15, even_w / 1280.0))
        font = cv2.FONT_HERSHEY_SIMPLEX
        trail_len = 18
        tracks = track_result.frame_tracks
        n_tracked = len(tracks)

        spot_r = max(4, int(round(0.74 * track_result.ball_box_side * r_iso)))
        circle_mask_u8 = np.zeros((2 * spot_r + 1, 2 * spot_r + 1), dtype=np.uint8)
        cv2.circle(circle_mask_u8, (spot_r, spot_r), spot_r, 255, -1)
        circle_mask_bool = circle_mask_u8 > 0

        # Compact corner scorebug (~77% smaller area than before, sitting neatly in top-left corner)
        hud_x, hud_y = max(6, int(round(10 * scale))), max(6, int(round(10 * scale)))
        hud_w = min(even_w - hud_x - 4, max(145, int(round(252 * scale))))
        hud_h = min(even_h - hud_y - 4, max(76, int(round(108 * scale))))
        hud_bg = np.full((max(1, hud_h), max(1, hud_w), 3), (14, 17, 26), dtype=np.uint8)
        hud_hdr_h = min(hud_h, max(1, int(round(19 * scale))))
        hud_bg[:hud_hdr_h, :] = (22, 27, 42)

        f_idx = 0
        if start_f > 40:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(max(0, start_f - 12)))
            pos_now = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0))
            if 0 <= pos_now <= start_f:
                f_idx = pos_now
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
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
            if render_scale < 0.999:
                frame = cv2.resize(frame, (even_w, even_h), interpolation=cv2.INTER_AREA)
            elif frame.shape[1] != even_w or frame.shape[0] != even_h:
                frame = frame[:even_h, :even_w].copy()

            if progress_callback is not None and (f_idx - start_f) % 45 == 0:
                try:
                    frac = 0.76 + 0.22 * min(1.0, (f_idx - start_f) / float(total_span))
                    progress_callback(frac, f"Encoding Broadcast VAR HUD ({f_idx - start_f}/{total_span} frames)...")
                except Exception:
                    pass

            ft = tracks[min(f_idx, n_tracked - 1)]
            is_foul_active = (predicted_class_id != 0) and (f_idx >= max(0, whistle_frame_idx - max(2, render_stride)))
            whistle_delta = f_idx - whistle_frame_idx
            active_cls = predicted_class_id if is_foul_active else 0
            box_color = CLASS_BGR_COLORS[active_cls]
            bx_i = int(round(ft.ball_xy[0] * rx_scale))
            by_i = int(round(ft.ball_xy[1] * ry_scale))
            raw_ix1, raw_iy1, raw_ix2, raw_iy2 = ft.ball_box
            ix1 = int(np.clip(round(raw_ix1 * rx_scale), 0, even_w - 2))
            iy1 = int(np.clip(round(raw_iy1 * ry_scale), 0, even_h - 2))
            ix2 = int(np.clip(round(raw_ix2 * rx_scale), ix1 + 2, even_w))
            iy2 = int(np.clip(round(raw_iy2 * ry_scale), iy1 + 2, even_h))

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
                    ppx, ppy = p_prev[0] * rx_scale, p_prev[1] * ry_scale
                    pcx, pcy = p_curr[0] * rx_scale, p_curr[1] * ry_scale
                    if np.hypot(pcx - ppx, pcy - ppy) < 0.14 * even_w:
                        alpha_k = (k - t_start) / float(max(1, trail_len))
                        thickness = max(1, int(round(4 * alpha_k * scale)))
                        cv2.line(
                            frame,
                            (int(round(ppx)), int(round(ppy))),
                            (int(round(pcx)), int(round(pcy))),
                            (25, 185, 255),
                            thickness,
                            cv2.LINE_AA,
                        )

                b_rad = max(7, int(round(ft.ball_radius * 1.25 * r_iso)))
                cv2.circle(frame, (bx_i, by_i), b_rad, (0, 225, 255), max(2, int(round(2.2 * scale))), cv2.LINE_AA)
                cv2.circle(frame, (bx_i, by_i), 3, (255, 255, 255), -1, cv2.LINE_AA)

            # 2. Single Smooth Bounding Box Around the Ball (`ft.ball_box`) — NO Player Boxes!
            if show_ball_box:
                # Expanding whistle pulse bracket right at `whistle_frame_idx` for unmistakable visual impact
                if predicted_class_id != 0 and -render_stride <= whistle_delta <= 14:
                    pad_p = int(round((4 + whistle_delta * 1.6) * scale))
                    px1, py1 = max(0, ix1 - pad_p), max(0, iy1 - pad_p)
                    px2, py2 = min(even_w - 1, ix2 + pad_p), min(even_h - 1, iy2 + pad_p)
                    p_thick = max(1, int(round((3.0 - 0.16 * max(0, whistle_delta)) * scale)))
                    cv2.rectangle(frame, (px1, py1), (px2, py2), box_color, p_thick, cv2.LINE_AA)

                box_thick = max(2, int(round((3.5 if is_foul_active else 2) * scale)))
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), box_color, box_thick, cv2.LINE_AA)

                corner_len = max(12, int(round(0.14 * (ix2 - ix1))))
                c_thick = max(3, int(round((5 if is_foul_active else 3.5) * scale)))
                for (cx, cy), (dx, dy) in (
                    ((ix1, iy1), (1, 1)),
                    ((ix2, iy1), (-1, 1)),
                    ((ix1, iy2), (1, -1)),
                    ((ix2, iy2), (-1, -1)),
                ):
                    cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), box_color, c_thick, cv2.LINE_AA)
                    cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), box_color, c_thick, cv2.LINE_AA)

                if predicted_class_id != 0 and not is_foul_active:
                    badge_txt = "BALL BOX | MONITORING"
                else:
                    badge_txt = _BALL_BOX_BADGES[active_cls]

                (tw, th), _ = cv2.getTextSize(badge_txt, font, 0.38 * scale, max(1, int(round(1.3 * scale))))
                pill_h = th + 7
                pill_w = tw + 12
                bx_left = ix1
                by_top = max(pill_h, iy1)
                # Avoid colliding with the top-left HUD when the ball travels near the upper-left corner
                if show_hud and bx_left < (hud_x + hud_w + 6) and (by_top - pill_h) < (hud_y + hud_h + 6):
                    if (ix2 - pill_w) >= (hud_x + hud_w + 4):
                        bx_left = max(0, ix2 - pill_w)
                    elif (iy2 + pill_h) < even_h - 2:
                        by_top = iy2 + pill_h
                bx_right = min(even_w - 2, bx_left + pill_w)
                cv2.rectangle(frame, (bx_left, by_top - pill_h), (bx_right, by_top), box_color, -1)
                cv2.putText(
                    frame,
                    badge_txt,
                    (bx_left + 6, by_top - 4),
                    font,
                    0.38 * scale,
                    (255, 255, 255),
                    max(1, int(round(1.3 * scale))),
                    cv2.LINE_AA,
                )

            # 3. Compact Top-Left Broadcast VAR Scorebug HUD (sub-ROI alpha blend)
            if show_hud and hud_w > 10 and hud_h > 10:
                hud_roi = frame[hud_y : hud_y + hud_h, hud_x : hud_x + hud_w]
                cv2.addWeighted(hud_bg, 0.84, hud_roi, 0.16, 0, dst=hud_roi)
                cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (55, 66, 90), 1)
                accent_w = max(3, int(round(3.5 * scale)))
                cv2.rectangle(frame, (hud_x, hud_y), (hud_x + accent_w, hud_y + hud_h), box_color, -1)

                pad_l = hud_x + accent_w + max(4, int(round(7 * scale)))
                prof_tag = f"AI REF ({self.backbone_arch.upper()})"
                cv2.putText(
                    frame,
                    prof_tag,
                    (pad_l, hud_y + max(9, int(round(13 * scale)))),
                    font,
                    0.31 * scale,
                    (195, 210, 235),
                    1,
                    cv2.LINE_AA,
                )
                time_badge = f"{ft.timestamp_sec:04.2f}s | C:{ft.contact_score:.2f}"
                (tb_w, _), _ = cv2.getTextSize(time_badge, font, 0.30 * scale, 1)
                cv2.putText(
                    frame,
                    time_badge,
                    (hud_x + hud_w - tb_w - max(4, int(round(7 * scale))), hud_y + max(9, int(round(13 * scale)))),
                    font,
                    0.30 * scale,
                    (130, 225, 255),
                    1,
                    cv2.LINE_AA,
                )

                short_calls = {0: "NO FOUL", 1: "DEF FOUL", 2: "OFF FOUL"}
                if predicted_class_id == 0:
                    ruling_headline = "NO FOUL (Legal Guarding)"
                elif is_foul_active:
                    ruling_headline = f"WHISTLE {whistle_frame_idx / fps:.2f}s: {short_calls.get(predicted_class_id, 'FOUL')}"
                else:
                    ruling_headline = f"WATCHING (Whistle @ {whistle_frame_idx / fps:.2f}s)"

                cv2.putText(
                    frame,
                    ruling_headline[:36],
                    (pad_l, hud_y + max(19, int(round(31 * scale)))),
                    font,
                    0.33 * scale,
                    CLASS_BGR_COLORS[predicted_class_id if is_foul_active else 0],
                    1,
                    cv2.LINE_AA,
                )

                bar_labels = [
                    ("No Foul", probabilities.get("no_foul", 0.0), CLASS_BGR_COLORS[0], 0),
                    ("Def Foul", probabilities.get("defensive_foul", 0.0), CLASS_BGR_COLORS[1], 1),
                    ("Off Foul", probabilities.get("offensive_foul", 0.0), CLASS_BGR_COLORS[2], 2),
                ]
                bx_start = pad_l + max(48, int(round(84 * scale)))
                bx_max_w = max(26, hud_x + hud_w - bx_start - max(5, int(round(8 * scale))))
                bar_h_px = max(4, int(round(6 * scale)))
                for row_i, (lbl, p_val, b_col, c_idx) in enumerate(bar_labels):
                    ry = hud_y + int(round((47 + row_i * 15) * scale))
                    is_win = c_idx == predicted_class_id
                    cv2.putText(
                        frame,
                        f"{lbl:<8} {p_val * 100:4.1f}%",
                        (pad_l, ry),
                        font,
                        0.29 * scale,
                        (255, 255, 255) if is_win else (188, 196, 212),
                        1,
                        cv2.LINE_AA,
                    )
                    bar_top = ry - bar_h_px
                    bar_bot = ry
                    cv2.rectangle(frame, (bx_start, bar_top), (bx_start + bx_max_w, bar_bot), (40, 46, 62), -1)
                    fill_w = int(round(bx_max_w * float(np.clip(p_val, 0.0, 1.0))))
                    if fill_w > 0:
                        cv2.rectangle(frame, (bx_start, bar_top), (bx_start + fill_w, bar_bot), b_col, -1)
                    if is_win:
                        cv2.rectangle(frame, (bx_start, bar_top), (bx_start + bx_max_w, bar_bot), b_col, 1)

                # Slim 2px live contact bar + compact footer
                c_bar_y = hud_y + int(round(86 * scale))
                c_bar_h = max(2, int(round(2.5 * scale)))
                c_bar_w = hud_w - (pad_l - hud_x) - max(5, int(round(8 * scale)))
                cv2.rectangle(frame, (pad_l, c_bar_y), (pad_l + c_bar_w, c_bar_y + c_bar_h), (38, 44, 58), -1)
                c_fill = int(round(c_bar_w * float(np.clip(ft.contact_score, 0.0, 1.0))))
                if c_fill > 0:
                    c_col = (55, 75, 245) if ft.contact_score >= 0.55 else (235, 195, 50)
                    cv2.rectangle(frame, (pad_l, c_bar_y), (pad_l + c_fill, c_bar_y + c_bar_h), c_col, -1)

                telem_txt = f"Box {track_result.ball_box_side}px | In-Box:{ft.bodies_in_box} | F:{f_idx}"
                cv2.putText(
                    frame,
                    telem_txt,
                    (pad_l, hud_y + int(round(101 * scale))),
                    font,
                    0.28 * scale,
                    (158, 174, 196),
                    1,
                    cv2.LINE_AA,
                )

            writer.write(frame)
            f_idx += 1

        cap.release()
        writer.release()
        if not is_native_h264 or (dest_video.exists() and dest_video.stat().st_size < 1024):
            _remux_h264_for_browsers(dest_video)
        logger.info("Rendered annotated Ball-Box AI Referee video -> %s", dest_video)
        return dest_video


def evaluate_test_directory(
    profile: HardwareProfile,
    test_dir: Path = TEST_DIR,
    checkpoint_path: Optional[Path] = None,
    foul_sensitivity: float = DEFAULT_WHISTLE_SENSITIVITY,
    ball_box_scale: float = 1.0,
    render_annotated: bool = True,
    include_manifest_clips: bool = False,
) -> List[Dict[str, Any]]:
    import csv

    resolved_dir = resolve_path(test_dir)
    clips: List[Path] = []
    seen_paths: set[Path] = set()
    if resolved_dir.exists():
        for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm"):
            for cp in sorted(resolved_dir.glob(ext)):
                rp = cp.resolve()
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    clips.append(cp)

    gt_by_stem: Dict[str, Dict[str, Any]] = {}
    if TEST_METADATA_CSV.exists():
        try:
            with open(TEST_METADATA_CSV, "r", encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    pid = str(row.get("play_id") or "").strip()
                    vp_str = str(row.get("video_path") or "").strip()
                    vstem = Path(vp_str).stem
                    if pid:
                        gt_by_stem[pid] = row
                    if vstem:
                        gt_by_stem[vstem] = row
                    if include_manifest_clips and vp_str:
                        cand_p = resolve_path(vp_str)
                        if cand_p.exists() and cand_p.resolve() not in seen_paths:
                            seen_paths.add(cand_p.resolve())
                            clips.append(cand_p)
        except Exception:
            pass

    if not clips:
        logger.warning("No video clips found in %s", resolved_dir)
        return []

    engine = AIRefereeEngine(profile=profile, checkpoint_path=checkpoint_path)
    results: List[Dict[str, Any]] = []
    correct_cnt = 0
    labeled_cnt = 0
    for clip in clips:
        ruling = engine.evaluate_video(
            clip,
            render_annotated=render_annotated,
            foul_sensitivity=foul_sensitivity,
            ball_box_scale=ball_box_scale,
        )
        r_dict = ruling.to_dict()
        gt_row = gt_by_stem.get(clip.stem)
        if gt_row is not None and str(gt_row.get("class_id", "")).strip().isdigit():
            true_cid = int(gt_row["class_id"])
            r_dict["ground_truth_class_id"] = true_cid
            r_dict["ground_truth_class_name"] = ID_TO_CLASS.get(true_cid, str(gt_row.get("class_name") or ""))
            r_dict["correct"] = bool(ruling.predicted_class_id == true_cid)
            labeled_cnt += 1
            if r_dict["correct"]:
                correct_cnt += 1
        results.append(r_dict)

    if labeled_cnt > 0:
        logger.info(
            "Held-Out Test Accuracy: %d / %d (%.1f%%) at whistle_sensitivity=%.2f",
            correct_cnt,
            labeled_cnt,
            100.0 * correct_cnt / labeled_cnt,
            foul_sensitivity,
        )

    summary_json = ANNOTATED_DIR / "test_rulings.json"
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved %d test rulings -> %s", len(results), summary_json)
    return results
