"""Pure Ball-Box Tracker: Locks Strictly Onto the Basketball & Evaluates Contact Inside the Ball Box."""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2
import numpy as np
import torch

from ai_ref.constants import (
    BBALL_BALL_CLASS_IDS,
    BBALL_PLAYER_CLASS_IDS,
    BBALL_REFEREE_CLASS_ID,
    COCO_PERSON_CLASS_ID,
    COCO_SPORTS_BALL_CLASS_ID,
    PROJECT_ROOT,
    ROLE_KINEMATIC_DIM,
    WEIGHTS_DIR,
)
from ai_ref.profiles import HardwareProfile

logger = logging.getLogger("ai_ref.tracking")


@dataclass
class DecodedClipScan:
    """In-RAM decoded scan buffer produced by background CPU worker threads."""

    video_path: str
    fps: float
    orig_w: int
    orig_h: int
    down_w: int
    down_h: int
    start_frame: int
    total_read: int
    scan_stride: int
    sampled_indices: List[int]
    sampled_frames_bgr: List[np.ndarray]
    sampled_hists: List[np.ndarray]


@dataclass
class FrameBallTrack:
    """Per-frame ball coordinates, single Ball-Zone bounding box, and in-box contact telemetry."""

    frame_idx: int
    timestamp_sec: float
    ball_xy: Tuple[float, float]
    ball_radius: float
    ball_conf: float
    ball_source: str  # 'bball_yolo' | 'ball_interp'
    ball_box: Tuple[int, int, int, int]  # Single box strictly around the ball!
    bodies_in_box: int = 0
    contact_score: float = 0.0
    role_kinematics: Tuple[float, ...] = field(default_factory=lambda: (0.0,) * ROLE_KINEMATIC_DIM)

    @property
    def interaction_box(self) -> Tuple[int, int, int, int]:
        """Alias preserving backward compatibility with callers expecting `interaction_box`."""
        return self.ball_box


@dataclass
class VideoTrackingResult:
    """Full-clip ball-box trajectory and in-box contact peaks (zero individual player tracking)."""

    video_path: str
    total_frames: int
    fps: float
    width: int
    height: int
    peak_frame_idx: int
    peak_timestamp_sec: float
    peak_contact_score: float
    ball_detection_rate: float
    ball_box_side: int
    shot_boundaries: List[Tuple[int, int]] = field(default_factory=list)
    shot_peaks: List[Tuple[int, float]] = field(default_factory=list)
    frame_tracks: List[FrameBallTrack] = field(default_factory=list)


def decode_video_scan_frames(
    video_path: str | Path,
    max_live_play_sec: float,
    scan_fps: float,
    yolo_imgsz: int,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
) -> DecodedClipScan:
    """Thread-safe C++ OpenCV decoder preparing sampled frames & shot-cut histograms in RAM."""
    vpath = Path(video_path)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {vpath}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    start_frame = max(0, int(round(start_sec * fps))) if start_sec > 0.0 else 0
    if end_sec > start_sec and end_sec > 0.0:
        max_frame_excl = int(round(end_sec * fps))
    else:
        max_frame_excl = start_frame + int(round(max_live_play_sec * fps))

    scan_stride = max(1, int(round(fps / max(1.0, scan_fps))))
    down_w = min(orig_w, max(640, yolo_imgsz))
    down_h = max(2, int(round(orig_h * (down_w / max(1, orig_w)))))

    sampled_indices: List[int] = []
    sampled_frames: List[np.ndarray] = []
    sampled_hists: List[np.ndarray] = []

    frame_idx = 0
    total_read = 0
    while True:
        if max_frame_excl > 0 and frame_idx >= max_frame_excl:
            break
        if not cap.grab():
            break
        total_read += 1
        if frame_idx >= start_frame and (frame_idx - start_frame) % scan_stride == 0:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                small = (
                    frame
                    if (frame.shape[1] == down_w and frame.shape[0] == down_h)
                    else cv2.resize(frame, (down_w, down_h), interpolation=cv2.INTER_AREA)
                )
                sampled_indices.append(frame_idx)
                sampled_frames.append(small)
                hsv_small = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv_small], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                sampled_hists.append(hist.flatten())
        frame_idx += 1
    cap.release()

    if not sampled_frames:
        raise RuntimeError(f"Video {vpath} yielded zero readable frames in requested range.")

    return DecodedClipScan(
        video_path=str(vpath),
        fps=fps,
        orig_w=orig_w,
        orig_h=orig_h,
        down_w=down_w,
        down_h=down_h,
        start_frame=start_frame,
        total_read=total_read,
        scan_stride=scan_stride,
        sampled_indices=sampled_indices,
        sampled_frames_bgr=sampled_frames,
        sampled_hists=sampled_hists,
    )


def _box_intersection_area(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    return float(max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1))


def _clip_box_to_zone(
    box: Tuple[float, float, float, float],
    zone: Tuple[float, float, float, float],
) -> Optional[Tuple[float, float, float, float]]:
    cx1 = max(box[0], zone[0])
    cy1 = max(box[1], zone[1])
    cx2 = min(box[2], zone[2])
    cy2 = min(box[3], zone[3])
    if (cx2 - cx1) < 6.0 or (cy2 - cy1) < 6.0:
        return None
    return (cx1, cy1, cx2, cy2)


def _box_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    inter = _box_intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter / (area_a + area_b - inter))


def _zero_phase_smooth(values: np.ndarray, alpha: float = 0.35, passes: int = 2) -> np.ndarray:
    out = values.astype(np.float64).copy()
    if len(out) <= 1:
        return out
    for _ in range(passes):
        fwd = np.empty_like(out)
        bwd = np.empty_like(out)
        fwd[0] = out[0]
        for i in range(1, len(out)):
            fwd[i] = alpha * out[i] + (1.0 - alpha) * fwd[i - 1]
        bwd[-1] = out[-1]
        for i in range(len(out) - 2, -1, -1):
            bwd[i] = alpha * out[i] + (1.0 - alpha) * bwd[i + 1]
        out = 0.5 * (fwd + bwd)
    return out


def _clamp_slew_rate(values: np.ndarray, max_step: float) -> np.ndarray:
    if len(values) <= 1 or max_step <= 0.0:
        return values.copy()
    out = values.astype(np.float64).copy()
    for i in range(1, len(out)):
        delta = out[i] - out[i - 1]
        if abs(delta) > max_step:
            out[i] = out[i - 1] + np.sign(delta) * max_step
    return out


def _make_ball_box(
    bx: float,
    by: float,
    box_side: float,
    orig_w: int,
    orig_h: int,
) -> Tuple[float, float, float, float]:
    """
    Construct the single square Ball-Zone Box strictly centered around `(bx, by)`.
    Slightly shifted downward (`+0.05 * box_side`) so hands/arms/chests reaching for the
    held or dribbled ball sit squarely inside the box.
    """
    half = 0.5 * box_side
    cx = float(np.clip(bx, half, max(half, orig_w - half)))
    cy = float(np.clip(by + 0.05 * box_side, half, max(half, orig_h - half)))
    x1 = float(np.clip(cx - half, 0.0, max(0.0, orig_w - box_side)))
    y1 = float(np.clip(cy - half, 0.0, max(0.0, orig_h - box_side)))
    x2 = float(min(orig_w, x1 + box_side))
    y2 = float(min(orig_h, y1 + box_side))
    return (x1, y1, x2, y2)


def _compute_single_crop_pose_features(
    kpts: np.ndarray,
    crop_w: int,
    crop_h: int,
    base_row: np.ndarray,
) -> np.ndarray:
    """Measure skeletal collision/wrist/torso geometry strictly inside the cropped Ball Box."""
    out_row = base_row.copy()
    if kpts.ndim != 3 or kpts.shape[0] < 2 or kpts.shape[1] < 17:
        return out_row

    norm_s = float(max(32, crop_h))
    ball_xy = np.array([0.50 * crop_w, 0.45 * crop_h], dtype=np.float64)

    dists = []
    for p_i in range(kpts.shape[0]):
        valid_pts = kpts[p_i][kpts[p_i, :, 0] > 1.0]
        if len(valid_pts) == 0:
            continue
        # Distance of this person's wrists/elbows/shoulders to the ball at the center of the box
        upper_pts = kpts[p_i][[5, 6, 7, 8, 9, 10]]
        vu = upper_pts[upper_pts[:, 0] > 1.0]
        ref_pts = vu if len(vu) > 0 else valid_pts
        dists.append((float(np.linalg.norm(ref_pts - ball_xy[None, :], axis=-1).min()), p_i))
    if len(dists) < 2:
        return out_row

    dists.sort(key=lambda x: x[0])
    p_closest = kpts[dists[0][1]]   # Ball-carrier inside the ball box
    p_contester = kpts[dists[1][1]] # Second player reaching/colliding inside the ball box

    c_wrists = p_contester[[9, 10]]
    h_arms = p_closest[[7, 8, 9, 10]]
    valid_cw = c_wrists[c_wrists[:, 0] > 1.0]
    valid_ha = h_arms[h_arms[:, 0] > 1.0]
    if len(valid_cw) > 0 and len(valid_ha) > 0:
        pw_d = np.linalg.norm(valid_cw[:, None, :] - valid_ha[None, :, :], axis=-1).min() / norm_s
        out_row[10] = float(np.clip(pw_d, 0.0, 2.0))
    if len(valid_cw) > 0:
        wb_d = np.linalg.norm(valid_cw - ball_xy[None, :], axis=-1).min() / norm_s
        out_row[11] = float(np.clip(wb_d, 0.0, 2.0))

    h_torso = p_closest[[5, 6, 11, 12]]
    c_torso = p_contester[[5, 6, 11, 12]]
    vht = h_torso[h_torso[:, 0] > 1.0]
    vct = c_torso[c_torso[:, 0] > 1.0]
    if len(vht) > 0 and len(vct) > 0:
        t_dist = float(np.linalg.norm(vht.mean(axis=0) - vct.mean(axis=0)) / norm_s)
        out_row[12] = float(np.clip(1.0 - 1.6 * t_dist, 0.0, 1.0))

    c_hips = p_contester[[11, 12]]
    c_shld = p_contester[[5, 6]]
    if np.all(c_hips[:, 0] > 1.0) and np.all(c_shld[:, 0] > 1.0):
        axis_v = c_shld.mean(axis=0) - c_hips.mean(axis=0)
        anorm = float(np.linalg.norm(axis_v))
        if anorm > 2.0:
            out_row[13] = float(np.clip(-axis_v[1] / anorm, 0.0, 1.0))

    h_elbows = p_closest[[7, 8]]
    vhe = h_elbows[h_elbows[:, 0] > 1.0]
    if len(vhe) > 0 and len(vct) > 0:
        ed_dist = np.linalg.norm(vhe - vct.mean(axis=0)[None, :], axis=-1).min() / norm_s
        out_row[14] = float(np.clip(1.0 - 2.0 * ed_dist, 0.0, 1.0))

    h_ank = p_closest[[15, 16]]
    c_ank = p_contester[[15, 16]]
    vha_f = h_ank[h_ank[:, 0] > 1.0]
    vca_f = c_ank[c_ank[:, 0] > 1.0]
    if len(vha_f) > 0 and len(vca_f) > 0:
        adist = np.linalg.norm(vha_f[:, None, :] - vca_f[None, :, :], axis=-1).min() / norm_s
        out_row[15] = float(np.clip(1.0 - 2.2 * adist, 0.0, 1.0))

    return out_row


class BallCentricTracker:
    """
    Pure Ball-Zone Tracker:
      - NEVER tracks or draws boxes on individual full-court players!
      - Anchors 100% strictly onto Basketball detections (`ball_vis_full`, `ball_vis_visible`,
        `ball_vis_partial`, `ball-in-basket`) with spike rejection & slew-clamped smoothing.
      - Places ONE single box around the ball (`ball_box`) and measures physical collisions
        occurring STRICTLY INSIDE that ball box.
    """

    def __init__(
        self,
        profile: HardwareProfile,
        allow_heuristic_fallback: bool = True,
        allow_hf_download: bool = True,
        ball_box_scale: float = 1.0,
    ) -> None:
        self.profile = profile
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.allow_hf_download = allow_hf_download
        self.ball_box_scale = float(np.clip(ball_box_scale, 0.60, 1.60))
        self._yolo: Any = None
        self._is_bball_yolo: bool = False
        self._load_attempted: bool = False
        self._pose_yolo: Any = None
        self._pose_attempted: bool = False
        self._active_yolo_batch: int = max(1, profile.yolo_batch_size)
        self._active_pose_batch: int = max(1, profile.pose_batch_size)

    def _cuda_predict_kwargs(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {}
        if self.profile.amp_fp16 and self.profile.device.startswith("cuda"):
            try:
                from ultralytics.cfg import DEFAULT_CFG_DICT

                if "quantize" in DEFAULT_CFG_DICT:
                    extra["quantize"] = 16
                else:
                    extra["half"] = True
            except Exception:
                extra["quantize"] = 16
        return extra

    def _ensure_yolo(self) -> Any:
        if self._load_attempted:
            return self._yolo
        self._load_attempted = True

        try:
            from ultralytics import YOLO

            chosen_path = self.profile.resolve_yolo_weights(allow_download=self.allow_hf_download)
            if not Path(chosen_path).exists():
                for cand in (
                    WEIGHTS_DIR / "yolo11n.pt",
                    PROJECT_ROOT / "yolo11n.pt",
                    PROJECT_ROOT.parent / "yolo11n.pt",
                ):
                    if cand.exists() and cand.stat().st_size > 100_000:
                        chosen_path = str(cand)
                        break

            self._yolo = YOLO(chosen_path)
            names_map = getattr(self._yolo, "names", {}) or {}
            names_vals = {str(v).lower() for v in names_map.values()}
            self._is_bball_yolo = ("ball_vis_full" in names_vals) or ("player-in-possession" in names_vals)
            logger.info(
                "Loaded ball detector %s (basketball_specialized=%s, super_batch=%d)",
                Path(chosen_path).name,
                self._is_bball_yolo,
                self._active_yolo_batch,
            )
        except Exception as exc:
            if not self.allow_heuristic_fallback:
                raise
            logger.warning("YOLO unavailable (%s); using synthetic HSV ball fallback.", exc)
            self._yolo = None
            self._is_bball_yolo = False

        return self._yolo

    def _ensure_pose_yolo(self) -> Any:
        if self._pose_attempted:
            return self._pose_yolo
        self._pose_attempted = True
        try:
            from ultralytics import YOLO

            pose_path = self.profile.resolve_pose_weights()
            if Path(pose_path).exists() or self.allow_hf_download:
                self._pose_yolo = YOLO(pose_path)
        except Exception as exc:
            logger.debug("Optional YOLOv11-Pose unavailable (%s).", exc)
            self._pose_yolo = None
        return self._pose_yolo

    def _run_yolo_chunk_with_oom_guard(self, frames_bgr: List[np.ndarray]) -> List[Any]:
        yolo = self._ensure_yolo()
        if yolo is None or not frames_bgr:
            return []

        # Detect balls + anonymous body silhouettes (used ONLY to count/measure body overlap INSIDE the ball box!)
        target_classes = (
            list(BBALL_BALL_CLASS_IDS + BBALL_PLAYER_CLASS_IDS)
            if self._is_bball_yolo
            else [COCO_PERSON_CLASS_ID, COCO_SPORTS_BALL_CLASS_ID]
        )
        extra_kwargs = self._cuda_predict_kwargs()
        conf_th = 0.14 if self._is_bball_yolo else 0.16

        out_results: List[Any] = []
        idx = 0
        total = len(frames_bgr)
        while idx < total:
            bsize = min(self._active_yolo_batch, total - idx)
            sub = frames_bgr[idx : idx + bsize]
            try:
                preds = yolo.predict(
                    sub,
                    classes=target_classes,
                    conf=conf_th,
                    iou=0.50,
                    imgsz=self.profile.yolo_imgsz,
                    batch=len(sub),
                    device=self.profile.device,
                    verbose=False,
                    **extra_kwargs,
                )
                out_results.extend(preds)
                idx += bsize
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self._active_yolo_batch > 8:
                    self._active_yolo_batch = max(8, self._active_yolo_batch // 2)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    logger.warning("CUDA OOM -> backed off YOLO super-batch to %d", self._active_yolo_batch)
                else:
                    raise
        return out_results

    def _parse_single_frame_yolo_result(
        self,
        res: Any,
        frame_bgr: np.ndarray,
        orig_w: int,
        orig_h: int,
    ) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float, float]]]:
        """Return `(anonymous_body_boxes, ball_boxes)` in original frame coordinates."""
        h_in, w_in = frame_bgr.shape[:2]
        sx = orig_w / max(1.0, float(w_in))
        sy = orig_h / max(1.0, float(h_in))

        bodies: List[Tuple[float, float, float, float]] = []
        balls: List[Tuple[float, float, float, float, float]] = []

        if res is not None and getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
            boxes = res.boxes
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            clss = boxes.cls.detach().cpu().numpy().astype(int)

            for (bx1, by1, bx2, by2), cf, cid in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = float(bx1 * sx), float(by1 * sy), float(bx2 * sx), float(by2 * sy)
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)

                if self._is_bball_yolo:
                    if cid == BBALL_REFEREE_CLASS_ID:
                        continue
                    if cid in BBALL_BALL_CLASS_IDS and cf >= 0.14:
                        if 0.006 * orig_h <= max(bw, bh) <= 0.15 * orig_h and 0.45 <= (bw / bh) <= 2.15:
                            eff_cf = float(cf) * (1.10 if cid in (1, 3) else 0.95)
                            balls.append((x1, y1, x2, y2, min(0.99, eff_cf)))
                    elif cid in BBALL_PLAYER_CLASS_IDS and cf >= 0.28:
                        if 0.08 * orig_h <= bh <= 0.78 * orig_h and y2 >= 0.22 * orig_h:
                            bodies.append((x1, y1, x2, y2))
                else:
                    if cid == COCO_PERSON_CLASS_ID and cf >= 0.30:
                        if 0.08 * orig_h <= bh <= 0.76 * orig_h and y2 >= 0.24 * orig_h:
                            bodies.append((x1, y1, x2, y2))
                    elif cid == COCO_SPORTS_BALL_CLASS_ID and cf >= 0.16:
                        if 0.008 * orig_h <= max(bw, bh) <= 0.13 * orig_h and 0.50 <= (bw / bh) <= 1.95:
                            balls.append((x1, y1, x2, y2, float(cf)))

        # Synthetic canvas fallback ONLY when zero neural detections occurred (e.g. unit test drawings)
        if not balls and not bodies:
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            omask = cv2.inRange(hsv, np.array([6, 120, 100]), np.array([22, 255, 255]))
            for c in cv2.findContours(omask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                rx, ry, rw, rh = cv2.boundingRect(c)
                if 16 <= rw * rh <= 2500 and 0.6 <= (rw / max(1, rh)) <= 1.6:
                    balls.append((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy, 0.65))
            bg_bgr = np.median(frame_bgr, axis=(0, 1)).astype(np.int16)
            diff_max = np.max(np.abs(frame_bgr.astype(np.int16) - bg_bgr), axis=2).astype(np.uint8)
            _, pmask = cv2.threshold(diff_max, 28, 255, cv2.THRESH_BINARY)
            pmask[omask > 0] = 0
            for c in cv2.findContours(pmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                rx, ry, rw, rh = cv2.boundingRect(c)
                if rh >= 0.12 * h_in and rw <= 0.60 * w_in:
                    bodies.append((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy))

        return bodies, balls

    def detect_super_batch_clips(
        self,
        decoded_clips: Sequence[DecodedClipScan],
    ) -> List[List[Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float, float]]]]]:
        yolo = self._ensure_yolo()
        per_clip_dets: List[List[Any]] = [[None] * len(dc.sampled_frames_bgr) for dc in decoded_clips]

        if yolo is None:
            for c_i, dc in enumerate(decoded_clips):
                for f_i, frm in enumerate(dc.sampled_frames_bgr):
                    per_clip_dets[c_i][f_i] = self._parse_single_frame_yolo_result(None, frm, dc.orig_w, dc.orig_h)
            return per_clip_dets

        buckets: Dict[Tuple[int, int], List[Tuple[int, int, np.ndarray]]] = defaultdict(list)
        for c_i, dc in enumerate(decoded_clips):
            for f_i, frm in enumerate(dc.sampled_frames_bgr):
                buckets[(frm.shape[0], frm.shape[1])].append((c_i, f_i, frm))

        for _, items in buckets.items():
            frames_only = [it[2] for it in items]
            raw_preds = self._run_yolo_chunk_with_oom_guard(frames_only)
            for (c_i, f_i, frm), res in zip(items, raw_preds):
                dc = decoded_clips[c_i]
                per_clip_dets[c_i][f_i] = self._parse_single_frame_yolo_result(res, frm, dc.orig_w, dc.orig_h)

        return per_clip_dets

    def build_tracking_from_decoded(
        self,
        decoded: DecodedClipScan,
        all_detections: List[Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float, float]]]],
        ball_box_scale: Optional[float] = None,
    ) -> VideoTrackingResult:
        """
        1. Tracks ONLY the basketball (never anchoring to random players!).
        2. Places ONE single square `ball_box` around `(bx, by)`.
        3. Measures contact & kinematics STRICTLY from bodies/motion overlapping INSIDE `ball_box`.
        """
        fps = decoded.fps
        orig_w = decoded.orig_w
        orig_h = decoded.orig_h
        sampled_indices = decoded.sampled_indices
        sampled_frames_bgr = decoded.sampled_frames_bgr
        sampled_hists = decoded.sampled_hists
        total_read = decoded.total_read
        scan_stride = decoded.scan_stride
        sx_inv = decoded.down_w / max(1.0, float(orig_w))
        sy_inv = decoded.down_h / max(1.0, float(orig_h))

        cut_positions: List[int] = [0]
        for i in range(1, len(sampled_hists)):
            corr = float(cv2.compareHist(sampled_hists[i - 1], sampled_hists[i], cv2.HISTCMP_CORREL))
            if corr < 0.54:
                cut_positions.append(i)
        cut_positions.append(len(sampled_indices))

        shot_boundaries: List[Tuple[int, int]] = []
        shot_sample_ranges: List[Tuple[int, int]] = []
        for c_i in range(len(cut_positions) - 1):
            s_pos = cut_positions[c_i]
            e_pos = cut_positions[c_i + 1] - 1
            shot_sample_ranges.append((s_pos, max(s_pos, e_pos)))
            start_f = sampled_indices[s_pos]
            end_f = sampled_indices[e_pos] if c_i < len(cut_positions) - 2 else (total_read - 1)
            shot_boundaries.append((start_f, max(start_f, end_f)))

        # Compute clean constant Ball-Zone Box side (scaled by median court scale + user `ball_box_scale`)
        body_heights = [(b[3] - b[1]) for bodies, _ in all_detections for b in bodies if (b[3] - b[1]) > 20.0]
        median_bh = float(np.median(body_heights)) if body_heights else float(0.26 * orig_h)
        eff_scale = self.ball_box_scale if ball_box_scale is None else float(np.clip(ball_box_scale, 0.60, 1.60))
        min_dim = min(orig_w, orig_h)
        ball_box_side = int(
            round(
                np.clip(
                    1.75 * median_bh * eff_scale,
                    0.24 * min_dim,
                    0.75 * min_dim,
                )
            )
        )

        # Pure Basketball Trajectory (anchored 100% strictly to Basketball detections — ZERO player anchors!)
        n_samp = len(sampled_indices)
        samp_bx = np.full(n_samp, 0.50 * orig_w, dtype=np.float64)
        samp_by = np.full(n_samp, 0.48 * orig_h, dtype=np.float64)
        samp_rad = np.full(n_samp, max(9.0, 0.065 * median_bh), dtype=np.float64)
        samp_conf = np.zeros(n_samp, dtype=np.float64)
        samp_src: List[str] = ["ball_interp"] * n_samp
        shot_has_ball = np.zeros(n_samp, dtype=np.float64)
        direct_ball_hits = 0

        for s_pos, e_pos in shot_sample_ranges:
            cand_k: List[int] = []
            cand_x: List[float] = []
            cand_y: List[float] = []
            cand_r: List[float] = []
            cand_cf: List[float] = []

            prev_xy: Optional[Tuple[float, float]] = None
            for k in range(s_pos, e_pos + 1):
                _, balls_k = all_detections[k]
                if not balls_k:
                    continue
                best_b = None
                best_sc = -1e9
                for b in balls_k:
                    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                    jump_pen = 0.0
                    if prev_xy is not None:
                        jump_pen = float(np.hypot(bcx - prev_xy[0], bcy - prev_xy[1])) / max(60.0, 2.2 * median_bh)
                    sc = float(b[4]) * 2.5 - jump_pen
                    if sc > best_sc:
                        best_sc = sc
                        best_b = b

                if best_b is not None:
                    bcx = float(np.clip(0.5 * (best_b[0] + best_b[2]), 0.03 * orig_w, 0.97 * orig_w))
                    bcy = float(np.clip(0.5 * (best_b[1] + best_b[3]), 0.03 * orig_h, 0.94 * orig_h))
                    cand_k.append(k)
                    cand_x.append(bcx)
                    cand_y.append(bcy)
                    cand_r.append(max(8.0, 0.5 * max(best_b[2] - best_b[0], best_b[3] - best_b[1])))
                    cand_cf.append(float(best_b[4]))
                    prev_xy = (bcx, bcy)
                    direct_ball_hits += 1

            # Reject isolated false-positive ball spikes (> 0.14 * orig_w from local 5-point median)
            if len(cand_k) >= 4:
                xs_arr = np.array(cand_x, dtype=np.float64)
                ys_arr = np.array(cand_y, dtype=np.float64)
                keep_mask = np.ones(len(cand_k), dtype=bool)
                max_spike = max(0.14 * orig_w, 1.35 * median_bh)
                for idx_a in range(len(cand_k)):
                    lo = max(0, idx_a - 2)
                    hi = min(len(cand_k), idx_a + 3)
                    med_x = float(np.median(xs_arr[lo:hi]))
                    med_y = float(np.median(ys_arr[lo:hi]))
                    if np.hypot(xs_arr[idx_a] - med_x, ys_arr[idx_a] - med_y) > max_spike:
                        keep_mask[idx_a] = False
                if int(keep_mask.sum()) >= 2:
                    cand_k = [cand_k[i] for i in range(len(cand_k)) if keep_mask[i]]
                    cand_x = [cand_x[i] for i in range(len(cand_x)) if keep_mask[i]]
                    cand_y = [cand_y[i] for i in range(len(cand_y)) if keep_mask[i]]
                    cand_r = [cand_r[i] for i in range(len(cand_r)) if keep_mask[i]]
                    cand_cf = [cand_cf[i] for i in range(len(cand_cf)) if keep_mask[i]]

            for k_i, r_i, cf_i in zip(cand_k, cand_r, cand_cf):
                samp_rad[k_i] = r_i
                samp_conf[k_i] = cf_i
                samp_src[k_i] = "bball_yolo"

            shot_seq = np.arange(s_pos, e_pos + 1, dtype=np.float64)
            if cand_k:
                ix = np.interp(shot_seq, np.array(cand_k, dtype=np.float64), np.array(cand_x))
                iy = np.interp(shot_seq, np.array(cand_k, dtype=np.float64), np.array(cand_y))
                if len(shot_seq) >= 3:
                    ix = _zero_phase_smooth(ix, alpha=0.36, passes=2)
                    iy = _zero_phase_smooth(iy, alpha=0.36, passes=2)
                max_samp_step = 0.028 * orig_w * max(1, scan_stride)
                samp_bx[s_pos : e_pos + 1] = _clamp_slew_rate(ix, max_step=max_samp_step)
                samp_by[s_pos : e_pos + 1] = _clamp_slew_rate(iy, max_step=max_samp_step)
                density = len(cand_k) / float(max(1, e_pos - s_pos + 1))
                shot_has_ball[s_pos : e_pos + 1] = float(np.clip(0.55 + density, 0.55, 1.0))
                for k in range(s_pos, e_pos + 1):
                    if samp_conf[k] == 0.0:
                        samp_conf[k] = 0.25
            else:
                shot_has_ball[s_pos : e_pos + 1] = 0.0

        # Evaluate physical collisions STRICTLY INSIDE the single `ball_box` around `(bx, by)`!
        samp_ball_box = np.zeros((n_samp, 4), dtype=np.float64)
        samp_bodies_cnt = np.zeros(n_samp, dtype=np.int32)
        samp_contact = np.zeros(n_samp, dtype=np.float64)
        samp_kin = np.zeros((n_samp, ROLE_KINEMATIC_DIM), dtype=np.float64)

        dt_sec = max(1.0 / fps, scan_stride / fps)
        prev_c1: Optional[Tuple[float, float]] = None
        prev_c2: Optional[Tuple[float, float]] = None
        prev_patch_gray: Optional[np.ndarray] = None

        for s_idx in range(n_samp):
            if sampled_indices[s_idx] in {b[0] for b in shot_boundaries}:
                prev_c1 = None
                prev_c2 = None
                prev_patch_gray = None

            bx, by = samp_bx[s_idx], samp_by[s_idx]
            bbox_zone = _make_ball_box(bx, by, float(ball_box_side), orig_w, orig_h)
            samp_ball_box[s_idx] = bbox_zone
            zone_area = max(1.0, (bbox_zone[2] - bbox_zone[0]) * (bbox_zone[3] - bbox_zone[1]))

            # Measure pixel-level motion energy strictly inside the Ball Box!
            frm_s = sampled_frames_bgr[s_idx]
            zx1 = int(np.clip(round(bbox_zone[0] * sx_inv), 0, decoded.down_w - 2))
            zy1 = int(np.clip(round(bbox_zone[1] * sy_inv), 0, decoded.down_h - 2))
            zx2 = int(np.clip(round(bbox_zone[2] * sx_inv), zx1 + 2, decoded.down_w))
            zy2 = int(np.clip(round(bbox_zone[3] * sy_inv), zy1 + 2, decoded.down_h))
            patch_gray = cv2.resize(
                cv2.cvtColor(frm_s[zy1:zy2, zx1:zx2], cv2.COLOR_BGR2GRAY),
                (48, 48),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)
            motion_energy = (
                float(np.mean(np.abs(patch_gray - prev_patch_gray)) / 42.0)
                if prev_patch_gray is not None
                else 0.15
            )
            motion_energy = float(np.clip(motion_energy, 0.0, 1.0))
            prev_patch_gray = patch_gray

            # Clip all detected bodies strictly to `bbox_zone` — anything outside the ball box is ignored!
            bodies_raw, _ = all_detections[s_idx]
            clipped_in_box: List[Tuple[float, Tuple[float, float, float, float]]] = []
            for b in bodies_raw:
                clipped = _clip_box_to_zone(b, bbox_zone)
                if clipped is None:
                    continue
                c_area = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
                if c_area >= 0.05 * zone_area:
                    d_to_ball = float(np.hypot(0.5 * (clipped[0] + clipped[2]) - bx, 0.5 * (clipped[1] + clipped[3]) - by))
                    clipped_in_box.append((d_to_ball, clipped))

            clipped_in_box.sort(key=lambda item: item[0])
            samp_bodies_cnt[s_idx] = len(clipped_in_box)

            norm_s = float(max(32, ball_box_side))
            if len(clipped_in_box) >= 2 and shot_has_ball[s_idx] > 0.0:
                d1, b1 = clipped_in_box[0]  # Body closest to ball inside the box
                d2, b2 = clipped_in_box[1]  # Contesting body inside the box
                c1x, c1y = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
                c2x, c2y = 0.5 * (b2[0] + b2[2]), 0.5 * (b2[1] + b2[3])

                in_box_iou = _box_iou(b1, b2)
                sep_norm = float(np.hypot(c1x - c2x, c1y - c2y) / norm_s)
                d1_norm = float(d1 / norm_s)
                d2_norm = float(d2 / norm_s)

                v1x = (c1x - prev_c1[0]) / (norm_s * dt_sec) if prev_c1 is not None else 0.0
                v1y = (c1y - prev_c1[1]) / (norm_s * dt_sec) if prev_c1 is not None else 0.0
                v2x = (c2x - prev_c2[0]) / (norm_s * dt_sec) if prev_c2 is not None else 0.0
                v2y = (c2y - prev_c2[1]) / (norm_s * dt_sec) if prev_c2 is not None else 0.0

                sp1 = float(np.clip(np.hypot(v1x, v1y) / 3.5, 0.0, 2.0))
                sp2 = float(np.clip(np.hypot(v2x, v2y) / 3.5, 0.0, 2.0))

                u_vec = np.array([c2x - c1x, c2y - c1y], dtype=np.float64)
                u_norm = float(np.linalg.norm(u_vec))
                u_hat = (u_vec / u_norm) if u_norm > 1e-4 else np.array([1.0, 0.0])

                closing_v = float(np.clip(np.dot(np.array([v1x - v2x, v1y - v2y]) / 3.5, u_hat), -1.5, 1.5))
                contester_stationary = float(np.exp(-2.8 * sp2))
                v1_mag = float(np.hypot(v1x, v1y))
                into_align = float(np.dot(np.array([v1x, v1y]) / v1_mag, u_hat)) if v1_mag > 0.10 else 0.0
                vert_diff = float(np.clip((b2[1] - b1[1]) / norm_s, -1.0, 1.0))

                samp_kin[s_idx, :10] = [
                    float(np.clip(d1_norm, 0.0, 2.0)),
                    float(np.clip(d2_norm, 0.0, 2.0)),
                    in_box_iou,
                    float(np.clip(sep_norm, 0.0, 2.0)),
                    sp1,
                    sp2,
                    closing_v,
                    contester_stationary,
                    into_align,
                    vert_diff,
                ]
                samp_kin[s_idx, 10:16] = [
                    float(np.clip(sep_norm * 0.75, 0.0, 2.0)),
                    float(np.clip(d2_norm, 0.0, 2.0)),
                    float(np.clip(1.0 - sep_norm, 0.0, 1.0)),
                    float(np.clip(1.0 - 0.35 * sp2, 0.0, 1.0)),
                    float(np.clip(max(0.0, into_align) * in_box_iou, 0.0, 1.0)),
                    float(np.clip(in_box_iou * max(0.0, vert_diff + 0.3), 0.0, 1.0)),
                ]

                tightness = float(np.clip(1.10 - 0.90 * sep_norm, 0.0, 1.0))
                ball_prox = float(np.clip(1.10 - 0.75 * (d1_norm + d2_norm), 0.0, 1.0))
                samp_contact[s_idx] = float(
                    np.clip(
                        (0.38 * tightness + 0.30 * ball_prox + 0.38 * in_box_iou + 0.16 * motion_energy)
                        * shot_has_ball[s_idx],
                        0.0,
                        1.0,
                    )
                )
                prev_c1 = (c1x, c1y)
                prev_c2 = (c2x, c2y)
            elif len(clipped_in_box) == 1 and shot_has_ball[s_idx] > 0.0:
                # Single or NMS-merged colliding silhouette inside the Ball Box
                d1, b1 = clipped_in_box[0]
                c_area_frac = ((b1[2] - b1[0]) * (b1[3] - b1[1])) / zone_area
                w_frac = (b1[2] - b1[0]) / norm_s
                samp_kin[s_idx, 0] = float(np.clip(d1 / norm_s, 0.0, 2.0))
                samp_kin[s_idx, 2] = float(np.clip(0.5 * w_frac, 0.0, 0.6))
                samp_contact[s_idx] = float(
                    np.clip(
                        (0.28 * min(1.0, c_area_frac * 2.4) + 0.30 * motion_energy) * shot_has_ball[s_idx],
                        0.0,
                        0.68,
                    )
                )
                prev_c1 = (0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3]))
                prev_c2 = None
            else:
                # Close-up / occluded bodies: rely strictly on pixel motion energy inside the Ball Box
                samp_contact[s_idx] = float(0.24 * motion_energy * shot_has_ball[s_idx])
                prev_c1 = None
                prev_c2 = None

        samp_arr = np.array(sampled_indices, dtype=np.int32)
        smooth_box = samp_ball_box.copy()
        smooth_contact = _zero_phase_smooth(samp_contact, alpha=0.45, passes=1)
        for s_pos, e_pos in shot_sample_ranges:
            if (e_pos - s_pos + 1) >= 2:
                for col in range(4):
                    smooth_box[s_pos : e_pos + 1, col] = _zero_phase_smooth(
                        samp_ball_box[s_pos : e_pos + 1, col], alpha=0.36, passes=2
                    )

        n_full = max(1, total_read)
        full_frames = np.arange(n_full, dtype=np.float64)
        samp_float = samp_arr.astype(np.float64)

        full_bx = np.interp(full_frames, samp_float, samp_bx)
        full_by = np.interp(full_frames, samp_float, samp_by)
        full_rad = np.interp(full_frames, samp_float, samp_rad)
        full_conf = np.interp(full_frames, samp_float, samp_conf)
        full_contact = np.interp(full_frames, samp_float, smooth_contact)
        full_bb = np.column_stack([np.interp(full_frames, samp_float, smooth_box[:, c]) for c in range(4)])
        full_kin = np.column_stack([np.interp(full_frames, samp_float, samp_kin[:, c]) for c in range(ROLE_KINEMATIC_DIM)])

        nearest_samp = np.clip(
            np.searchsorted(samp_arr, np.arange(n_full, dtype=np.int32), side="right") - 1,
            0,
            n_samp - 1,
        )

        frame_tracks: List[FrameBallTrack] = []
        for f_i in range(n_full):
            s_ref = int(nearest_samp[f_i])
            frame_tracks.append(
                FrameBallTrack(
                    frame_idx=f_i,
                    timestamp_sec=float(f_i / fps),
                    ball_xy=(float(full_bx[f_i]), float(full_by[f_i])),
                    ball_radius=float(full_rad[f_i]),
                    ball_conf=float(full_conf[f_i]),
                    ball_source=samp_src[s_ref],
                    ball_box=(
                        int(round(full_bb[f_i, 0])),
                        int(round(full_bb[f_i, 1])),
                        int(round(full_bb[f_i, 2])),
                        int(round(full_bb[f_i, 3])),
                    ),
                    bodies_in_box=int(samp_bodies_cnt[s_ref]),
                    contact_score=float(full_contact[f_i]),
                    role_kinematics=tuple(float(x) for x in full_kin[f_i]),
                )
            )

        shot_peaks: List[Tuple[int, float]] = []
        for f_s, f_e in shot_boundaries:
            f_e_clamped = min(n_full - 1, f_e)
            if (f_e_clamped - f_s) < max(6, int(0.35 * fps)):
                continue
            seg = full_contact[f_s : f_e_clamped + 1]
            pk_f = f_s + int(np.argmax(seg))
            shot_peaks.append((pk_f, float(full_contact[pk_f])))
        shot_peaks.sort(key=lambda item: item[1], reverse=True)

        active_lo = max(decoded.start_frame, int(0.03 * n_full))
        active_hi = max(active_lo + 1, min(n_full, int(0.97 * n_full)))
        search_slice = full_contact[active_lo:active_hi]
        peak_frame_idx = (active_lo + int(np.argmax(search_slice))) if len(search_slice) > 0 else 0
        if shot_peaks and shot_peaks[0][1] > float(full_contact[peak_frame_idx]):
            peak_frame_idx = shot_peaks[0][0]

        return VideoTrackingResult(
            video_path=decoded.video_path,
            total_frames=n_full,
            fps=fps,
            width=orig_w,
            height=orig_h,
            peak_frame_idx=peak_frame_idx,
            peak_timestamp_sec=float(peak_frame_idx / fps),
            peak_contact_score=float(full_contact[peak_frame_idx]),
            ball_detection_rate=float(direct_ball_hits / max(1, n_samp)),
            ball_box_side=ball_box_side,
            shot_boundaries=shot_boundaries,
            shot_peaks=shot_peaks,
            frame_tracks=frame_tracks,
        )

    def analyze_video(
        self,
        video_path: str | Path,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        ball_box_scale: Optional[float] = None,
    ) -> VideoTrackingResult:
        decoded = decode_video_scan_frames(
            video_path=video_path,
            max_live_play_sec=self.profile.max_live_play_sec,
            scan_fps=self.profile.scan_fps,
            yolo_imgsz=self.profile.yolo_imgsz,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        dets = self.detect_super_batch_clips([decoded])[0]
        return self.build_tracking_from_decoded(decoded, dets, ball_box_scale=ball_box_scale)

    def select_multi_angle_peaks(
        self,
        track_result: VideoTrackingResult,
        max_angles: int = 2,
        min_contact_score: float = 0.12,
    ) -> List[int]:
        chosen = [pk for pk, sc in track_result.shot_peaks if sc >= min_contact_score][: max(1, max_angles)]
        return chosen if chosen else [track_result.peak_frame_idx]

    def select_window_centers(
        self,
        track_result: VideoTrackingResult,
        num_windows: Optional[int] = None,
        manual_center_frame: Optional[int] = None,
    ) -> List[int]:
        k = num_windows if num_windows is not None else self.profile.inference_windows
        peak = track_result.peak_frame_idx if manual_center_frame is None else int(
            np.clip(manual_center_frame, 0, max(0, track_result.total_frames - 1))
        )
        if k <= 1 or track_result.total_frames < 8:
            return [peak]

        delta = max(2, int(round(0.28 * track_result.fps)))
        shot_s, shot_e = 0, track_result.total_frames - 1
        for s, e in track_result.shot_boundaries:
            if s <= peak <= e:
                shot_s, shot_e = s, e
                break

        centers = [peak]
        for mult in (-1, 1, -2, 2):
            if len(centers) >= k:
                break
            cand = int(np.clip(peak + mult * delta, shot_s, shot_e))
            if cand not in centers:
                centers.append(cand)
        return sorted(centers)

    def _compute_window_indices(
        self,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
        window_duration_sec: float = 1.25,
    ) -> np.ndarray:
        t_len = tube_frames or self.profile.tube_frames
        c_idx = track_result.peak_frame_idx if center_frame is None else int(center_frame)

        shot_s, shot_e = 0, max(0, len(track_result.frame_tracks) - 1)
        for s, e in track_result.shot_boundaries:
            if s <= c_idx <= e:
                shot_s, shot_e = s, min(e, len(track_result.frame_tracks) - 1)
                break

        half_span = max(t_len // 2, int(round(0.5 * window_duration_sec * track_result.fps)))
        win_start = max(shot_s, c_idx - half_span)
        win_end = min(shot_e, c_idx + half_span)
        if win_end <= win_start:
            win_start, win_end = shot_s, shot_e

        indices = np.linspace(win_start, max(win_start, win_end), num=t_len).round().astype(int)
        return np.clip(indices, 0, len(track_result.frame_tracks) - 1)

    def crop_tube_from_decoded_ram(
        self,
        decoded: DecodedClipScan,
        track_result: VideoTrackingResult,
        center_frame: int,
        tube_frames: Optional[int] = None,
        tube_size: Optional[int] = None,
        window_duration_sec: float = 1.25,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Crop 1:1 from the exact `ball_box` directly out of the High-RAM scan buffer."""
        spatial = tube_size or self.profile.tube_size
        target_indices = self._compute_window_indices(
            track_result,
            center_frame=center_frame,
            tube_frames=tube_frames,
            window_duration_sec=window_duration_sec,
        )
        samp_arr = np.array(decoded.sampled_indices, dtype=np.int32)
        sx = decoded.down_w / max(1.0, float(decoded.orig_w))
        sy = decoded.down_h / max(1.0, float(decoded.orig_h))

        cropped_rgb: List[np.ndarray] = []
        base_kin = np.array(
            [track_result.frame_tracks[int(i)].role_kinematics for i in target_indices],
            dtype=np.float32,
        )

        for f_idx in target_indices:
            nearest_s = int(np.argmin(np.abs(samp_arr - int(f_idx))))
            bgr = decoded.sampled_frames_bgr[nearest_s]
            bx1, by1, bx2, by2 = track_result.frame_tracks[int(f_idx)].ball_box

            x1 = int(np.clip(round(bx1 * sx), 0, decoded.down_w - 2))
            y1 = int(np.clip(round(by1 * sy), 0, decoded.down_h - 2))
            x2 = int(np.clip(round(bx2 * sx), x1 + 2, decoded.down_w))
            y2 = int(np.clip(round(by2 * sy), y1 + 2, decoded.down_h))

            patch_bgr = bgr[y1:y2, x1:x2]
            if patch_bgr.size == 0:
                patch_bgr = bgr
            resized_bgr = cv2.resize(patch_bgr, (spatial, spatial), interpolation=cv2.INTER_LINEAR)
            cropped_rgb.append(cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB))

        return cropped_rgb, base_kin

    def refine_pose_super_batch(
        self,
        tube_crop_sequences: List[List[np.ndarray]],
        base_kin_sequences: List[np.ndarray],
    ) -> List[np.ndarray]:
        pose_model = self._ensure_pose_yolo()
        if pose_model is None or not tube_crop_sequences:
            return [bk.copy() for bk in base_kin_sequences]

        flat_bgr: List[np.ndarray] = []
        index_map: List[Tuple[int, int]] = []
        for t_seq_i, seq_rgb in enumerate(tube_crop_sequences):
            for f_i, rgb in enumerate(seq_rgb):
                flat_bgr.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                index_map.append((t_seq_i, f_i))

        if not flat_bgr:
            return [bk.copy() for bk in base_kin_sequences]

        crop_h, crop_w = flat_bgr[0].shape[:2]
        pose_imgsz = max(224, min(320, crop_h))
        extra_kwargs = self._cuda_predict_kwargs()

        refined = [bk.copy() for bk in base_kin_sequences]
        idx = 0
        total = len(flat_bgr)

        try:
            while idx < total:
                bsize = min(self._active_pose_batch, total - idx)
                sub_bgr = flat_bgr[idx : idx + bsize]
                try:
                    results = pose_model.predict(
                        sub_bgr,
                        conf=0.25,
                        imgsz=pose_imgsz,
                        batch=len(sub_bgr),
                        device=self.profile.device,
                        verbose=False,
                        **extra_kwargs,
                    )
                    for offset, res in enumerate(results):
                        if res.keypoints is None or res.boxes is None or len(res.boxes) < 2:
                            continue
                        kpts = res.keypoints.xy.detach().cpu().numpy()
                        seq_idx, frame_pos = index_map[idx + offset]
                        refined[seq_idx][frame_pos] = _compute_single_crop_pose_features(
                            kpts, crop_w, crop_h, refined[seq_idx][frame_pos]
                        )
                    idx += bsize
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and self._active_pose_batch > 16:
                        self._active_pose_batch = max(16, self._active_pose_batch // 2)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        logger.warning("CUDA OOM in Pose super-batch -> backed off to %d", self._active_pose_batch)
                    else:
                        raise
        except Exception as exc:
            logger.debug("Pose super-batch skipped: %s", exc)

        return refined

    def extract_role_kinematics_sequence(
        self,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
    ) -> torch.Tensor:
        target_indices = self._compute_window_indices(track_result, center_frame=center_frame, tube_frames=tube_frames)
        rows = [track_result.frame_tracks[int(i)].role_kinematics for i in target_indices]
        return torch.tensor(rows, dtype=torch.float32)

    def extract_tube_and_role_pose(
        self,
        video_path: str | Path,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
        tube_size: Optional[int] = None,
        window_duration_sec: float = 1.25,
        run_pose: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Crop 1:1 from `track_result.frame_tracks[i].ball_box` so model input == visible Ball Box!"""
        spatial = tube_size or self.profile.tube_size
        target_indices = self._compute_window_indices(
            track_result,
            center_frame=center_frame,
            tube_frames=tube_frames,
            window_duration_sec=window_duration_sec,
        )
        needed_set = set(int(x) for x in target_indices)
        max_f = int(target_indices.max())
        decoded_rgb: Dict[int, np.ndarray] = {}

        cap = cv2.VideoCapture(str(video_path))
        cur_f = 0
        last_valid_rgb: Optional[np.ndarray] = None
        while cur_f <= max_f:
            if not cap.grab():
                break
            if cur_f in needed_set:
                ok, frm_bgr = cap.retrieve()
                if ok and frm_bgr is not None:
                    rgb = cv2.cvtColor(frm_bgr, cv2.COLOR_BGR2RGB)
                    decoded_rgb[cur_f] = rgb
                    last_valid_rgb = rgb
            cur_f += 1
        cap.release()

        if last_valid_rgb is None:
            raise RuntimeError(f"Failed decoding action-tube frames from {video_path}")

        orig_h, orig_w = last_valid_rgb.shape[:2]
        cropped_frames: List[np.ndarray] = []
        base_kin = np.array(
            [track_result.frame_tracks[int(i)].role_kinematics for i in target_indices],
            dtype=np.float32,
        )

        for f_idx in target_indices:
            rgb = decoded_rgb.get(int(f_idx), last_valid_rgb)
            bx1, by1, bx2, by2 = track_result.frame_tracks[int(f_idx)].ball_box
            x1 = int(np.clip(bx1, 0, orig_w - 2))
            y1 = int(np.clip(by1, 0, orig_h - 2))
            x2 = int(np.clip(bx2, x1 + 2, orig_w))
            y2 = int(np.clip(by2, y1 + 2, orig_h))

            patch = rgb[y1:y2, x1:x2]
            if patch.size == 0:
                patch = rgb
            resized = cv2.resize(patch, (spatial, spatial), interpolation=cv2.INTER_LINEAR)
            cropped_frames.append(resized)

        if run_pose:
            refined_kin = self.refine_pose_super_batch([cropped_frames], [base_kin])[0]
        else:
            refined_kin = base_kin

        arr = np.stack(cropped_frames, axis=0)
        rgb_tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()
        kin_tensor = torch.from_numpy(refined_kin.astype(np.float32)).contiguous()
        return rgb_tensor, kin_tensor

    def extract_ball_centered_tube(
        self,
        video_path: str | Path,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
        tube_size: Optional[int] = None,
        window_duration_sec: float = 1.25,
    ) -> torch.Tensor:
        rgb_tensor, _ = self.extract_tube_and_role_pose(
            video_path=video_path,
            track_result=track_result,
            center_frame=center_frame,
            tube_frames=tube_frames,
            tube_size=tube_size,
            window_duration_sec=window_duration_sec,
            run_pose=False,
        )
        return rgb_tensor
