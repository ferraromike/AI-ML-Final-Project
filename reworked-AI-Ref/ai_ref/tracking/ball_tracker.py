"""Pure Ball-Box Tracker: Semantic Basketball Lock, Kalman Occlusion Bridge & Role-Consistent In-Box Kinematics."""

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
import torchvision  # noqa: F401 — registers torchvision in sys.modules so Ultralytics NMS uses compiled C++/CUDA ops!

from ai_ref.constants import (
    BBALL_BALL_CLASS_IDS,
    BBALL_DEFENSE_BLOCK_CLASS_IDS,
    BBALL_OFFENSE_ACTION_CLASS_IDS,
    BBALL_PLAYER_CLASS_IDS,
    BBALL_REFEREE_CLASS_ID,
    BBALL_RIM_CLASS_ID,
    COCO_PERSON_CLASS_ID,
    COCO_SPORTS_BALL_CLASS_ID,
    PROJECT_ROOT,
    ROLE_KINEMATIC_DIM,
    WEIGHTS_DIR,
)
from ai_ref.profiles import HardwareProfile, release_gpu_memory

logger = logging.getLogger("ai_ref.tracking")

# Compact typed tuples to keep per-frame detection memory tiny (< 1 KB/frame)
# PlayerTuple: (x1, y1, x2, y2, conf, offense_cue, defense_cue)
PlayerTuple = Tuple[float, float, float, float, float, float, float]
# BallTuple: (x1, y1, x2, y2, conf)
BallTuple = Tuple[float, float, float, float, float]
# RimTuple: (cx, cy, radius, conf)
RimTuple = Tuple[float, float, float, float]
FrameDetections = Tuple[List[PlayerTuple], List[BallTuple], List[RimTuple]]


@dataclass
class DecodedClipScan:
    """Bounded in-RAM decoded scan buffer produced by background CPU worker threads."""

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
    ball_source: str  # 'bball_yolo' | 'possession_bridge' | 'ball_interp'
    ball_box: Tuple[int, int, int, int]  # Single box strictly around the ball!
    bodies_in_box: int = 0
    contact_score: float = 0.0
    role_kinematics: Tuple[float, ...] = field(default_factory=lambda: (0.0,) * ROLE_KINEMATIC_DIM)
    impact_whistle_score: float = 0.0

    @property
    def interaction_box(self) -> Tuple[int, int, int, int]:
        """Alias preserving backward compatibility with callers expecting `interaction_box`."""
        return self.ball_box


@dataclass
class VideoTrackingResult:
    """Full-clip single ball-box trajectory and in-box contact peaks (zero player boxes rendered)."""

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
    # Normalized crop-relative anchors (ball_rx, ball_ry, off_rx, off_ry, def_rx, def_ry) in [0, 1]
    # used strictly internally to align YOLOv11-Pose skeletons with Offense/Defense tracks
    frame_crop_hints: List[Tuple[float, float, float, float, float, float]] = field(
        default_factory=list, repr=False
    )


@dataclass
class _PlayerTracklet:
    """Internal short-term unclipped player tracklet within a single broadcast camera shot."""

    track_id: int
    box: Tuple[float, float, float, float]
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    age: int = 0
    hits: int = 1
    avg_off_cue: float = 0.0
    avg_def_cue: float = 0.0
    pre_ball_prox: float = 0.0


def decode_video_scan_frames(
    video_path: str | Path,
    max_live_play_sec: float,
    scan_fps: float,
    yolo_imgsz: int,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    compute_cpu_hists: bool = False,
) -> DecodedClipScan:
    """Thread-safe C++ OpenCV decoder preparing downscaled scan frames & shot-cut histograms."""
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
    raw_w = min(orig_w, max(640, yolo_imgsz))
    down_w = max(32, int(round(raw_w / 32.0)) * 32)
    down_h = max(32, int(round((orig_h * (down_w / max(1, orig_w))) / 32.0)) * 32)

    sampled_indices: List[int] = []
    sampled_frames: List[np.ndarray] = []
    sampled_hists: List[np.ndarray] = []

    frame_idx = 0
    total_read = 0
    hard_cap = max(7200, (max_frame_excl + 60) if max_frame_excl > 0 else 7200)
    while frame_idx < hard_cap:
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
                if compute_cpu_hists:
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


def compute_live_broadcast_whistle_prior(
    frame_idx: int,
    total_frames: int,
    fps: float,
    shot_boundaries: Sequence[Tuple[int, int]],
    for_whistle_selection: bool = True,
) -> float:
    """
    Temporal action-core & camera-cut prior for whistle localization:
      1. Never blow the whistle inside the dead 1.0s walk-around right before an internal camera cut
         (`[cut_i - 1.0s .. cut_i]` when shot duration >= 2.5s).
      2. Single-shot long broadcast clips (`>= 13.0s`): favor live action core `[0.34 .. 0.84]`,
         suppressing early mid-court bring-up and post-whistle dead-ball huddles.
      3. Multi-shot L2M broadcast clips (`>= 13.0s`) whose Shot 0 (`[0 .. first_cut]`) is `>= 8.5s` long
         (full live play in Shot 0 followed by post-whistle replay/outro cuts, e.g. `0022600196_2132_05`):
         anchor primary whistle selection on Shot 0's live action core `[0.34 .. 0.90]` and strongly
         down-weight post-cut replay/outro tails (`> first_cut`).
    """
    eff_fps = max(1.0, float(fps))
    n_tot = max(1, int(total_frames))
    fi = int(np.clip(frame_idx, 0, n_tot - 1))
    clip_dur = float(n_tot) / eff_fps

    # Pre-cut dead walk-around & post-cut opening ramp guards across camera cuts
    pre_cut_mult = 1.0
    if len(shot_boundaries) >= 2:
        for s_idx, (f_s, f_e) in enumerate(shot_boundaries):
            shot_len_s = float(f_e - f_s + 1) / eff_fps
            if f_s <= fi <= f_e and shot_len_s >= 3.0:
                elapsed_s = float(fi - f_s) / eff_fps
                if elapsed_s < 0.95:
                    open_floor = 0.22 if for_whistle_selection else 0.55
                    pre_cut_mult = min(pre_cut_mult, open_floor + (1.0 - open_floor) * max(0.0, elapsed_s / 0.95))
            if s_idx < len(shot_boundaries) - 1 and f_s <= fi <= f_e and shot_len_s >= 2.5:
                rem_s = float(f_e - fi) / eff_fps
                if rem_s <= 1.0:
                    pre_cut_mult = min(pre_cut_mult, 0.16 + 0.18 * max(0.0, rem_s))
            elif s_idx == len(shot_boundaries) - 1 and f_s <= fi <= f_e and shot_len_s >= 2.5:
                rem_last_s = float(f_e - fi) / eff_fps
                if rem_last_s <= 0.65:
                    pre_cut_mult = min(pre_cut_mult, 0.30)
    elif clip_dur >= 4.0:
        elapsed0_s = float(fi) / eff_fps
        if elapsed0_s < 0.85:
            open0 = 0.25 if for_whistle_selection else 0.60
            pre_cut_mult = min(pre_cut_mult, open0 + (1.0 - open0) * max(0.0, elapsed0_s / 0.85))

    if len(shot_boundaries) <= 1:
        if clip_dur < 13.0 or n_tot <= 1:
            return float(pre_cut_mult)
        fr = float(fi) / float(max(1, n_tot - 1))
        if fr < 0.34:
            env = 0.28 + 0.72 * (fr / 0.34)
        elif fr <= 0.84:
            env = 1.0
        else:
            env = max(0.28, 1.0 - 0.64 * ((fr - 0.84) / 0.16))
        return float(env * pre_cut_mult)

    # Multi-shot clip: check if Shot 0 is a full live broadcast possession (>= 8.5s on a >= 13.0s clip)
    s0_s, s0_e = int(shot_boundaries[0][0]), int(shot_boundaries[0][1])
    s0_dur = float(s0_e - s0_s + 1) / eff_fps
    if clip_dur >= 13.0 and s0_dur >= 8.5:
        if fi <= s0_e:
            fr0 = float(fi - s0_s) / float(max(1, s0_e - s0_s))
            if fr0 < 0.34:
                env0 = 0.28 + 0.72 * (fr0 / 0.34)
            elif fr0 <= 0.90:
                env0 = 1.0
            else:
                env0 = 0.32
            return float(env0 * pre_cut_mult)
        # Post-cut replay / outro tail on a live-play-first broadcast clip
        tail_w = 0.20 if for_whistle_selection else 0.62
        return float(tail_w * pre_cut_mult)

    return float(pre_cut_mult)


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


def _kalman_rts_smooth_1d(
    obs: np.ndarray,
    obs_var: np.ndarray,
    valid_mask: np.ndarray,
    dt: float,
    accel_std: float,
) -> np.ndarray:
    """
    1D Constant-Velocity Rauch-Tung-Striebel (RTS) Kalman Smoother.
    Handles variable observation noise (`R` small for direct ball detections, larger for
    possession-bridge updates) and coasts smoothly through brief ball occlusions.
    """
    n = len(obs)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return obs.copy()
    if len(valid_idx) == 1 or n == 1:
        return np.full(n, float(obs[valid_idx[0]]), dtype=np.float64)

    F_mat = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    q = float(accel_std**2)
    Q_mat = q * np.array(
        [[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]],
        dtype=np.float64,
    )
    H_vec = np.array([[1.0, 0.0]], dtype=np.float64)

    x_pred = np.zeros((n, 2), dtype=np.float64)
    P_pred = np.zeros((n, 2, 2), dtype=np.float64)
    x_filt = np.zeros((n, 2), dtype=np.float64)
    P_filt = np.zeros((n, 2, 2), dtype=np.float64)

    x_cur = np.array([float(obs[valid_idx[0]]), 0.0], dtype=np.float64)
    P_cur = np.diag([max(25.0, float(obs_var[valid_idx[0]])), (4.0 * accel_std) ** 2])

    for k in range(n):
        if k > 0:
            x_cur = F_mat @ x_cur
            P_cur = F_mat @ P_cur @ F_mat.T + Q_mat
        x_pred[k] = x_cur
        P_pred[k] = P_cur

        if valid_mask[k]:
            R_val = max(9.0, float(obs_var[k]))
            y_innov = float(obs[k]) - float(x_cur[0])
            S_val = float(P_cur[0, 0]) + R_val
            K_gain = P_cur[:, 0] / max(1e-6, S_val)
            x_cur = x_cur + K_gain * y_innov
            P_cur = (np.eye(2) - np.outer(K_gain, H_vec)) @ P_cur

        x_filt[k] = x_cur
        P_filt[k] = P_cur

    x_smooth = x_filt.copy()
    for k in range(n - 2, -1, -1):
        try:
            C_gain = P_filt[k] @ F_mat.T @ np.linalg.pinv(P_pred[k + 1])
            x_smooth[k] = x_filt[k] + C_gain @ (x_smooth[k + 1] - x_pred[k + 1])
        except np.linalg.LinAlgError:
            pass

    return x_smooth[:, 0]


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


def _valid_joint_mask(
    person_xy: np.ndarray,
    person_conf: Optional[np.ndarray],
    crop_w: int,
    crop_h: int,
    min_conf: float = 0.30,
) -> np.ndarray:
    """Return boolean mask of confident joints strictly inside the crop (rejecting out-of-frame hallucinations)."""
    in_bounds = (
        (person_xy[:, 0] > 2.0)
        & (person_xy[:, 0] < float(crop_w - 2))
        & (person_xy[:, 1] > 2.0)
        & (person_xy[:, 1] < float(crop_h - 2))
    )
    if person_conf is not None and len(person_conf) == len(person_xy):
        return in_bounds & (person_conf >= min_conf)
    return in_bounds


def _compute_single_crop_pose_features(
    kpts_xy: np.ndarray,
    kpts_conf: Optional[np.ndarray],
    crop_w: int,
    crop_h: int,
    base_row: np.ndarray,
    crop_hint: Optional[Tuple[float, float, float, float, float, float]] = None,
) -> np.ndarray:
    """
    Confidence-gated (`conf >= 0.30`) & Role-aligned skeletal contact features inside `ball_box`:
      - Uses actual in-crop ball coordinates `(ball_rx, ball_ry)` instead of a static guess.
      - Aligns detected skeletons to tracked `(off_rx, off_ry)` & `(def_rx, def_ry)` so Offense and
        Defense roles stay consistent with the multi-frame player tracker.
      - Never overwrites lower-body / torso features when joints are outside crop or low-confidence.
    """
    out_row = base_row.copy()
    if kpts_xy.ndim != 3 or kpts_xy.shape[0] < 2 or kpts_xy.shape[1] < 17:
        return out_row

    norm_s = float(max(32, crop_h))
    if crop_hint is not None:
        ball_rx, ball_ry, off_rx, off_ry, def_rx, def_ry = crop_hint
    else:
        ball_rx, ball_ry, off_rx, off_ry, def_rx, def_ry = 0.50, 0.45, -1.0, -1.0, -1.0, -1.0

    ball_xy = np.array(
        [np.clip(ball_rx, 0.05, 0.95) * crop_w, np.clip(ball_ry, 0.05, 0.95) * crop_h],
        dtype=np.float64,
    )

    candidates: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for p_i in range(kpts_xy.shape[0]):
        p_xy = kpts_xy[p_i]
        p_cf = kpts_conf[p_i] if (kpts_conf is not None and p_i < len(kpts_conf)) else None
        vmask = _valid_joint_mask(p_xy, p_cf, crop_w, crop_h, min_conf=0.30)
        if int(vmask.sum()) < 3:
            continue
        upper_idx = [5, 6, 7, 8, 9, 10]
        upper_valid = [j for j in upper_idx if vmask[j]]
        ref_pts = p_xy[upper_valid] if upper_valid else p_xy[vmask]
        center_xy = p_xy[vmask].mean(axis=0)
        d_ball = float(np.linalg.norm(ref_pts - ball_xy[None, :], axis=-1).min())
        candidates.append((p_i, p_xy, vmask, center_xy, d_ball))

    if len(candidates) < 2:
        return out_row

    # Role-aligned bipartite matching between detected skeletons and tracked (Offense, Defense) anchors
    has_role_hints = (off_rx >= 0.0 and def_rx >= 0.0) and (
        np.hypot(off_rx - def_rx, off_ry - def_ry) > 0.04
    )
    if has_role_hints:
        off_target = np.array([off_rx * crop_w, off_ry * crop_h], dtype=np.float64)
        def_target = np.array([def_rx * crop_w, def_ry * crop_h], dtype=np.float64)
        best_pair: Optional[Tuple[int, int]] = None
        best_cost = float("inf")
        for i_idx in range(len(candidates)):
            for j_idx in range(len(candidates)):
                if i_idx == j_idx:
                    continue
                c_off = float(np.linalg.norm(candidates[i_idx][3] - off_target)) + 0.35 * candidates[i_idx][4]
                c_def = float(np.linalg.norm(candidates[j_idx][3] - def_target))
                if c_off + c_def < best_cost:
                    best_cost = c_off + c_def
                    best_pair = (i_idx, j_idx)
        assert best_pair is not None
        off_cand = candidates[best_pair[0]]
        def_cand = candidates[best_pair[1]]
    else:
        candidates.sort(key=lambda item: item[4])
        off_cand = candidates[0]
        def_cand = candidates[1]

    _, p_off, v_off, _, _ = off_cand
    _, p_def, v_def, _, _ = def_cand

    # [10] Defender wrist/forearm distance to offensive shooting arm/wrist/shoulder
    def_reach_idx = [j for j in (9, 10, 7, 8) if v_def[j]]
    off_arm_idx = [j for j in (9, 10, 7, 8, 5, 6) if v_off[j]]
    if def_reach_idx and off_arm_idx:
        pw_d = np.linalg.norm(p_def[def_reach_idx][:, None, :] - p_off[off_arm_idx][None, :, :], axis=-1).min() / norm_s
        out_row[10] = float(np.clip(pw_d, 0.0, 2.0))

    # [11] Defender wrist distance to actual ball center (distinguishes clean hand-on-ball block vs arm hack!)
    def_wrist_idx = [j for j in (9, 10) if v_def[j]]
    if def_wrist_idx:
        wb_d = np.linalg.norm(p_def[def_wrist_idx] - ball_xy[None, :], axis=-1).min() / norm_s
        out_row[11] = float(np.clip(wb_d, 0.0, 2.0))

    # [12] Torso / cylinder penetration between confident shoulder-hip centroids
    off_torso_idx = [j for j in (5, 6, 11, 12) if v_off[j]]
    def_torso_idx = [j for j in (5, 6, 11, 12) if v_def[j]]
    if len(off_torso_idx) >= 2 and len(def_torso_idx) >= 2:
        t_dist = float(np.linalg.norm(p_off[off_torso_idx].mean(axis=0) - p_def[def_torso_idx].mean(axis=0)) / norm_s)
        out_row[12] = float(np.clip(1.0 - 1.6 * t_dist, 0.0, 1.0))

    # [13] Defender verticality cosine (1.0 = legal 90-degree vertical cylinder; low = forward lean / reach)
    def_hips = [j for j in (11, 12) if v_def[j]]
    def_shld = [j for j in (5, 6) if v_def[j]]
    if def_hips and def_shld:
        axis_v = p_def[def_shld].mean(axis=0) - p_def[def_hips].mean(axis=0)
        anorm = float(np.linalg.norm(axis_v))
        if anorm > 4.0:
            torso_vert = float(np.clip(-axis_v[1] / anorm, 0.0, 1.0))
            # Also penalize forward arm lean when defender wrists reach laterally past shoulders
            if def_wrist_idx:
                arm_v = p_def[def_wrist_idx].mean(axis=0) - p_def[def_shld].mean(axis=0)
                arm_norm = float(np.linalg.norm(arm_v))
                if arm_norm > 4.0:
                    arm_vert = float(np.clip(-arm_v[1] / arm_norm, 0.0, 1.0))
                    torso_vert = 0.65 * torso_vert + 0.35 * arm_vert
            out_row[13] = torso_vert

    # [14] Offensive elbow / off-arm push-off extension into defender torso
    off_push_idx = [j for j in (7, 8, 9, 10) if v_off[j]]
    if off_push_idx and len(def_torso_idx) >= 1:
        def_chest = p_def[def_torso_idx].mean(axis=0)
        ed_dist = np.linalg.norm(p_off[off_push_idx] - def_chest[None, :], axis=-1).min() / norm_s
        ext_bonus = 0.0
        for s_j, e_j, w_j in ((5, 7, 9), (6, 8, 10)):
            if v_off[s_j] and v_off[e_j] and v_off[w_j]:
                v_a = p_off[s_j] - p_off[e_j]
                v_b = p_off[w_j] - p_off[e_j]
                denom = max(1e-4, float(np.linalg.norm(v_a) * np.linalg.norm(v_b)))
                cos_ang = float(np.clip(np.dot(v_a, v_b) / denom, -1.0, 1.0))
                # Straighter extended arm (angle -> 180 deg => cos_ang -> -1) increases push-off cue
                ext_bonus = max(ext_bonus, 0.5 * (1.0 - cos_ang))
        out_row[14] = float(np.clip((1.0 - 2.0 * ed_dist) * (0.65 + 0.35 * ext_bonus), 0.0, 1.0))

    # [15] Lower-body / landing-zone intrusion (ONLY updated when confident knees/ankles are visible!)
    off_low_idx = [j for j in (13, 14, 15, 16) if v_off[j]]
    def_low_idx = [j for j in (13, 14, 15, 16) if v_def[j]]
    if off_low_idx and def_low_idx:
        adist = np.linalg.norm(p_off[off_low_idx][:, None, :] - p_def[def_low_idx][None, :, :], axis=-1).min() / norm_s
        out_row[15] = float(np.clip(1.0 - 2.2 * adist, 0.0, 1.0))

    return out_row


class BallCentricTracker:
    """
    Pure Single Ball-Box Tracker (`Basketball-YOLO11s` + Kalman Occlusion Bridge + Unclipped Role MOT):
      - Renders ONLY ONE smooth bounding box around the basketball (`ball_box`) — zero player boxes!
      - Internally uses `Basketball-YOLO11s` semantic classes (`player-in-possession`, `jump-shot`,
        `layup-dunk`, `player-shot-block`, `referee`, `rim`), Kalman smoothing, and ByteTrack-style
        unclipped player tracklets so Offense/Defense velocities & skeletal pose features never swap.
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

    def release_memory(self) -> None:
        """Unload detector & pose weights and return GPU VRAM / host RAM before Stage 3 training."""
        self._yolo = None
        self._pose_yolo = None
        self._load_attempted = False
        self._pose_attempted = False
        release_gpu_memory()

    def _use_cuda_fp16(self) -> bool:
        return bool(self.profile.amp_fp16 and self.profile.device.startswith("cuda") and torch.cuda.is_available())

    def _ensure_yolo(self) -> Any:
        if self._load_attempted:
            return self._yolo
        self._load_attempted = True

        try:
            from ultralytics import YOLO
            from ultralytics.nn.autobackend import AutoBackend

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

            if not Path(chosen_path).exists():
                if not self.allow_hf_download:
                    raise FileNotFoundError(f"YOLO weights not cached locally: {chosen_path}")
                tmp_yolo = YOLO(chosen_path)
                chosen_path = str(getattr(tmp_yolo, "ckpt_path", chosen_path))
                del tmp_yolo

            self._yolo = AutoBackend(
                chosen_path,
                device=torch.device(self.profile.device),
                fp16=self._use_cuda_fp16(),
                fuse=True,
                verbose=False,
            )
            self._yolo.eval()
            names_map = getattr(self._yolo, "names", {}) or {}
            names_vals = {str(v).lower() for v in names_map.values()}
            self._is_bball_yolo = ("ball_vis_full" in names_vals) or ("player-in-possession" in names_vals)
            logger.info(
                "Loaded ball detector %s on %s (basketball_specialized=%s, fp16=%s, batch=%d)",
                Path(chosen_path).name,
                self.profile.device,
                self._is_bball_yolo,
                bool(getattr(self._yolo, "fp16", False)),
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
            from ultralytics.nn.autobackend import AutoBackend

            pose_path = self.profile.resolve_pose_weights()
            if not Path(pose_path).exists():
                if not self.allow_hf_download:
                    self._pose_yolo = None
                    return None
                tmp_pose = YOLO(pose_path)
                pose_path = str(getattr(tmp_pose, "ckpt_path", pose_path))
                del tmp_pose

            self._pose_yolo = AutoBackend(
                pose_path,
                device=torch.device(self.profile.device),
                fp16=self._use_cuda_fp16(),
                fuse=True,
                verbose=False,
            )
            self._pose_yolo.eval()
        except Exception as exc:
            logger.debug("Optional YOLOv11-Pose unavailable (%s).", exc)
            self._pose_yolo = None
        return self._pose_yolo

    def _parse_single_frame_yolo_result(
        self,
        res: Any,
        frame_bgr: np.ndarray,
        orig_w: int,
        orig_h: int,
    ) -> FrameDetections:
        """
        Parse one frame's YOLO output into compact `(players, balls, rims)` tuples:
          - Explicitly suppresses `referee (10)` overlaps so officials never enter contact physics.
          - Preserves `Basketball-YOLO11s` semantic Offense (`6,7,8`) and Defense (`9`) role cues.
        """
        h_in, w_in = frame_bgr.shape[:2]
        sx = orig_w / max(1.0, float(w_in))
        sy = orig_h / max(1.0, float(h_in))

        raw_players: List[Tuple[float, float, float, float, float, int]] = []
        referees: List[Tuple[float, float, float, float, float]] = []
        balls: List[BallTuple] = []
        rims: List[RimTuple] = []

        xyxy: Optional[np.ndarray] = None
        confs: Optional[np.ndarray] = None
        clss: Optional[np.ndarray] = None
        if isinstance(res, torch.Tensor):
            if res.numel() > 0:
                det_np = res.detach().cpu().numpy()
                xyxy = det_np[:, :4]
                confs = det_np[:, 4]
                clss = det_np[:, 5].astype(int)
        elif res is not None and getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
            boxes = res.boxes
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            clss = boxes.cls.detach().cpu().numpy().astype(int)

        if xyxy is not None and confs is not None and clss is not None:
            for (bx1, by1, bx2, by2), cf, cid in zip(xyxy, confs, clss):
                x1 = float(np.clip(bx1, 0.0, w_in) * sx)
                y1 = float(np.clip(by1, 0.0, h_in) * sy)
                x2 = float(np.clip(bx2, 0.0, w_in) * sx)
                y2 = float(np.clip(by2, 0.0, h_in) * sy)
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                cf_f = float(cf)

                if self._is_bball_yolo:
                    if cid == BBALL_REFEREE_CLASS_ID:
                        if cf_f >= 0.24:
                            referees.append((x1, y1, x2, y2, cf_f))
                        continue
                    if cid == BBALL_RIM_CLASS_ID:
                        if cf_f >= 0.28:
                            rims.append((0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * max(bw, bh), cf_f))
                        continue
                    if cid in BBALL_BALL_CLASS_IDS and cf_f >= 0.13:
                        if 0.006 * orig_h <= max(bw, bh) <= 0.15 * orig_h and 0.42 <= (bw / bh) <= 2.25:
                            eff_cf = cf_f * (1.12 if cid in (1, 3) else 0.95)
                            balls.append((x1, y1, x2, y2, min(0.99, eff_cf)))
                    elif cid in BBALL_PLAYER_CLASS_IDS and cf_f >= 0.22:
                        if 0.08 * orig_h <= bh <= 0.80 * orig_h and y2 >= 0.20 * orig_h:
                            raw_players.append((x1, y1, x2, y2, cf_f, int(cid)))
                else:
                    if cid == COCO_PERSON_CLASS_ID and cf_f >= 0.26:
                        if 0.08 * orig_h <= bh <= 0.78 * orig_h and y2 >= 0.22 * orig_h:
                            raw_players.append((x1, y1, x2, y2, cf_f, -1))
                    elif cid == COCO_SPORTS_BALL_CLASS_ID and cf_f >= 0.15:
                        if 0.008 * orig_h <= max(bw, bh) <= 0.13 * orig_h and 0.48 <= (bw / bh) <= 2.00:
                            balls.append((x1, y1, x2, y2, cf_f))

        # Suppress player boxes that actually belong to a detected referee (fixes secondary-logit leak!)
        players_by_box: List[PlayerTuple] = []
        for x1, y1, x2, y2, cf_f, cid in raw_players:
            pbox = (x1, y1, x2, y2)
            is_ref = False
            for rx1, ry1, rx2, ry2, rcf in referees:
                if _box_iou(pbox, (rx1, ry1, rx2, ry2)) >= 0.42:
                    if cid not in BBALL_OFFENSE_ACTION_CLASS_IDS and cf_f <= rcf + 0.12:
                        is_ref = True
                        break
            if is_ref:
                continue

            # Distinguish active shooting/driving/shot-blocking (classes 7=jump-shot, 8=layup-dunk, 9=shot-block)
            # from generic mid-court ball possession (class 6)
            if cid in (7, 8):
                off_cue = min(1.0, cf_f * 1.18)
            elif cid in BBALL_OFFENSE_ACTION_CLASS_IDS:
                off_cue = cf_f * 0.68
            else:
                off_cue = 0.0
            def_cue = min(1.0, cf_f * 1.18) if cid in BBALL_DEFENSE_BLOCK_CLASS_IDS else 0.0
            players_by_box.append((x1, y1, x2, y2, cf_f, off_cue, def_cue))

        # Deduplicate multi-label detections on the SAME player (e.g., class 5 `player` + class 6 `player-in-possession`),
        # merging semantic `off_cue` / `def_cue` onto one unified player box!
        players_by_box.sort(key=lambda p: p[4], reverse=True)
        merged_players: List[PlayerTuple] = []
        for cand in players_by_box:
            c_box = cand[:4]
            matched_idx = -1
            for m_i, existing in enumerate(merged_players):
                if _box_iou(c_box, existing[:4]) >= 0.58:
                    matched_idx = m_i
                    break
            if matched_idx < 0:
                merged_players.append(cand)
            else:
                ex = merged_players[matched_idx]
                merged_players[matched_idx] = (
                    ex[0],
                    ex[1],
                    ex[2],
                    ex[3],
                    max(ex[4], cand[4]),
                    max(ex[5], cand[5]),
                    max(ex[6], cand[6]),
                )

        # Synthetic canvas fallback ONLY when zero neural detections occurred (e.g. unit-test synthetic clips)
        if not balls and not merged_players:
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
                    merged_players.append((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy, 0.60, 0.0, 0.0))

        return merged_players, balls, rims

    def detect_super_batch_clips(
        self,
        decoded_clips: Sequence[DecodedClipScan],
    ) -> List[List[FrameDetections]]:
        """
        Direct GPU `AutoBackend` + `nms.non_max_suppression` super-batcher:
          - Transfers compact `uint8` BGR frames directly to GPU, converts BGR->RGB + `/255.0` FP16/FP32
            in GPU VRAM, and bypasses single-threaded Ultralytics CPU `LetterBox` & `Results` overhead.
        """
        yolo = self._ensure_yolo()
        per_clip_dets: List[List[Any]] = [[None] * len(dc.sampled_frames_bgr) for dc in decoded_clips]

        if yolo is None:
            for c_i, dc in enumerate(decoded_clips):
                for f_i, frm in enumerate(dc.sampled_frames_bgr):
                    per_clip_dets[c_i][f_i] = self._parse_single_frame_yolo_result(None, frm, dc.orig_w, dc.orig_h)
            return per_clip_dets

        from ultralytics.utils import nms

        target_classes = (
            list(
                BBALL_BALL_CLASS_IDS
                + BBALL_PLAYER_CLASS_IDS
                + (BBALL_REFEREE_CLASS_ID, BBALL_RIM_CLASS_ID)
            )
            if self._is_bball_yolo
            else [COCO_PERSON_CLASS_ID, COCO_SPORTS_BALL_CLASS_ID]
        )
        conf_th = 0.13 if self._is_bball_yolo else 0.15
        dev_obj = torch.device(self.profile.device)
        is_cuda = self.profile.device.startswith("cuda") and torch.cuda.is_available()
        actual_fp16 = bool(getattr(yolo, "fp16", False))

        buckets: Dict[Tuple[int, int], List[Tuple[int, int, np.ndarray]]] = defaultdict(list)
        for c_i, dc in enumerate(decoded_clips):
            for f_i, frm in enumerate(dc.sampled_frames_bgr):
                buckets[(frm.shape[0], frm.shape[1])].append((c_i, f_i, frm))

        with torch.no_grad():
            for (h_in, w_in), items in buckets.items():
                pad_h = (32 - (h_in % 32)) % 32
                pad_w = (32 - (w_in % 32)) % 32
                idx = 0
                total = len(items)
                while idx < total:
                    bsize = min(self._active_yolo_batch, total - idx)
                    sub_items = items[idx : idx + bsize]
                    sub_frames = [it[2] for it in sub_items]
                    try:
                        arr_u8 = np.stack(sub_frames, axis=0)
                        im = torch.from_numpy(arr_u8).to(device=dev_obj, non_blocking=is_cuda)
                        im = im.permute(0, 3, 1, 2).flip(1).contiguous()
                        if pad_h > 0 or pad_w > 0:
                            im = torch.nn.functional.pad(im, (0, pad_w, 0, pad_h), value=114)
                        im = im.half() if actual_fp16 else im.float()
                        im.div_(255.0)

                        raw_preds = yolo(im)
                        nms_input = (
                            (raw_preds[0] if isinstance(raw_preds, (list, tuple)) else raw_preds).cpu()
                            if self.profile.device == "mps"
                            else raw_preds
                        )
                        preds = nms.non_max_suppression(
                            nms_input,
                            conf_thres=conf_th,
                            iou_thres=0.52,
                            classes=target_classes,
                            max_det=40,
                            max_time_img=0.50,
                        )
                        for (c_i, f_i, frm), det_t in zip(sub_items, preds):
                            dc = decoded_clips[c_i]
                            per_clip_dets[c_i][f_i] = self._parse_single_frame_yolo_result(
                                det_t, frm, dc.orig_w, dc.orig_h
                            )
                        del arr_u8, im, raw_preds, preds
                        idx += bsize
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and self._active_yolo_batch > 4:
                            self._active_yolo_batch = max(4, self._active_yolo_batch // 2)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            logger.warning("CUDA OOM -> backed off YOLO batch to %d", self._active_yolo_batch)
                        else:
                            raise

        return per_clip_dets

    def build_tracking_from_decoded(
        self,
        decoded: DecodedClipScan,
        all_detections: Sequence[Any],
        ball_box_scale: Optional[float] = None,
    ) -> VideoTrackingResult:
        """
        1. Solves smooth ball trajectory via RTS Kalman Smoother + Hampel spike rejection +
           on-ball possession/shot occlusion bridging (never snapping to dead-center when arms hide the ball).
        2. Tracks unclipped players via ByteTrack-style multi-frame association so Offense & Defense
           velocities and roles stay consistent across frames (zero mid-play identity swap).
        3. Exposes ONLY the single clean `ball_box` on `FrameBallTrack`.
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

        # Normalize legacy 2-tuple detections if passed by external callers
        norm_dets: List[FrameDetections] = []
        for d_item in all_detections:
            if len(d_item) == 3:
                norm_dets.append(d_item)
            else:
                b_raw, balls_raw = d_item
                p_typed = [
                    (b[0], b[1], b[2], b[3], 0.60, 0.0, 0.0) if len(b) == 4 else b
                    for b in b_raw
                ]
                norm_dets.append((p_typed, balls_raw, []))

        cut_positions: List[int] = [0]
        if sampled_hists:
            for i in range(1, len(sampled_hists)):
                corr = float(cv2.compareHist(sampled_hists[i - 1], sampled_hists[i], cv2.HISTCMP_CORREL))
                if corr < 0.54:
                    cut_positions.append(i)
        elif len(sampled_frames_bgr) >= 2:
            # GPU-accelerated 512-bin 3D color histogram Pearson correlation for shot-cut detection
            dev = self.profile.device if self.profile.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
            with torch.no_grad():
                sub_arr = np.stack([f[::4, ::4] for f in sampled_frames_bgr], axis=0)
                t_bgr = torch.from_numpy(sub_arr).to(device=dev, dtype=torch.long)
                bins = ((t_bgr[..., 0] >> 5) << 6) | ((t_bgr[..., 1] >> 5) << 3) | (t_bgr[..., 2] >> 5)
                flat_bins = bins.reshape(bins.shape[0], -1)
                hists = torch.zeros((bins.shape[0], 512), dtype=torch.float32, device=dev)
                hists.scatter_add_(1, flat_bins, torch.ones_like(flat_bins, dtype=torch.float32))
                centered = hists - hists.mean(dim=1, keepdim=True)
                norms = torch.clamp(torch.linalg.norm(centered, dim=1, keepdim=True), min=1e-6)
                normed = centered / norms
                corrs = (normed[:-1] * normed[1:]).sum(dim=1).cpu().numpy()
                for i, c_val in enumerate(corrs, start=1):
                    if float(c_val) < 0.54:
                        cut_positions.append(i)
                del t_bgr, bins, flat_bins, hists, centered, normed

        # Coalesce 4-10 frame broadcast wipe/stinger flashes (< ~0.32s apart) into a single clean angle cut
        if len(cut_positions) > 2:
            min_cut_gap = max(2, int(round(0.32 * (fps / max(1, scan_stride)))))
            merged_cuts: List[int] = [0]
            for cp in cut_positions[1:]:
                if len(merged_cuts) > 1 and (cp - merged_cuts[-1]) <= min_cut_gap:
                    merged_cuts[-1] = cp
                elif cp > merged_cuts[-1]:
                    merged_cuts.append(cp)
            cut_positions = merged_cuts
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

        min_p_h = max(12.0, 0.035 * float(orig_h))
        body_heights = [(p[3] - p[1]) for players, _, _ in norm_dets for p in players if (p[3] - p[1]) > min_p_h]
        median_bh = float(np.median(body_heights)) if body_heights else float(0.26 * orig_h)
        eff_scale = self.ball_box_scale if ball_box_scale is None else float(np.clip(ball_box_scale, 0.60, 1.60))
        min_dim = min(orig_w, orig_h)

        dt_sec = max(1.0 / fps, scan_stride / fps)
        n_samp = len(sampled_indices)
        samp_box_side = np.zeros(n_samp, dtype=np.float64)
        samp_shot_bh = np.full(n_samp, median_bh, dtype=np.float64)
        for s_pos, e_pos in shot_sample_ranges:
            shot_bhs = [
                (p[3] - p[1])
                for k_s in range(s_pos, e_pos + 1)
                for p in norm_dets[k_s][0]
                if (p[3] - p[1]) > min_p_h
            ]
            if len(shot_bhs) >= 3:
                shot_bh = 0.78 * float(np.median(shot_bhs)) + 0.22 * median_bh
            else:
                shot_bh = median_bh
            shot_side = float(
                np.clip(
                    1.75 * shot_bh * eff_scale,
                    0.24 * min_dim,
                    0.56 * min_dim,
                )
            )
            samp_box_side[s_pos : e_pos + 1] = shot_side
            samp_shot_bh[s_pos : e_pos + 1] = shot_bh

        ball_box_side = int(
            round(
                float(np.median(samp_box_side))
                if n_samp > 0
                else np.clip(1.75 * median_bh * eff_scale, 0.24 * min_dim, 0.56 * min_dim)
            )
        )
        samp_bx = np.full(n_samp, 0.50 * orig_w, dtype=np.float64)
        samp_by = np.full(n_samp, 0.48 * orig_h, dtype=np.float64)
        samp_rad = np.full(n_samp, max(9.0, 0.065 * median_bh), dtype=np.float64)
        samp_conf = np.zeros(n_samp, dtype=np.float64)
        samp_src: List[str] = ["ball_interp"] * n_samp
        shot_has_ball = np.zeros(n_samp, dtype=np.float64)
        direct_ball_hits = 0
        possession_bridge_hits = 0

        # Stage A: Solve ball trajectory per shot via Hampel spike gate + Possession Bridge + RTS Kalman Smoother
        for s_pos, e_pos in shot_sample_ranges:
            seg_len = e_pos - s_pos + 1
            obs_x = np.zeros(seg_len, dtype=np.float64)
            obs_y = np.zeros(seg_len, dtype=np.float64)
            obs_r = np.full(seg_len, max(9.0, 0.065 * median_bh), dtype=np.float64)
            obs_cf = np.zeros(seg_len, dtype=np.float64)
            obs_var = np.full(seg_len, 1e6, dtype=np.float64)
            valid_ball = np.zeros(seg_len, dtype=bool)
            obs_kind = ["none"] * seg_len

            prev_xy: Optional[Tuple[float, float]] = None
            for k in range(s_pos, e_pos + 1):
                loc = k - s_pos
                _, balls_k, _ = norm_dets[k]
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
                    obs_x[loc] = bcx
                    obs_y[loc] = bcy
                    obs_r[loc] = max(8.0, 0.5 * max(best_b[2] - best_b[0], best_b[3] - best_b[1]))
                    obs_cf[loc] = float(best_b[4])
                    obs_var[loc] = (0.08 * median_bh / max(0.25, float(best_b[4]))) ** 2
                    valid_ball[loc] = True
                    obs_kind[loc] = "bball_yolo"
                    prev_xy = (bcx, bcy)
                    direct_ball_hits += 1

            # 5-point median spike rejection on direct ball hits
            hit_locs = np.flatnonzero(valid_ball)
            if len(hit_locs) >= 4:
                max_spike = max(0.14 * orig_w, 1.35 * median_bh)
                drop_locs: List[int] = []
                for idx_a in range(len(hit_locs)):
                    lo = max(0, idx_a - 2)
                    hi = min(len(hit_locs), idx_a + 3)
                    win_locs = hit_locs[lo:hi]
                    med_x = float(np.median(obs_x[win_locs]))
                    med_y = float(np.median(obs_y[win_locs]))
                    loc_cur = int(hit_locs[idx_a])
                    if np.hypot(obs_x[loc_cur] - med_x, obs_y[loc_cur] - med_y) > max_spike:
                        drop_locs.append(loc_cur)
                if len(hit_locs) - len(drop_locs) >= 2:
                    for dl in drop_locs:
                        valid_ball[dl] = False
                        obs_kind[dl] = "none"

            # Occlusion Bridge: when ball is hidden by arms/bodies for >= 3 sampled frames (or whole close-up shot),
            # bridge using high-confidence `player-in-possession / jump-shot / layup-dunk` upper-gather region!
            surviving_locs = np.flatnonzero(valid_ball)
            for loc in range(seg_len):
                if valid_ball[loc]:
                    continue
                if len(surviving_locs) > 0:
                    nearest_dist = int(np.min(np.abs(surviving_locs - loc)))
                    if nearest_dist < 3:
                        continue  # Short 1-2 frame gaps are handled cleanly by Kalman velocity prediction
                players_k, _, rims_k = norm_dets[s_pos + loc]
                best_act: Optional[PlayerTuple] = None
                best_act_sc = 0.28
                ref_x = float(obs_x[surviving_locs[np.argmin(np.abs(surviving_locs - loc))]]) if len(surviving_locs) > 0 else None
                ref_y = float(obs_y[surviving_locs[np.argmin(np.abs(surviving_locs - loc))]]) if len(surviving_locs) > 0 else None

                for p in players_k:
                    off_c = p[5]
                    if off_c < 0.28:
                        continue
                    px = 0.5 * (p[0] + p[2])
                    py = p[1] + 0.28 * (p[3] - p[1])  # Upper chest / shooting gather zone
                    prox_pen = 0.0
                    if ref_x is not None and ref_y is not None:
                        d_ref = float(np.hypot(px - ref_x, py - ref_y))
                        if d_ref > 2.6 * median_bh:
                            continue
                        prox_pen = 0.15 * (d_ref / max(40.0, median_bh))
                    sc = off_c - prox_pen
                    if sc > best_act_sc:
                        best_act_sc = sc
                        best_act = p

                if best_act is not None:
                    obs_x[loc] = float(np.clip(0.5 * (best_act[0] + best_act[2]), 0.04 * orig_w, 0.96 * orig_w))
                    obs_y[loc] = float(np.clip(best_act[1] + 0.28 * (best_act[3] - best_act[1]), 0.04 * orig_h, 0.92 * orig_h))
                    obs_cf[loc] = float(0.55 * best_act[5])
                    obs_var[loc] = (0.35 * median_bh) ** 2  # Higher uncertainty than direct ball detection
                    valid_ball[loc] = True
                    obs_kind[loc] = "possession_bridge"
                    possession_bridge_hits += 1
                elif len(surviving_locs) == 0 and rims_k:
                    # Last-resort anchor for ultra-tight rim/layup angle when ball is blurred
                    rm = max(rims_k, key=lambda r: r[3])
                    obs_x[loc] = float(np.clip(rm[0], 0.05 * orig_w, 0.95 * orig_w))
                    obs_y[loc] = float(np.clip(rm[1] + 0.35 * median_bh, 0.05 * orig_h, 0.92 * orig_h))
                    obs_cf[loc] = 0.25
                    obs_var[loc] = (0.55 * median_bh) ** 2
                    valid_ball[loc] = True
                    obs_kind[loc] = "possession_bridge"

            if np.any(valid_ball):
                accel_px = max(120.0, 3.2 * median_bh)
                kx = _kalman_rts_smooth_1d(obs_x, obs_var, valid_ball, dt=dt_sec, accel_std=accel_px)
                ky = _kalman_rts_smooth_1d(obs_y, obs_var, valid_ball, dt=dt_sec, accel_std=accel_px)
                if seg_len >= 3:
                    kx = _zero_phase_smooth(kx, alpha=0.42, passes=1)
                    ky = _zero_phase_smooth(ky, alpha=0.42, passes=1)
                max_samp_step = 0.028 * orig_w * max(1, scan_stride)
                samp_bx[s_pos : e_pos + 1] = np.clip(_clamp_slew_rate(kx, max_step=max_samp_step), 0.02 * orig_w, 0.98 * orig_w)
                samp_by[s_pos : e_pos + 1] = np.clip(_clamp_slew_rate(ky, max_step=max_samp_step), 0.02 * orig_h, 0.96 * orig_h)

                direct_cnt = sum(1 for kd in obs_kind if kd == "bball_yolo")
                bridge_cnt = sum(1 for kd in obs_kind if kd == "possession_bridge")
                eff_density = (direct_cnt + 0.65 * bridge_cnt) / float(max(1, seg_len))
                shot_has_ball[s_pos : e_pos + 1] = float(np.clip(0.55 + eff_density, 0.55, 1.0))

                for loc in range(seg_len):
                    k = s_pos + loc
                    if obs_kind[loc] == "bball_yolo":
                        samp_rad[k] = obs_r[loc]
                        samp_conf[k] = obs_cf[loc]
                        samp_src[k] = "bball_yolo"
                    elif obs_kind[loc] == "possession_bridge":
                        samp_conf[k] = obs_cf[loc]
                        samp_src[k] = "possession_bridge"
                    else:
                        samp_conf[k] = 0.25
                        samp_src[k] = "ball_interp"
            else:
                shot_has_ball[s_pos : e_pos + 1] = 0.0

        # Stage B: Unclipped ByteTrack-style Player Tracklets + Hysteresis Offense/Defense Role Solver inside Ball Box
        samp_ball_box = np.zeros((n_samp, 4), dtype=np.float64)
        samp_bodies_cnt = np.zeros(n_samp, dtype=np.int32)
        samp_contact = np.zeros(n_samp, dtype=np.float64)
        samp_phys_col = np.zeros(n_samp, dtype=np.float64)
        samp_closing_pos = np.zeros(n_samp, dtype=np.float64)
        samp_speed_sum = np.zeros(n_samp, dtype=np.float64)
        samp_sem_mult = np.full(n_samp, 0.72, dtype=np.float64)
        samp_kin = np.zeros((n_samp, ROLE_KINEMATIC_DIM), dtype=np.float64)
        samp_crop_hints = np.zeros((n_samp, 6), dtype=np.float64)
        samp_crop_hints[:, 0] = 0.50
        samp_crop_hints[:, 1] = 0.45
        samp_crop_hints[:, 2:] = -1.0

        shot_start_set = {s_pos for s_pos, _ in shot_sample_ranges}
        active_tracks: List[_PlayerTracklet] = []
        next_track_id = 1
        prev_off_id: int = -1
        prev_def_id: int = -1
        prev_patch_gray: Optional[np.ndarray] = None
        last_rim_xy: Optional[Tuple[float, float]] = None

        for s_idx in range(n_samp):
            if s_idx in shot_start_set:
                active_tracks = []
                prev_off_id = -1
                prev_def_id = -1
                prev_patch_gray = None
                last_rim_xy = None

            bx, by = float(samp_bx[s_idx]), float(samp_by[s_idx])
            cur_box_side = float(samp_box_side[s_idx]) if n_samp > 0 else float(ball_box_side)
            cur_shot_bh = float(samp_shot_bh[s_idx]) if n_samp > 0 else float(median_bh)
            bbox_zone = _make_ball_box(bx, by, cur_box_side, orig_w, orig_h)
            samp_ball_box[s_idx] = bbox_zone
            zone_w = max(8.0, bbox_zone[2] - bbox_zone[0])
            zone_h = max(8.0, bbox_zone[3] - bbox_zone[1])
            zone_area = zone_w * zone_h

            samp_crop_hints[s_idx, 0] = float(np.clip((bx - bbox_zone[0]) / zone_w, 0.02, 0.98))
            samp_crop_hints[s_idx, 1] = float(np.clip((by - bbox_zone[1]) / zone_h, 0.02, 0.98))

            # Pixel-level motion energy strictly inside `ball_box`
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

            # Predict existing unclipped player tracklets forward
            for trk in active_tracks:
                trk.age += 1
                dx_pred = trk.vx * dt_sec
                dy_pred = trk.vy * dt_sec
                trk.box = (
                    trk.box[0] + dx_pred,
                    trk.box[1] + dy_pred,
                    trk.box[2] + dx_pred,
                    trk.box[3] + dy_pred,
                )
                trk.cx += dx_pred
                trk.cy += dy_pred

            players_raw, _, rims_raw = norm_dets[s_idx]
            if rims_raw:
                best_rim = max(rims_raw, key=lambda r_item: r_item[3])
                if last_rim_xy is None:
                    last_rim_xy = (float(best_rim[0]), float(best_rim[1]))
                else:
                    last_rim_xy = (
                        0.65 * last_rim_xy[0] + 0.35 * float(best_rim[0]),
                        0.65 * last_rim_xy[1] + 0.35 * float(best_rim[1]),
                    )
            rim_prox = (
                float(np.clip(1.15 - np.hypot(bx - last_rim_xy[0], by - last_rim_xy[1]) / max(80.0, 2.5 * cur_box_side), 0.0, 1.0))
                if last_rim_xy is not None
                else 0.22
            )
            high_dets = [p for p in players_raw if p[4] >= 0.34]
            low_dets = [p for p in players_raw if p[4] < 0.34]

            matched_trk_ids: set[int] = set()

            def _associate_detections(det_list: List[PlayerTuple], max_norm_dist: float) -> List[PlayerTuple]:
                unmatched: List[PlayerTuple] = []
                for det in det_list:
                    dbox = det[:4]
                    dcx, dcy = 0.5 * (det[0] + det[2]), 0.5 * (det[1] + det[3])
                    best_trk: Optional[_PlayerTracklet] = None
                    best_score = -1e9
                    for trk in active_tracks:
                        if trk.track_id in matched_trk_ids:
                            continue
                        iou = _box_iou(dbox, trk.box)
                        ndist = float(np.hypot(dcx - trk.cx, dcy - trk.cy)) / max(40.0, median_bh)
                        if iou < 0.10 and ndist > max_norm_dist:
                            continue
                        score = 2.0 * iou - 0.65 * ndist
                        if score > best_score:
                            best_score = score
                            best_trk = trk

                    if best_trk is not None:
                        raw_vx = (dcx - (best_trk.cx - best_trk.vx * dt_sec)) / max(1e-3, best_trk.age * dt_sec)
                        raw_vy = (dcy - (best_trk.cy - best_trk.vy * dt_sec)) / max(1e-3, best_trk.age * dt_sec)
                        # Clamp implausible teleportation & smooth track velocity
                        max_v = 5.5 * median_bh
                        raw_vx = float(np.clip(raw_vx, -max_v, max_v))
                        raw_vy = float(np.clip(raw_vy, -max_v, max_v))
                        best_trk.vx = 0.55 * raw_vx + 0.45 * best_trk.vx if best_trk.hits >= 2 else raw_vx
                        best_trk.vy = 0.55 * raw_vy + 0.45 * best_trk.vy if best_trk.hits >= 2 else raw_vy
                        best_trk.box = dbox
                        best_trk.cx = dcx
                        best_trk.cy = dcy
                        best_trk.age = 0
                        best_trk.hits += 1
                        best_trk.avg_off_cue = 0.65 * best_trk.avg_off_cue + 0.35 * det[5]
                        best_trk.avg_def_cue = 0.65 * best_trk.avg_def_cue + 0.35 * det[6]
                        ball_prox_now = float(np.clip(1.0 - np.hypot(dcx - bx, (det[1] + 0.32 * (det[3] - det[1])) - by) / max(40.0, 1.4 * median_bh), 0.0, 1.0))
                        best_trk.pre_ball_prox = 0.72 * best_trk.pre_ball_prox + 0.28 * ball_prox_now
                        matched_trk_ids.add(best_trk.track_id)
                    else:
                        unmatched.append(det)
                return unmatched

            unmatched_high = _associate_detections(high_dets, max_norm_dist=1.15)
            _associate_detections(low_dets, max_norm_dist=0.75)

            for det in unmatched_high:
                dcx, dcy = 0.5 * (det[0] + det[2]), 0.5 * (det[1] + det[3])
                ball_prox_init = float(
                    np.clip(1.0 - np.hypot(dcx - bx, (det[1] + 0.32 * (det[3] - det[1])) - by) / max(40.0, 1.4 * median_bh), 0.0, 1.0)
                )
                active_tracks.append(
                    _PlayerTracklet(
                        track_id=next_track_id,
                        box=det[:4],
                        cx=dcx,
                        cy=dcy,
                        vx=0.0,
                        vy=0.0,
                        age=0,
                        hits=1,
                        avg_off_cue=det[5],
                        avg_def_cue=det[6],
                        pre_ball_prox=ball_prox_init,
                    )
                )
                next_track_id += 1

            # Prune stale tracks (> 2 missed frames)
            active_tracks = [t for t in active_tracks if t.age <= 2]

            # Filter tracks interacting inside `ball_box` (evaluating overlap strictly inside `ball_box`,
            # while keeping full unclipped tracklet kinematics for true velocities!)
            in_box_candidates: List[Tuple[_PlayerTracklet, Tuple[float, float, float, float], float]] = []
            for trk in active_tracks:
                if trk.age > 1:
                    continue
                clipped = _clip_box_to_zone(trk.box, bbox_zone)
                if clipped is None:
                    continue
                c_area = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
                if c_area >= 0.045 * zone_area:
                    # Measure ball distance to player's upper-body/hand zone inside the box
                    hand_x = 0.5 * (clipped[0] + clipped[2])
                    hand_y = clipped[1] + 0.35 * (clipped[3] - clipped[1])
                    d_to_ball = float(np.hypot(hand_x - bx, hand_y - by))
                    in_box_candidates.append((trk, clipped, d_to_ball))

            in_box_candidates.sort(key=lambda item: item[2])
            samp_bodies_cnt[s_idx] = len(in_box_candidates)

            norm_s = float(max(32.0, cur_box_side))
            vel_norm_unit = float(max(30.0, cur_shot_bh))

            if len(in_box_candidates) >= 2 and shot_has_ball[s_idx] > 0.0:
                # Consider up to top 3 closest tracks in the ball box and solve (Offense, Defense) assignment
                pool_cands = in_box_candidates[:3]

                def _offense_affinity(item: Tuple[_PlayerTracklet, Tuple[float, float, float, float], float]) -> float:
                    t_cand, _, d_b = item
                    hysteresis = 0.0
                    if t_cand.track_id == prev_off_id:
                        hysteresis += 0.70
                    if t_cand.track_id == prev_def_id:
                        hysteresis -= 0.70
                    return (
                        1.75 * t_cand.avg_off_cue
                        - 1.75 * t_cand.avg_def_cue
                        + 0.85 * t_cand.pre_ball_prox
                        + 0.55 * float(np.clip(1.0 - d_b / norm_s, 0.0, 1.0))
                        + hysteresis
                    )

                best_pair_idx = (0, 1)
                best_pair_margin = -1e9
                for i_c in range(len(pool_cands)):
                    for j_c in range(len(pool_cands)):
                        if i_c == j_c:
                            continue
                        # Combine Offense-vs-Defense role separation with ball-proximity relevance
                        prox_sum = (pool_cands[i_c][2] + pool_cands[j_c][2]) / norm_s
                        margin = (_offense_affinity(pool_cands[i_c]) - _offense_affinity(pool_cands[j_c])) - 0.45 * prox_sum
                        if margin > best_pair_margin:
                            best_pair_margin = margin
                            best_pair_idx = (i_c, j_c)

                t_off, b_off_clip, d_off = pool_cands[best_pair_idx[0]]
                t_def, b_def_clip, d_def = pool_cands[best_pair_idx[1]]
                prev_off_id = t_off.track_id
                prev_def_id = t_def.track_id

                # Record crop-relative centers of Offense & Defense inside `ball_box` for Pose alignment
                off_cx_clip = 0.5 * (b_off_clip[0] + b_off_clip[2])
                off_cy_clip = 0.5 * (b_off_clip[1] + b_off_clip[3])
                def_cx_clip = 0.5 * (b_def_clip[0] + b_def_clip[2])
                def_cy_clip = 0.5 * (b_def_clip[1] + b_def_clip[3])
                samp_crop_hints[s_idx, 2] = float(np.clip((off_cx_clip - bbox_zone[0]) / zone_w, 0.0, 1.0))
                samp_crop_hints[s_idx, 3] = float(np.clip((off_cy_clip - bbox_zone[1]) / zone_h, 0.0, 1.0))
                samp_crop_hints[s_idx, 4] = float(np.clip((def_cx_clip - bbox_zone[0]) / zone_w, 0.0, 1.0))
                samp_crop_hints[s_idx, 5] = float(np.clip((def_cy_clip - bbox_zone[1]) / zone_h, 0.0, 1.0))

                in_box_iou = _box_iou(b_off_clip, b_def_clip)
                full_iou = _box_iou(t_off.box, t_def.box)
                eff_iou = max(in_box_iou, full_iou)

                # Unclipped center separation & true unclipped speeds (body-heights / sec)!
                u_vec = np.array([t_def.cx - t_off.cx, t_def.cy - t_off.cy], dtype=np.float64)
                u_norm_px = float(np.linalg.norm(u_vec))
                sep_norm = float(u_norm_px / norm_s)
                u_hat = (u_vec / u_norm_px) if u_norm_px > 1e-4 else np.array([1.0, 0.0])

                d_off_norm = float(d_off / norm_s)
                d_def_norm = float(d_def / norm_s)

                v1x, v1y = t_off.vx / vel_norm_unit, t_off.vy / vel_norm_unit
                v2x, v2y = t_def.vx / vel_norm_unit, t_def.vy / vel_norm_unit
                sp_off = float(np.clip(np.hypot(v1x, v1y) / 2.8, 0.0, 2.0))
                sp_def = float(np.clip(np.hypot(v2x, v2y) / 2.8, 0.0, 2.0))

                closing_v = float(np.clip(np.dot(np.array([v1x - v2x, v1y - v2y]) / 2.8, u_hat), -1.5, 1.5))
                defender_stationary = float(np.exp(-2.4 * sp_def))
                v1_mag = float(np.hypot(v1x, v1y))
                into_align = float(np.dot(np.array([v1x, v1y]) / v1_mag, u_hat)) if v1_mag > 0.12 else 0.0
                vert_diff = float(np.clip((t_def.box[1] - t_off.box[1]) / vel_norm_unit, -1.0, 1.0))

                samp_kin[s_idx, :10] = [
                    float(np.clip(d_off_norm, 0.0, 2.0)),
                    float(np.clip(d_def_norm, 0.0, 2.0)),
                    eff_iou,
                    float(np.clip(sep_norm, 0.0, 2.0)),
                    sp_off,
                    sp_def,
                    closing_v,
                    defender_stationary,
                    into_align,
                    vert_diff,
                ]
                # Clean fallback initialization for [10..15] (overwritten by confidence-gated YOLOv11-Pose on crops)
                samp_kin[s_idx, 10:16] = [
                    float(np.clip(sep_norm * 0.75, 0.0, 2.0)),
                    float(np.clip(d_def_norm, 0.0, 2.0)),
                    float(np.clip(1.0 - sep_norm, 0.0, 1.0)),
                    float(np.clip(1.0 - 0.35 * sp_def, 0.0, 1.0)),
                    float(np.clip(max(0.0, into_align) * eff_iou, 0.0, 1.0)),
                    float(np.clip(eff_iou * max(0.0, vert_diff + 0.3), 0.0, 1.0)),
                ]

                tightness = float(np.clip(1.12 - 0.88 * sep_norm, 0.0, 1.0))
                ball_prox = float(np.clip(1.12 - 0.72 * (d_off_norm + d_def_norm), 0.0, 1.0))
                closing_boost = float(np.clip(0.18 * max(0.0, closing_v), 0.0, 0.20))
                # Athletic activity gate suppresses stationary post-whistle dead-ball huddles while keeping set-defender charges (sp_off > 0) at 1.0
                activity_gate = float(
                    np.clip(
                        0.38 + 1.15 * max(sp_off, sp_def) + 0.85 * motion_energy + 0.65 * max(t_off.avg_off_cue, t_def.avg_def_cue),
                        0.40,
                        1.0,
                    )
                )
                samp_contact[s_idx] = float(
                    np.clip(
                        (0.36 * tightness + 0.28 * ball_prox + 0.36 * eff_iou + 0.14 * motion_energy + closing_boost)
                        * activity_gate
                        * shot_has_ball[s_idx],
                        0.0,
                        1.0,
                    )
                )
                arm_ball_prox = float(np.clip(1.0 - 0.80 * min(samp_kin[s_idx, 10], samp_kin[s_idx, 11]), 0.0, 1.0))
                samp_phys_col[s_idx] = float(
                    np.clip(
                        0.44 * samp_contact[s_idx] + 0.30 * samp_kin[s_idx, 12] + 0.26 * arm_ball_prox,
                        0.0,
                        1.0,
                    )
                )
                samp_closing_pos[s_idx] = float(max(0.0, closing_v))
                samp_speed_sum[s_idx] = float(sp_off + sp_def)
                sem_act = float(
                    np.clip(
                        0.56 * max(t_off.avg_off_cue, t_def.avg_def_cue)
                        + 0.22 * (t_off.avg_off_cue + t_def.avg_def_cue)
                        + 0.32 * rim_prox,
                        0.0,
                        1.0,
                    )
                )
                samp_sem_mult[s_idx] = float(0.66 + 0.56 * sem_act)
            elif len(in_box_candidates) == 1 and shot_has_ball[s_idx] > 0.0:
                # Heavily occluded / NMS-merged colliding silhouette inside the Ball Box
                t_one, b1_clip, d1 = in_box_candidates[0]
                c_area_frac = ((b1_clip[2] - b1_clip[0]) * (b1_clip[3] - b1_clip[1])) / zone_area
                w_frac = (b1_clip[2] - b1_clip[0]) / norm_s
                samp_kin[s_idx, 0] = float(np.clip(d1 / norm_s, 0.0, 2.0))
                samp_kin[s_idx, 2] = float(np.clip(0.5 * w_frac, 0.0, 0.6))
                samp_contact[s_idx] = float(
                    np.clip(
                        (0.28 * min(1.0, c_area_frac * 2.4) + 0.30 * motion_energy) * shot_has_ball[s_idx],
                        0.0,
                        0.68,
                    )
                )
                samp_phys_col[s_idx] = float(0.75 * samp_contact[s_idx])
                sem_one = float(np.clip(0.60 * max(t_one.avg_off_cue, t_one.avg_def_cue) + 0.32 * rim_prox, 0.0, 1.0))
                samp_sem_mult[s_idx] = float(0.64 + 0.48 * sem_one)
            else:
                samp_contact[s_idx] = float(0.24 * motion_energy * shot_has_ball[s_idx])
                samp_phys_col[s_idx] = float(0.45 * samp_contact[s_idx])

        samp_arr = np.array(sampled_indices, dtype=np.int32)
        smooth_box = samp_ball_box.copy()
        smooth_contact = _zero_phase_smooth(samp_contact, alpha=0.45, passes=1)

        # Compute Impact-Onset Whistle Score with pre-impact closing transient, collision deceleration,
        # Basketball-YOLO11s semantic shooting/blocking boost, and anti-aftermath rebound suppression!
        samp_impact = np.zeros(n_samp, dtype=np.float64)
        for s_pos, e_pos in shot_sample_ranges:
            for k in range(s_pos, e_pos + 1):
                k_prev1 = max(s_pos, k - 1)
                k_prev2 = max(s_pos, k - 2)
                k_next1 = min(e_pos, k + 1)
                pre_close = float(np.max(samp_closing_pos[k_prev2 : k + 1]))
                decel_imp = float(np.clip(samp_speed_sum[k_prev1] - samp_speed_sum[k_next1], 0.0, 1.2))
                onset_rise = float(np.clip(smooth_contact[k] - smooth_contact[k_prev2], 0.0, 0.65))
                raw_imp = (
                    0.58 * samp_phys_col[k]
                    + 0.16 * min(1.0, pre_close)
                    + 0.11 * min(1.0, decel_imp)
                    + 0.22 * onset_rise
                ) * samp_sem_mult[k]
                samp_impact[k] = float(np.clip(raw_imp, 0.0, 1.0))

            # Anti-aftermath decay: suppress secondary rebound/follow-through tangles 0.75s..3.2s after an active impact peak
            seg_imp = samp_impact[s_pos : e_pos + 1].copy()
            if len(seg_imp) >= 4:
                local_max_indices: List[int] = []
                for loc_i in range(1, len(seg_imp) - 1):
                    if seg_imp[loc_i] >= 0.42 and seg_imp[loc_i] >= seg_imp[loc_i - 1] and seg_imp[loc_i] >= seg_imp[loc_i + 1]:
                        local_max_indices.append(s_pos + loc_i)
                for pk_k in local_max_indices:
                    pk_val = float(seg_imp[pk_k - s_pos])
                    for k2 in range(pk_k + 1, e_pos + 1):
                        dt_after = float(sampled_indices[k2] - sampled_indices[pk_k]) / max(1.0, fps)
                        if 0.75 <= dt_after <= 3.20 and float(seg_imp[k2 - s_pos]) <= pk_val * 1.08:
                            samp_impact[k2] *= 0.54
                        elif dt_after > 3.20:
                            break
        smooth_impact = _zero_phase_smooth(samp_impact, alpha=0.52, passes=1)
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
        full_impact = np.interp(full_frames, samp_float, smooth_impact)
        full_bb = np.column_stack([np.interp(full_frames, samp_float, smooth_box[:, c]) for c in range(4)])
        full_kin = np.column_stack([np.interp(full_frames, samp_float, samp_kin[:, c]) for c in range(ROLE_KINEMATIC_DIM)])

        nearest_samp = np.clip(
            np.searchsorted(samp_arr, np.arange(n_full, dtype=np.int32), side="right") - 1,
            0,
            n_samp - 1,
        )

        frame_tracks: List[FrameBallTrack] = []
        frame_crop_hints: List[Tuple[float, float, float, float, float, float]] = []
        for f_i in range(n_full):
            s_ref = int(nearest_samp[f_i])
            ch = samp_crop_hints[s_ref]
            frame_crop_hints.append((float(ch[0]), float(ch[1]), float(ch[2]), float(ch[3]), float(ch[4]), float(ch[5])))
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
                    impact_whistle_score=float(full_impact[f_i]),
                )
            )

        blended_onset = 0.46 * full_contact + 0.54 * full_impact
        whistle_priors_full = np.array(
            [
                compute_live_broadcast_whistle_prior(fi, n_full, fps, shot_boundaries, for_whistle_selection=True)
                for fi in range(n_full)
            ],
            dtype=np.float64,
        )
        view_priors_full = np.array(
            [
                compute_live_broadcast_whistle_prior(fi, n_full, fps, shot_boundaries, for_whistle_selection=False)
                for fi in range(n_full)
            ],
            dtype=np.float64,
        )

        shot_peaks: List[Tuple[int, float]] = []
        for f_s, f_e in shot_boundaries:
            f_e_clamped = min(n_full - 1, f_e)
            if (f_e_clamped - f_s) < max(6, int(0.35 * fps)):
                continue
            seg = blended_onset[f_s : f_e_clamped + 1] * view_priors_full[f_s : f_e_clamped + 1]
            pk_f = f_s + int(np.argmax(seg))
            shot_peaks.append((pk_f, float(seg[pk_f - f_s])))
        shot_peaks.sort(key=lambda item: item[1], reverse=True)

        active_lo = max(decoded.start_frame, int(0.03 * n_full))
        active_hi = max(active_lo + 1, min(n_full, int(0.97 * n_full)))
        weighted_contact = blended_onset * whistle_priors_full

        search_slice = weighted_contact[active_lo:active_hi]
        peak_frame_idx = (active_lo + int(np.argmax(search_slice))) if len(search_slice) > 0 else 0

        eff_ball_hits = direct_ball_hits + 0.5 * possession_bridge_hits
        return VideoTrackingResult(
            video_path=decoded.video_path,
            total_frames=n_full,
            fps=fps,
            width=orig_w,
            height=orig_h,
            peak_frame_idx=peak_frame_idx,
            peak_timestamp_sec=float(peak_frame_idx / fps),
            peak_contact_score=float(full_contact[peak_frame_idx]),
            ball_detection_rate=float(min(1.0, eff_ball_hits / max(1, n_samp))),
            ball_box_side=ball_box_side,
            shot_boundaries=shot_boundaries,
            shot_peaks=shot_peaks,
            frame_tracks=frame_tracks,
            frame_crop_hints=frame_crop_hints,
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
        res = self.build_tracking_from_decoded(decoded, dets, ball_box_scale=ball_box_scale)
        del decoded
        return res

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
        """
        Select up to `k` candidate windows for VARS multi-view & temporal whistle inference:
          1. Prioritizes distinct high-contact camera angles (`shot_peaks`) on multi-angle replays.
          2. Runs non-maximum-suppressed peak detection over the full `contact_score` curve so distinct
             intra-shot contact moments (e.g. an earlier reach-in slap before a later rim contest) are
             evaluated independently for exact whistle timing.
          3. Fills any remaining slots with temporal offsets around the primary peak.
        """
        k = num_windows if num_windows is not None else self.profile.inference_windows
        n_frames = len(track_result.frame_tracks)
        peak = (
            track_result.peak_frame_idx
            if manual_center_frame is None
            else int(np.clip(manual_center_frame, 0, max(0, track_result.total_frames - 1)))
        )
        if k <= 1 or track_result.total_frames < 8 or n_frames < 8:
            return [peak]

        centers: List[int] = [peak]
        min_sep = max(10, int(round(0.48 * track_result.fps)))

        if manual_center_frame is None and len(track_result.shot_peaks) >= 2:
            top_sc = max(1e-4, track_result.shot_peaks[0][1])
            for pk_f, sc in track_result.shot_peaks:
                if len(centers) >= k:
                    break
                if sc >= max(0.14, 0.50 * top_sc) and all(abs(pk_f - c) >= min_sep for c in centers):
                    centers.append(int(pk_f))

        # Intra-shot distinct local impact-onset maxima (catches shooting/reach-in fouls distinct from rebound tangles!)
        if manual_center_frame is None and len(centers) < k:
            onset_curve = np.array(
                [0.45 * ft.contact_score + 0.55 * getattr(ft, "impact_whistle_score", ft.contact_score) for ft in track_result.frame_tracks],
                dtype=np.float64,
            )
            fps_w = max(1.0, float(track_result.fps))
            margin = max(2, int(0.03 * n_frames))
            local_peaks: List[Tuple[int, float]] = []
            for fi in range(margin, max(margin + 1, n_frames - margin)):
                c_val = float(onset_curve[fi])
                if c_val >= 0.12 and c_val >= float(onset_curve[fi - 1]) and c_val >= float(onset_curve[min(n_frames - 1, fi + 1)]):
                    eff_sc = c_val * compute_live_broadcast_whistle_prior(
                        fi, n_frames, fps_w, track_result.shot_boundaries, for_whistle_selection=False
                    )
                    local_peaks.append((fi, eff_sc))
            local_peaks.sort(key=lambda item: item[1], reverse=True)
            for pk_f, _ in local_peaks:
                if len(centers) >= k:
                    break
                if all(abs(pk_f - c) >= min_sep for c in centers):
                    centers.append(int(pk_f))

        delta = max(2, int(round(0.32 * track_result.fps)))
        shot_s, shot_e = 0, track_result.total_frames - 1
        for s, e in track_result.shot_boundaries:
            if s <= peak <= e:
                shot_s, shot_e = s, e
                break

        peak_c = float(track_result.frame_tracks[min(peak, n_frames - 1)].contact_score)
        min_offset_contact = max(0.08, 0.28 * peak_c)
        for mult in (-1, 1, -2, 2):
            if len(centers) >= k:
                break
            cand = int(np.clip(peak + mult * delta, shot_s, shot_e))
            if cand not in centers:
                cand_c = float(track_result.frame_tracks[min(cand, n_frames - 1)].contact_score)
                if len(centers) < 2 or cand_c >= min_offset_contact:
                    centers.append(cand)
        return sorted(centers)

    def _compute_window_indices(
        self,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
        window_duration_sec: float = 1.40,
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
        window_duration_sec: float = 1.40,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Fallback RAM cropper preserving backward compatibility."""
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

        base_kin = np.array(
            [track_result.frame_tracks[int(i)].role_kinematics for i in target_indices],
            dtype=np.float32,
        )

        cropped_rgb: List[np.ndarray] = []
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
        crop_hint_sequences: Optional[List[List[Tuple[float, float, float, float, float, float]]]] = None,
    ) -> List[np.ndarray]:
        """
        Direct GPU `AutoBackend` + `NMS` confidence-gated (`conf >= 0.30`), role-aligned `YOLOv11-Pose`:
          - Feeds already-RGB `224x224` (`7*32`) crops directly to GPU without CPU `cvtColor` or `LetterBox`.
        """
        pose_model = self._ensure_pose_yolo()
        if pose_model is None or not tube_crop_sequences:
            return [bk.copy() for bk in base_kin_sequences]

        index_map: List[Tuple[int, int]] = []
        for t_seq_i, seq_rgb in enumerate(tube_crop_sequences):
            for f_i in range(len(seq_rgb)):
                index_map.append((t_seq_i, f_i))

        if not index_map:
            return [bk.copy() for bk in base_kin_sequences]

        from ultralytics.utils import nms

        first_crop = tube_crop_sequences[0][0]
        crop_h, crop_w = first_crop.shape[:2]
        target_sz = max(224, ((max(crop_h, crop_w) + 31) // 32) * 32)
        scale_x = float(crop_w) / float(target_sz)
        scale_y = float(crop_h) / float(target_sz)
        dev_obj = torch.device(self.profile.device)
        is_cuda = self.profile.device.startswith("cuda") and torch.cuda.is_available()
        actual_fp16 = bool(getattr(pose_model, "fp16", False))
        num_pose_cls = max(1, len(getattr(pose_model, "names", None) or {0: "person"}))

        refined = [bk.copy() for bk in base_kin_sequences]
        idx = 0
        total = len(index_map)

        try:
            with torch.no_grad():
                while idx < total:
                    bsize = min(self._active_pose_batch, total - idx)
                    sub_map = index_map[idx : idx + bsize]
                    sub_rgb = [tube_crop_sequences[s_i][f_i] for s_i, f_i in sub_map]
                    try:
                        arr_u8 = np.stack(sub_rgb, axis=0)
                        im = torch.from_numpy(arr_u8).to(device=dev_obj, non_blocking=is_cuda)
                        im = im.permute(0, 3, 1, 2).contiguous()
                        im = im.half() if actual_fp16 else im.float()
                        im.div_(255.0)
                        if crop_h != target_sz or crop_w != target_sz:
                            im = torch.nn.functional.interpolate(
                                im, size=(target_sz, target_sz), mode="bilinear", align_corners=False
                            )

                        raw_pose = pose_model(im)
                        pose_nms_input = (
                            (raw_pose[0] if isinstance(raw_pose, (list, tuple)) else raw_pose).cpu()
                            if self.profile.device == "mps"
                            else raw_pose
                        )
                        results = nms.non_max_suppression(
                            pose_nms_input,
                            conf_thres=0.25,
                            iou_thres=0.50,
                            max_det=8,
                            nc=num_pose_cls,
                            max_time_img=0.50,
                        )
                        for (seq_idx, frame_pos), det_t in zip(sub_map, results):
                            if det_t is None or det_t.shape[0] < 2 or det_t.shape[1] < 57:
                                continue
                            kpts_np = det_t[:, 6:57].detach().cpu().numpy().reshape(-1, 17, 3)
                            kpts_xy = kpts_np[:, :, :2].copy()
                            if crop_h != target_sz or crop_w != target_sz:
                                kpts_xy[:, :, 0] *= scale_x
                                kpts_xy[:, :, 1] *= scale_y
                            kpts_cf = kpts_np[:, :, 2]
                            hint = (
                                crop_hint_sequences[seq_idx][frame_pos]
                                if (
                                    crop_hint_sequences is not None
                                    and seq_idx < len(crop_hint_sequences)
                                    and frame_pos < len(crop_hint_sequences[seq_idx])
                                )
                                else None
                            )
                            refined[seq_idx][frame_pos] = _compute_single_crop_pose_features(
                                kpts_xy=kpts_xy,
                                kpts_conf=kpts_cf,
                                crop_w=crop_w,
                                crop_h=crop_h,
                                base_row=refined[seq_idx][frame_pos],
                                crop_hint=hint,
                            )
                        del arr_u8, im, raw_pose, results, sub_rgb
                        idx += bsize
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and self._active_pose_batch > 8:
                            self._active_pose_batch = max(8, self._active_pose_batch // 2)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            logger.warning("CUDA OOM in Pose batch -> backed off to %d", self._active_pose_batch)
                        else:
                            raise
        except Exception as exc:
            logger.debug("Pose refinement skipped: %s", exc)

        return refined

    def extract_multi_window_tubes_and_poses(
        self,
        video_path: str | Path,
        track_result: VideoTrackingResult,
        center_frames: Sequence[int],
        tube_frames: Optional[int] = None,
        tube_size: Optional[int] = None,
        window_duration_sec: float = 1.40,
        run_pose: bool = True,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Single-pass exact full-resolution extractor across ALL requested `center_frames`!
          - Opens `video_path` ONCE, uses fast C++ `cap.grab()` sequential scan, and decodes ONLY
            the union of target frame indices across all windows/angles.
          - Guarantees 100% identical crop sharpness & temporal cadence between Training and Inference.
        """
        if not center_frames:
            return []

        spatial = tube_size or self.profile.tube_size
        per_window_indices: List[np.ndarray] = [
            self._compute_window_indices(
                track_result,
                center_frame=int(cf),
                tube_frames=tube_frames,
                window_duration_sec=window_duration_sec,
            )
            for cf in center_frames
        ]
        needed_set = {int(x) for arr in per_window_indices for x in arr}
        min_f = min(needed_set)
        max_f = max(needed_set)
        decoded_patches_rgb: Dict[int, np.ndarray] = {}

        cap = cv2.VideoCapture(str(video_path))
        cur_f = 0
        if min_f > 60:
            seek_target = max(0, min_f - 16)
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(seek_target))
            pos_now = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0))
            if 0 <= pos_now <= min_f:
                cur_f = pos_now
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                cur_f = 0
        hard_cap = min(max_f, 10800)
        last_valid_patch: Optional[np.ndarray] = None
        while cur_f <= hard_cap:
            if not cap.grab():
                break
            if cur_f in needed_set:
                ok, frm_bgr = cap.retrieve()
                if ok and frm_bgr is not None:
                    fh, fw = frm_bgr.shape[:2]
                    bx1, by1, bx2, by2 = track_result.frame_tracks[cur_f].ball_box
                    x1 = int(np.clip(bx1, 0, fw - 2))
                    y1 = int(np.clip(by1, 0, fh - 2))
                    x2 = int(np.clip(bx2, x1 + 2, fw))
                    y2 = int(np.clip(by2, y1 + 2, fh))
                    patch = frm_bgr[y1:y2, x1:x2]
                    if patch.size == 0:
                        patch = frm_bgr
                    resized_bgr = cv2.resize(patch, (spatial, spatial), interpolation=cv2.INTER_LINEAR)
                    patch_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
                    decoded_patches_rgb[cur_f] = patch_rgb
                    last_valid_patch = patch_rgb
            cur_f += 1
        cap.release()

        if last_valid_patch is None:
            raise RuntimeError(f"Failed decoding action-tube frames from {video_path}")

        crop_sequences_rgb: List[List[np.ndarray]] = []
        base_kin_sequences: List[np.ndarray] = []
        hint_sequences: List[List[Tuple[float, float, float, float, float, float]]] = []
        has_hints = len(track_result.frame_crop_hints) == len(track_result.frame_tracks)

        for target_indices in per_window_indices:
            cropped_frames: List[np.ndarray] = []
            win_hints: List[Tuple[float, float, float, float, float, float]] = []
            base_kin = np.array(
                [track_result.frame_tracks[int(i)].role_kinematics for i in target_indices],
                dtype=np.float32,
            )

            for f_idx in target_indices:
                fi = int(f_idx)
                cropped_frames.append(decoded_patches_rgb.get(fi, last_valid_patch))
                win_hints.append(
                    track_result.frame_crop_hints[fi] if has_hints else (0.50, 0.45, -1.0, -1.0, -1.0, -1.0)
                )

            crop_sequences_rgb.append(cropped_frames)
            base_kin_sequences.append(base_kin)
            hint_sequences.append(win_hints)

        del decoded_patches_rgb

        if run_pose:
            refined_kins = self.refine_pose_super_batch(
                crop_sequences_rgb, base_kin_sequences, crop_hint_sequences=hint_sequences
            )
        else:
            refined_kins = base_kin_sequences

        outputs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for crops_rgb, r_kin in zip(crop_sequences_rgb, refined_kins):
            arr = np.stack(crops_rgb, axis=0)
            rgb_tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()
            kin_tensor = torch.from_numpy(r_kin.astype(np.float32)).contiguous()
            outputs.append((rgb_tensor, kin_tensor))
        return outputs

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
        window_duration_sec: float = 1.40,
        run_pose: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Crop 1:1 from `track_result.frame_tracks[i].ball_box` so model input == visible Ball Box!"""
        c_idx = track_result.peak_frame_idx if center_frame is None else int(center_frame)
        return self.extract_multi_window_tubes_and_poses(
            video_path=video_path,
            track_result=track_result,
            center_frames=[c_idx],
            tube_frames=tube_frames,
            tube_size=tube_size,
            window_duration_sec=window_duration_sec,
            run_pose=run_pose,
        )[0]

    def extract_ball_centered_tube(
        self,
        video_path: str | Path,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
        tube_size: Optional[int] = None,
        window_duration_sec: float = 1.40,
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
