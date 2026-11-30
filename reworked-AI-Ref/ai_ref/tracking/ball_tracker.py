"""Zero-Jump Basketball-YOLO11s Tracker + Persistent Player Tracklets + YOLOv11-Pose Contact."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2
import numpy as np
import torch

from ai_ref.constants import (
    BBALL_BALL_CLASS_IDS,
    BBALL_DEFENSE_BLOCK_CLASS_IDS,
    BBALL_OFFENSE_ACTION_CLASS_IDS,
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
class FrameBallTrack:
    """Per-frame stabilized ball focus, persistent Offense/Defense boxes, and 16-D kinematics."""

    frame_idx: int
    timestamp_sec: float
    ball_xy: Tuple[float, float]
    ball_radius: float
    ball_conf: float
    ball_source: str  # 'bball_yolo' | 'possession_lock' | 'damped_interp'
    interaction_box: Tuple[int, int, int, int]  # Smooth ball-centered watch zone
    offense_box: Optional[Tuple[int, int, int, int]] = None
    defense_box: Optional[Tuple[int, int, int, int]] = None
    onball_players_count: int = 0
    contact_score: float = 0.0
    role_kinematics: Tuple[float, ...] = field(default_factory=lambda: (0.0,) * ROLE_KINEMATIC_DIM)


@dataclass
class VideoTrackingResult:
    """Full-clip stabilized ball trajectory, persistent team/player roles, and multi-angle peaks."""

    video_path: str
    total_frames: int
    fps: float
    width: int
    height: int
    peak_frame_idx: int
    peak_timestamp_sec: float
    peak_contact_score: float
    ball_detection_rate: float
    median_player_height: float
    offense_team_color: str = "Offense"
    defense_team_color: str = "Defense"
    team_separation_confidence: float = 0.0
    shot_boundaries: List[Tuple[int, int]] = field(default_factory=list)
    shot_peaks: List[Tuple[int, float]] = field(default_factory=list)  # (peak_frame, score) per active angle
    frame_tracks: List[FrameBallTrack] = field(default_factory=list)


@dataclass
class _PlayerDetection:
    box: Tuple[float, float, float, float]
    conf: float
    cls_id: int
    lab: np.ndarray
    bgr: np.ndarray
    is_referee: bool
    offense_action_bonus: float = 0.0
    defense_block_bonus: float = 0.0


@dataclass
class _PlayerTracklet:
    track_id: int
    last_sample_idx: int
    last_box: Tuple[float, float, float, float]
    velocity_xy: Tuple[float, float] = (0.0, 0.0)
    lab_sum: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    bgr_sum: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    obs_count: int = 0
    offense_score: float = 0.0
    defense_score: float = 0.0
    sample_boxes: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)

    @property
    def mean_lab(self) -> np.ndarray:
        return self.lab_sum / max(1, self.obs_count)

    @property
    def mean_bgr(self) -> np.ndarray:
        return self.bgr_sum / max(1, self.obs_count)


def _box_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter / (area_a + area_b - inter))


def _zero_phase_smooth(values: np.ndarray, alpha: float = 0.35, passes: int = 2) -> np.ndarray:
    """Multi-pass zero-phase forward-backward smoothing (approximates Gaussian low-pass filter)."""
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
    """Enforce maximum per-frame camera pan delta so focus coordinates never snap or teleport."""
    if len(values) <= 1 or max_step <= 0.0:
        return values.copy()
    out = values.astype(np.float64).copy()
    for i in range(1, len(out)):
        delta = out[i] - out[i - 1]
        if abs(delta) > max_step:
            out[i] = out[i - 1] + np.sign(delta) * max_step
    return out


def _describe_bgr_jersey_color(bgr: np.ndarray) -> str:
    patch = np.uint8([[np.clip(bgr, 0, 255)]])
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])

    if s < 38:
        if v >= 175:
            return "White"
        if v <= 70:
            return "Black"
        return "Grey"
    if v <= 55:
        return "Black"
    if h < 10 or h >= 168:
        return "Red"
    if 10 <= h < 22:
        return "Orange"
    if 22 <= h < 36:
        return "Gold"
    if 36 <= h < 82:
        return "Green"
    if 82 <= h < 132:
        return "Blue"
    if 132 <= h < 168:
        return "Purple"
    return "Colored"


def _extract_jersey_signature(
    frame_bgr: np.ndarray,
    box: Tuple[float, float, float, float],
    scale_x: float,
    scale_y: float,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    fh, fw = frame_bgr.shape[:2]
    x1 = int(round(box[0] / scale_x))
    y1 = int(round(box[1] / scale_y))
    x2 = int(round(box[2] / scale_x))
    y2 = int(round(box[3] / scale_y))
    pw = max(4, x2 - x1)
    ph = max(8, y2 - y1)

    tx1 = int(np.clip(x1 + 0.26 * pw, 0, fw - 2))
    tx2 = int(np.clip(x2 - 0.26 * pw, tx1 + 1, fw))
    ty1 = int(np.clip(y1 + 0.18 * ph, 0, fh - 2))
    ty2 = int(np.clip(y1 + 0.46 * ph, ty1 + 1, fh))

    torso = frame_bgr[ty1:ty2, tx1:tx2]
    if torso.size == 0:
        return np.array([128.0, 128.0, 128.0]), np.array([128.0, 128.0, 128.0]), False

    torso_lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    torso_bgr = torso.reshape(-1, 3).astype(np.float64)
    med_lab = np.median(torso_lab, axis=0)
    med_bgr = np.median(torso_bgr, axis=0)

    px1 = int(np.clip(x1 + 0.28 * pw, 0, fw - 2))
    px2 = int(np.clip(x2 - 0.28 * pw, px1 + 1, fw))
    py1 = int(np.clip(y1 + 0.56 * ph, 0, fh - 2))
    py2 = int(np.clip(y1 + 0.82 * ph, py1 + 1, fh))
    pants = frame_bgr[py1:py2, px1:px2]

    chroma = float(np.hypot(med_lab[1] - 128.0, med_lab[2] - 128.0))
    is_ref_heuristic = False
    if pants.size > 0:
        pants_v = float(np.median(pants))
        if chroma < 9.5 and 85.0 <= med_lab[0] <= 175.0 and pants_v < 48.0:
            is_ref_heuristic = True

    return med_lab, med_bgr, is_ref_heuristic


def _kmeans_2_teams(
    lab_samples: np.ndarray,
    bgr_samples: np.ndarray,
    iters: int = 12,
) -> Tuple[np.ndarray, np.ndarray, float]:
    if len(lab_samples) < 2:
        c_lab = np.array([[200.0, 128.0, 128.0], [70.0, 140.0, 110.0]], dtype=np.float64)
        c_bgr = np.array([[220.0, 220.0, 220.0], [180.0, 70.0, 40.0]], dtype=np.float64)
        return c_lab, c_bgr, 0.25

    order = np.argsort(lab_samples[:, 0])
    c0 = lab_samples[order[max(0, int(0.12 * len(order)))]].copy()
    c1 = lab_samples[order[min(len(order) - 1, int(0.88 * len(order)))]].copy()
    if np.allclose(c0, c1):
        c1 = c0 + np.array([25.0, 10.0, -10.0])

    labels = np.zeros(len(lab_samples), dtype=np.int32)
    for _ in range(iters):
        d0 = np.linalg.norm(lab_samples - c0[None, :], axis=1)
        d1 = np.linalg.norm(lab_samples - c1[None, :], axis=1)
        labels = (d1 < d0).astype(np.int32)
        if np.any(labels == 0):
            c0 = lab_samples[labels == 0].mean(axis=0)
        if np.any(labels == 1):
            c1 = lab_samples[labels == 1].mean(axis=0)

    bgr0 = bgr_samples[labels == 0].mean(axis=0) if np.any(labels == 0) else bgr_samples.mean(axis=0)
    bgr1 = bgr_samples[labels == 1].mean(axis=0) if np.any(labels == 1) else bgr_samples.mean(axis=0)
    sep_conf = float(np.clip(np.linalg.norm(c0 - c1) / 45.0, 0.15, 1.0))
    return np.stack([c0, c1], axis=0), np.stack([bgr0, bgr1], axis=0), sep_conf


class _CourtTrackletManager:
    """ByteTrack-style persistent court player association using IoU + motion + LAB jersey similarity."""

    def __init__(self, max_age_samples: int = 4, median_ph: float = 180.0) -> None:
        self.max_age_samples = max_age_samples
        self.median_ph = max(30.0, median_ph)
        self._next_id = 1
        self.tracklets: Dict[int, _PlayerTracklet] = {}

    def step(self, sample_idx: int, detections: List[_PlayerDetection]) -> List[Tuple[int, _PlayerDetection]]:
        active_ids = [
            tid
            for tid, tr in self.tracklets.items()
            if 0 < (sample_idx - tr.last_sample_idx) <= self.max_age_samples
        ]
        matched_dets: set[int] = set()
        matched_tracks: set[int] = set()
        assignments: List[Tuple[int, _PlayerDetection]] = []

        # Greedy bipartite matching sorted by composite IoU + predicted center proximity + jersey color
        pairs: List[Tuple[float, int, int]] = []
        for tid in active_ids:
            tr = self.tracklets[tid]
            dt = float(sample_idx - tr.last_sample_idx)
            tcx = 0.5 * (tr.last_box[0] + tr.last_box[2]) + tr.velocity_xy[0] * dt
            tcy = 0.5 * (tr.last_box[1] + tr.last_box[3]) + tr.velocity_xy[1] * dt
            for d_i, det in enumerate(detections):
                dcx = 0.5 * (det.box[0] + det.box[2])
                dcy = 0.5 * (det.box[1] + det.box[3])
                dist_norm = float(np.hypot(dcx - tcx, dcy - tcy) / self.median_ph)
                if dist_norm > 1.35:
                    continue
                iou = _box_iou(tr.last_box, det.box)
                lab_diff = float(np.linalg.norm(tr.mean_lab - det.lab) / 60.0)
                score = 1.6 * iou + max(0.0, 1.15 - dist_norm) - 0.35 * lab_diff
                if score > 0.25:
                    pairs.append((score, tid, d_i))

        pairs.sort(key=lambda item: item[0], reverse=True)
        for _, tid, d_i in pairs:
            if tid in matched_tracks or d_i in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_i)
            det = detections[d_i]
            tr = self.tracklets[tid]
            dt = max(1.0, float(sample_idx - tr.last_sample_idx))
            prev_cx = 0.5 * (tr.last_box[0] + tr.last_box[2])
            prev_cy = 0.5 * (tr.last_box[1] + tr.last_box[3])
            new_cx = 0.5 * (det.box[0] + det.box[2])
            new_cy = 0.5 * (det.box[1] + det.box[3])
            tr.velocity_xy = (
                0.5 * tr.velocity_xy[0] + 0.5 * ((new_cx - prev_cx) / dt),
                0.5 * tr.velocity_xy[1] + 0.5 * ((new_cy - prev_cy) / dt),
            )
            tr.last_sample_idx = sample_idx
            tr.last_box = det.box
            tr.lab_sum += det.lab
            tr.bgr_sum += det.bgr
            tr.obs_count += 1
            tr.offense_score += det.offense_action_bonus
            tr.defense_score += det.defense_block_bonus
            tr.sample_boxes[sample_idx] = det.box
            assignments.append((tid, det))

        # Spawn new tracklets for unmatched detections
        for d_i, det in enumerate(detections):
            if d_i in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = _PlayerTracklet(
                track_id=tid,
                last_sample_idx=sample_idx,
                last_box=det.box,
                lab_sum=det.lab.copy(),
                bgr_sum=det.bgr.copy(),
                obs_count=1,
                offense_score=det.offense_action_bonus,
                defense_score=det.defense_block_bonus,
                sample_boxes={sample_idx: det.box},
            )
            self.tracklets[tid] = tr
            assignments.append((tid, det))

        return assignments


class BallCentricTracker:
    """
    Zero-Jump Basketball-Focused Tracker:
      1. Uses `basketball_yolo11s.pt` (trained on basketball broadcasts: `ball_vis_*`,
         `player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `referee`).
      2. Rejects ball outlier spikes, anchors across occlusions via `player-in-possession`, and
         applies zero-phase smoothing + camera slew clamping so annotations NEVER jump.
      3. Tracks persistent player IDs (`_CourtTrackletManager`) + CIE LAB jersey teams + `YOLOv11-Pose`
         2-player contact features `(16, 16)`.
    """

    def __init__(
        self,
        profile: HardwareProfile,
        allow_heuristic_fallback: bool = True,
        allow_hf_download: bool = True,
    ) -> None:
        self.profile = profile
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.allow_hf_download = allow_hf_download
        self._yolo: Any = None
        self._is_bball_yolo: bool = False
        self._load_attempted: bool = False
        self._pose_yolo: Any = None
        self._pose_attempted: bool = False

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
                "Loaded detector %s (basketball_specialized=%s)",
                Path(chosen_path).name,
                self._is_bball_yolo,
            )
        except Exception as exc:
            if not self.allow_heuristic_fallback:
                raise
            logger.warning("YOLO unavailable (%s); using synthetic HSV fallback.", exc)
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
            # Only trigger network download if local file exists OR online download is allowed
            if Path(pose_path).exists() or self.allow_hf_download:
                self._pose_yolo = YOLO(pose_path)
        except Exception as exc:
            logger.debug("Optional YOLOv11-Pose unavailable (%s); kinematic features [10..15] set to geometric approx.", exc)
            self._pose_yolo = None
        return self._pose_yolo

    def _detect_batch(
        self,
        frames_bgr: List[np.ndarray],
        orig_w: int,
        orig_h: int,
    ) -> List[Tuple[List[_PlayerDetection], List[Tuple[float, float, float, float, float]]]]:
        yolo = self._ensure_yolo()
        h_in, w_in = frames_bgr[0].shape[:2]
        sx = orig_w / max(1.0, float(w_in))
        sy = orig_h / max(1.0, float(h_in))
        batch_out: List[Tuple[List[_PlayerDetection], List[Tuple[float, float, float, float, float]]]] = []

        if yolo is not None:
            extra_kwargs = self._cuda_predict_kwargs()
            target_classes = (
                list(BBALL_BALL_CLASS_IDS + BBALL_PLAYER_CLASS_IDS + (BBALL_REFEREE_CLASS_ID,))
                if self._is_bball_yolo
                else [COCO_PERSON_CLASS_ID, COCO_SPORTS_BALL_CLASS_ID]
            )

            results = yolo.predict(
                frames_bgr,
                classes=target_classes,
                conf=0.14 if self._is_bball_yolo else 0.16,
                iou=0.50,
                imgsz=self.profile.yolo_imgsz,
                device=self.profile.device,
                verbose=False,
                **extra_kwargs,
            )

            for frm_i, res in enumerate(results):
                players: List[_PlayerDetection] = []
                balls: List[Tuple[float, float, float, float, float]] = []
                boxes = res.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.detach().cpu().numpy()
                    confs = boxes.conf.detach().cpu().numpy()
                    clss = boxes.cls.detach().cpu().numpy().astype(int)

                    for (bx1, by1, bx2, by2), cf, cid in zip(xyxy, confs, clss):
                        x1, y1, x2, y2 = float(bx1 * sx), float(by1 * sy), float(bx2 * sx), float(by2 * sy)
                        bw = max(1.0, x2 - x1)
                        bh = max(1.0, y2 - y1)

                        if self._is_bball_yolo:
                            if cid == BBALL_REFEREE_CLASS_ID:
                                continue  # Explicitly trained referee class -> reject immediately!
                            if cid in BBALL_BALL_CLASS_IDS and cf >= 0.14:
                                if (
                                    0.006 * orig_h <= max(bw, bh) <= 0.15 * orig_h
                                    and 0.45 <= (bw / bh) <= 2.15
                                ):
                                    # Boost full/visible ball slightly over partial
                                    eff_cf = float(cf) * (1.10 if cid in (1, 3) else 0.95)
                                    balls.append((x1, y1, x2, y2, min(0.99, eff_cf)))
                            elif cid in BBALL_PLAYER_CLASS_IDS and cf >= 0.26:
                                if (
                                    0.08 * orig_h <= bh <= 0.76 * orig_h
                                    and y2 >= 0.24 * orig_h
                                    and y1 <= 0.88 * orig_h
                                ):
                                    lab, bgr, is_ref_heur = _extract_jersey_signature(
                                        frames_bgr[frm_i], (x1, y1, x2, y2), scale_x=sx, scale_y=sy
                                    )
                                    off_bonus = 1.25 * float(cf) if cid in BBALL_OFFENSE_ACTION_CLASS_IDS else 0.0
                                    def_bonus = 1.15 * float(cf) if cid in BBALL_DEFENSE_BLOCK_CLASS_IDS else 0.0
                                    players.append(
                                        _PlayerDetection(
                                            box=(x1, y1, x2, y2),
                                            conf=float(cf),
                                            cls_id=cid,
                                            lab=lab,
                                            bgr=bgr,
                                            is_referee=is_ref_heur,
                                            offense_action_bonus=off_bonus,
                                            defense_block_bonus=def_bonus,
                                        )
                                    )
                        else:
                            # Fallback COCO YOLO (`yolo11n.pt`)
                            if cid == COCO_PERSON_CLASS_ID and cf >= 0.30:
                                if (
                                    0.08 * orig_h <= bh <= 0.75 * orig_h
                                    and y2 >= 0.26 * orig_h
                                    and y1 <= 0.86 * orig_h
                                    and (bh / bw) >= 0.72
                                ):
                                    lab, bgr, is_ref_heur = _extract_jersey_signature(
                                        frames_bgr[frm_i], (x1, y1, x2, y2), scale_x=sx, scale_y=sy
                                    )
                                    players.append(
                                        _PlayerDetection(
                                            box=(x1, y1, x2, y2),
                                            conf=float(cf),
                                            cls_id=cid,
                                            lab=lab,
                                            bgr=bgr,
                                            is_referee=is_ref_heur,
                                        )
                                    )
                            elif cid == COCO_SPORTS_BALL_CLASS_ID and cf >= 0.18:
                                if (
                                    0.008 * orig_h <= max(bw, bh) <= 0.12 * orig_h
                                    and 0.55 <= (bw / bh) <= 1.85
                                    and 0.03 * orig_h <= 0.5 * (y1 + y2) <= 0.90 * orig_h
                                ):
                                    balls.append((x1, y1, x2, y2, float(cf)))

                # Synthetic test fallback ONLY when zero real players/balls were recognized on synthetic flat drawings
                if not balls and not players:
                    hsv = cv2.cvtColor(frames_bgr[frm_i], cv2.COLOR_BGR2HSV)
                    omask = cv2.inRange(hsv, np.array([6, 120, 100]), np.array([22, 255, 255]))
                    for c in cv2.findContours(omask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        rx, ry, rw, rh = cv2.boundingRect(c)
                        if 16 <= rw * rh <= 2500 and 0.6 <= (rw / max(1, rh)) <= 1.6:
                            balls.append((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy, 0.55))
                    gray = cv2.cvtColor(frames_bgr[frm_i], cv2.COLOR_BGR2GRAY)
                    _, pmask = cv2.threshold(gray, 82, 255, cv2.THRESH_BINARY)
                    for c in cv2.findContours(pmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        rx, ry, rw, rh = cv2.boundingRect(c)
                        if rh > rw and rh >= 0.12 * h_in:
                            box_s = (rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy)
                            lab, bgr, _ = _extract_jersey_signature(frames_bgr[frm_i], box_s, sx, sy)
                            players.append(_PlayerDetection(box=box_s, conf=0.50, cls_id=0, lab=lab, bgr=bgr, is_referee=False))

                batch_out.append((players, balls))
            return batch_out

        # Pure HSV fallback when Ultralytics itself is absent
        for frm in frames_bgr:
            hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
            omask = cv2.inRange(hsv, np.array([6, 120, 100]), np.array([22, 255, 255]))
            balls = []
            for c in cv2.findContours(omask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                rx, ry, rw, rh = cv2.boundingRect(c)
                if rw * rh >= 20:
                    balls.append((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy, 0.55))
            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            _, pmask = cv2.threshold(gray, 82, 255, cv2.THRESH_BINARY)
            players = []
            for c in cv2.findContours(pmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                rx, ry, rw, rh = cv2.boundingRect(c)
                if rh > rw and rh >= 0.12 * h_in:
                    box_s = (rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy)
                    lab, bgr, _ = _extract_jersey_signature(frm, box_s, sx, sy)
                    players.append(_PlayerDetection(box=box_s, conf=0.50, cls_id=0, lab=lab, bgr=bgr, is_referee=False))
            batch_out.append((players, balls))

        return batch_out

    def analyze_video(
        self,
        video_path: str | Path,
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        swap_teams: bool = False,
    ) -> VideoTrackingResult:
        """
        Analyze `video_path` (optionally trimmed to `[start_sec, end_sec]`), producing a
        zero-jump ball focus trajectory, persistent Offense/Defense tracklets, and multi-angle peaks.
        """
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
            max_frame_excl = start_frame + int(round(self.profile.max_live_play_sec * fps))

        scan_stride = max(1, int(round(fps / max(1.0, self.profile.scan_fps))))
        down_w = min(orig_w, max(640, self.profile.yolo_imgsz))
        down_h = max(2, int(round(orig_h * (down_w / max(1, orig_w)))))

        sampled_indices: List[int] = []
        sampled_frames: List[np.ndarray] = []
        sampled_hists: List[np.ndarray] = []

        frame_idx = 0
        total_read = 0
        while True:
            if max_frame_excl > 0 and frame_idx >= max_frame_excl:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            total_read += 1
            if frame_idx >= start_frame and (frame_idx - start_frame) % scan_stride == 0:
                small = cv2.resize(frame, (down_w, down_h), interpolation=cv2.INTER_AREA)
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

        # Detect camera-cut shot boundaries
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

        # Run detector in batches
        all_detections: List[Tuple[List[_PlayerDetection], List[Tuple[float, float, float, float, float]]]] = []
        bsize = max(1, self.profile.yolo_batch_size)
        for start in range(0, len(sampled_frames), bsize):
            all_detections.extend(
                self._detect_batch(sampled_frames[start : start + bsize], orig_w=orig_w, orig_h=orig_h)
            )

        player_heights = [
            (p.box[3] - p.box[1])
            for players, _ in all_detections
            for p in players
            if not p.is_referee and (p.box[3] - p.box[1]) > 20.0
        ]
        median_ph = float(np.median(player_heights)) if player_heights else float(0.28 * orig_h)

        # Global 2-Team CIE LAB jersey clustering (excluding officials)
        all_labs = [p.lab for players, _ in all_detections for p in players if not p.is_referee]
        all_bgrs = [p.bgr for players, _ in all_detections for p in players if not p.is_referee]
        if len(all_labs) >= 2:
            team_labs, team_bgrs, team_sep_conf = _kmeans_2_teams(
                np.stack(all_labs, axis=0),
                np.stack(all_bgrs, axis=0),
            )
        else:
            team_labs = np.array([[200.0, 128.0, 128.0], [70.0, 140.0, 110.0]], dtype=np.float64)
            team_bgrs = np.array([[220.0, 220.0, 220.0], [180.0, 70.0, 40.0]], dtype=np.float64)
            team_sep_conf = 0.25

        # Zero-Jump Shot-Bounded Ball Trajectory + Persistent Player Tracklets
        n_samp = len(sampled_indices)
        samp_bx = np.full(n_samp, 0.5 * orig_w, dtype=np.float64)
        samp_by = np.full(n_samp, 0.48 * orig_h, dtype=np.float64)
        samp_rad = np.full(n_samp, max(9.0, 0.075 * median_ph), dtype=np.float64)
        samp_conf = np.zeros(n_samp, dtype=np.float64)
        samp_src: List[str] = ["damped_interp"] * n_samp
        shot_has_ball = np.zeros(n_samp, dtype=np.float64)

        shot_trackers: List[_CourtTrackletManager] = []
        sample_track_assignments: List[List[Tuple[int, _PlayerDetection]]] = [[] for _ in range(n_samp)]
        direct_ball_hits = 0

        for s_pos, e_pos in shot_sample_ranges:
            t_mgr = _CourtTrackletManager(max_age_samples=4, median_ph=median_ph)
            shot_trackers.append(t_mgr)

            # 1. Build persistent player tracklets across this camera shot
            for k in range(s_pos, e_pos + 1):
                raw_players, _ = all_detections[k]
                non_refs = [p for p in raw_players if not p.is_referee] or raw_players
                sample_track_assignments[k] = t_mgr.step(k, non_refs)

            # 2. Collect raw ball anchor candidates + possession-player fallback anchors
            cand_k: List[int] = []
            cand_x: List[float] = []
            cand_y: List[float] = []
            cand_r: List[float] = []
            cand_cf: List[float] = []
            cand_type: List[str] = []

            prev_xy: Optional[Tuple[float, float]] = None
            for k in range(s_pos, e_pos + 1):
                players_k, balls_k = all_detections[k]
                if balls_k:
                    best_b = None
                    best_sc = -1e9
                    for b in balls_k:
                        bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                        jump_pen = 0.0
                        if prev_xy is not None:
                            jump_pen = float(np.hypot(bcx - prev_xy[0], bcy - prev_xy[1])) / max(65.0, 2.6 * median_ph)
                        poss_bonus = 0.30 if any(
                            p.offense_action_bonus > 0.0
                            and np.hypot(bcx - 0.5 * (p.box[0] + p.box[2]), bcy - (p.box[1] + 0.35 * (p.box[3] - p.box[1])))
                            <= 0.90 * (p.box[3] - p.box[1])
                            for p in players_k
                        ) else 0.0
                        sc = float(b[4]) * 2.4 + poss_bonus - jump_pen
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
                        cand_type.append("bball_yolo")
                        prev_xy = (bcx, bcy)
                        direct_ball_hits += 1
                        continue

                # Secondary anchor ONLY when `basketball_yolo11s` explicitly detects `player-in-possession` / shooter!
                poss_players = [p for p in players_k if p.offense_action_bonus > 0.0]
                if poss_players:
                    best_pp = max(poss_players, key=lambda p: p.offense_action_bonus)
                    px = float(0.5 * (best_pp.box[0] + best_pp.box[2]))
                    py = float(best_pp.box[1] + 0.32 * (best_pp.box[3] - best_pp.box[1]))
                    if prev_xy is None or np.hypot(px - prev_xy[0], py - prev_xy[1]) <= 1.8 * median_ph:
                        cand_k.append(k)
                        cand_x.append(px)
                        cand_y.append(py)
                        cand_r.append(max(9.0, 0.075 * median_ph))
                        cand_cf.append(0.38)
                        cand_type.append("possession_lock")
                        prev_xy = (px, py)

            # 3. Reject isolated 1-frame outlier spikes (> 0.16 * orig_w away from local 5-anchor median!)
            if len(cand_k) >= 4:
                xs_arr = np.array(cand_x, dtype=np.float64)
                ys_arr = np.array(cand_y, dtype=np.float64)
                keep_mask = np.ones(len(cand_k), dtype=bool)
                max_spike = max(0.16 * orig_w, 1.45 * median_ph)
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
                    cand_type = [cand_type[i] for i in range(len(cand_type)) if keep_mask[i]]

            for k_i, r_i, cf_i, tp_i in zip(cand_k, cand_r, cand_cf, cand_type):
                samp_rad[k_i] = r_i
                samp_conf[k_i] = cf_i
                samp_src[k_i] = tp_i

            shot_seq = np.arange(s_pos, e_pos + 1, dtype=np.float64)
            if cand_k:
                ix = np.interp(shot_seq, np.array(cand_k, dtype=np.float64), np.array(cand_x))
                iy = np.interp(shot_seq, np.array(cand_k, dtype=np.float64), np.array(cand_y))
                if len(shot_seq) >= 3:
                    ix = _zero_phase_smooth(ix, alpha=0.38, passes=2)
                    iy = _zero_phase_smooth(iy, alpha=0.38, passes=2)
                max_samp_step = 0.032 * orig_w * max(1, scan_stride)
                samp_bx[s_pos : e_pos + 1] = _clamp_slew_rate(ix, max_step=max_samp_step)
                samp_by[s_pos : e_pos + 1] = _clamp_slew_rate(iy, max_step=max_samp_step)
                density = len(cand_k) / float(max(1, e_pos - s_pos + 1))
                shot_has_ball[s_pos : e_pos + 1] = float(np.clip(0.50 + density, 0.50, 1.0))
                for k in range(s_pos, e_pos + 1):
                    if samp_conf[k] == 0.0:
                        samp_conf[k] = 0.28
            else:
                # Dead-ball shot without ball detections -> smooth center hold & suppress peak selection
                shot_has_ball[s_pos : e_pos + 1] = 0.05

        # Vote on Offense Team vs. Defense Team using BOTH `player-in-possession` neural class AND ball proximity
        team_offense_votes = np.zeros(2, dtype=np.float64)
        for s_idx in range(n_samp):
            bx, by = samp_bx[s_idx], samp_by[s_idx]
            for _, det in sample_track_assignments[s_idx]:
                d0 = float(np.linalg.norm(det.lab - team_labs[0]))
                d1 = float(np.linalg.norm(det.lab - team_labs[1]))
                tid_team = 0 if d0 <= d1 else 1

                ph = max(20.0, det.box[3] - det.box[1])
                hx = 0.5 * (det.box[0] + det.box[2])
                hy = det.box[1] + 0.34 * ph
                dist_ball = float(np.hypot(bx - hx, by - hy))
                prox_vote = float(np.exp(-dist_ball / (0.35 * ph))) if dist_ball <= 0.72 * ph else 0.0
                # Neural `player-in-possession` / shooter bonus is weighted 2.5x!
                total_vote = (prox_vote * max(0.25, samp_conf[s_idx]) + 2.5 * det.offense_action_bonus) * shot_has_ball[s_idx]
                team_offense_votes[tid_team] += total_vote

        offense_team_idx = int(np.argmax(team_offense_votes))
        if swap_teams:
            offense_team_idx = 1 - offense_team_idx
        defense_team_idx = 1 - offense_team_idx

        off_color_name = _describe_bgr_jersey_color(team_bgrs[offense_team_idx])
        def_color_name = _describe_bgr_jersey_color(team_bgrs[defense_team_idx])
        if off_color_name == def_color_name:
            off_color_name = f"{off_color_name} (Offense)"
            def_color_name = f"{def_color_name} (Defense)"

        # Lock onto persistent Offense & Defense Tracklets near the ball per camera shot!
        onball_radius = 1.45 * median_ph
        samp_off_box: List[Optional[Tuple[float, float, float, float]]] = [None] * n_samp
        samp_def_box: List[Optional[Tuple[float, float, float, float]]] = [None] * n_samp
        samp_ibox = np.zeros((n_samp, 4), dtype=np.float64)
        samp_contact = np.zeros(n_samp, dtype=np.float64)
        samp_onball_cnt = np.zeros(n_samp, dtype=np.int32)
        samp_kin = np.zeros((n_samp, ROLE_KINEMATIC_DIM), dtype=np.float64)

        dt_sec = max(1.0 / fps, scan_stride / fps)

        for shot_i, (s_pos, e_pos) in enumerate(shot_sample_ranges):
            t_mgr = shot_trackers[shot_i]
            # Assign each persistent tracklet to Offense Team or Defense Team based on its mean LAB signature
            track_team: Dict[int, int] = {}
            for tr_id, tr in t_mgr.tracklets.items():
                d0 = float(np.linalg.norm(tr.mean_lab - team_labs[0]))
                d1 = float(np.linalg.norm(tr.mean_lab - team_labs[1]))
                track_team[tr_id] = 0 if d0 <= d1 else 1

            prev_off_tid: Optional[int] = None
            prev_def_tid: Optional[int] = None
            prev_off_center: Optional[Tuple[float, float]] = None
            prev_def_center: Optional[Tuple[float, float]] = None

            for s_idx in range(s_pos, e_pos + 1):
                bx, by = samp_bx[s_idx], samp_by[s_idx]
                assigns = sample_track_assignments[s_idx]

                near_all = [
                    (tr_id, det)
                    for tr_id, det in assigns
                    if np.hypot(0.5 * (det.box[0] + det.box[2]) - bx, (det.box[1] + 0.36 * (det.box[3] - det.box[1])) - by)
                    <= onball_radius
                ]
                samp_onball_cnt[s_idx] = len(near_all)

                # Score Offense tracklet candidates (strong hysteresis bonus `0.35 * median_ph` for keeping same track_id!)
                best_off: Optional[Tuple[int, _PlayerDetection]] = None
                best_off_cost = 1e9
                for tr_id, det in near_all:
                    if track_team.get(tr_id) != offense_team_idx:
                        continue
                    d_ball = float(np.hypot(0.5 * (det.box[0] + det.box[2]) - bx, (det.box[1] + 0.35 * (det.box[3] - det.box[1])) - by))
                    stay_bonus = 0.40 * median_ph if (prev_off_tid is not None and tr_id == prev_off_tid) else 0.0
                    poss_bonus = 0.35 * median_ph if det.offense_action_bonus > 0.0 else 0.0
                    cost = d_ball - stay_bonus - poss_bonus
                    if cost < best_off_cost:
                        best_off_cost = cost
                        best_off = (tr_id, det)

                best_def: Optional[Tuple[int, _PlayerDetection]] = None
                best_def_cost = 1e9
                for tr_id, det in near_all:
                    if track_team.get(tr_id) != defense_team_idx:
                        continue
                    d_ball = float(np.hypot(0.5 * (det.box[0] + det.box[2]) - bx, (det.box[1] + 0.35 * (det.box[3] - det.box[1])) - by))
                    stay_bonus = 0.40 * median_ph if (prev_def_tid is not None and tr_id == prev_def_tid) else 0.0
                    blk_bonus = 0.30 * median_ph if det.defense_block_bonus > 0.0 else 0.0
                    cost = d_ball - stay_bonus - blk_bonus
                    if cost < best_def_cost:
                        best_def_cost = cost
                        best_def = (tr_id, det)

                if best_off is None and near_all:
                    best_off = near_all[0]
                if best_def is None and len(near_all) >= 2:
                    for cand in near_all:
                        if best_off is None or cand[0] != best_off[0]:
                            best_def = cand
                            break

                off_box = best_off[1].box if best_off is not None else None
                def_box = best_def[1].box if best_def is not None else None
                prev_off_tid = best_off[0] if best_off is not None else prev_off_tid
                prev_def_tid = best_def[0] if best_def is not None else prev_def_tid

                samp_off_box[s_idx] = off_box
                samp_def_box[s_idx] = def_box

                # Strict Ball-Centered Watch Box (symmetric & smoothly sized around the ball!)
                half_w = 0.92 * median_ph
                half_h_up = 0.78 * median_ph
                half_h_dn = 1.08 * median_ph
                samp_ibox[s_idx] = [
                    float(np.clip(bx - half_w, 0, orig_w - 2)),
                    float(np.clip(by - half_h_up, 0, orig_h - 2)),
                    float(np.clip(bx + half_w, 2, orig_w)),
                    float(np.clip(by + half_h_dn, 2, orig_h)),
                ]

                norm_h = max(32.0, median_ph)
                if off_box is not None and def_box is not None:
                    ox, oy = 0.5 * (off_box[0] + off_box[2]), 0.5 * (off_box[1] + off_box[3])
                    dx, dy = 0.5 * (def_box[0] + def_box[2]), 0.5 * (def_box[1] + def_box[3])
                    off_ball_d = float(np.hypot(ox - bx, (off_box[1] + 0.34 * (off_box[3] - off_box[1])) - by) / norm_h)
                    def_ball_d = float(np.hypot(dx - bx, (def_box[1] + 0.34 * (def_box[3] - def_box[1])) - by) / norm_h)
                    iou_od = _box_iou(off_box, def_box)
                    sep_od = float(np.hypot(ox - dx, oy - dy) / norm_h)

                    vox = (ox - prev_off_center[0]) / (norm_h * dt_sec) if prev_off_center is not None else 0.0
                    voy = (oy - prev_off_center[1]) / (norm_h * dt_sec) if prev_off_center is not None else 0.0
                    vdx = (dx - prev_def_center[0]) / (norm_h * dt_sec) if prev_def_center is not None else 0.0
                    vdy = (dy - prev_def_center[1]) / (norm_h * dt_sec) if prev_def_center is not None else 0.0

                    off_speed = float(np.clip(np.hypot(vox, voy) / 4.0, 0.0, 2.0))
                    def_speed = float(np.clip(np.hypot(vdx, vdy) / 4.0, 0.0, 2.0))

                    u_vec = np.array([dx - ox, dy - oy], dtype=np.float64)
                    u_norm = float(np.linalg.norm(u_vec))
                    u_hat = (u_vec / u_norm) if u_norm > 1e-4 else np.array([1.0, 0.0])

                    rel_v = np.array([vox - vdx, voy - vdy], dtype=np.float64) / 4.0
                    closing_v = float(np.clip(np.dot(rel_v, u_hat), -1.5, 1.5))
                    def_stationary = float(np.exp(-2.8 * def_speed))
                    off_v_norm = float(np.hypot(vox, voy))
                    off_into_def = float(np.dot(np.array([vox, voy]) / off_v_norm, u_hat)) if off_v_norm > 0.12 else 0.0
                    apex_diff = float(np.clip((def_box[1] - off_box[1]) / norm_h, -1.0, 1.0))

                    # Geometric defaults for [10..15] (refined by YOLOv11-Pose during tube extraction!)
                    samp_kin[s_idx, :10] = [
                        float(np.clip(off_ball_d, 0.0, 2.0)),
                        float(np.clip(def_ball_d, 0.0, 2.0)),
                        iou_od,
                        float(np.clip(sep_od, 0.0, 2.5)),
                        off_speed,
                        def_speed,
                        closing_v,
                        def_stationary,
                        off_into_def,
                        apex_diff,
                    ]
                    samp_kin[s_idx, 10:16] = [
                        float(np.clip(sep_od * 0.75, 0.0, 2.0)),
                        float(np.clip(def_ball_d, 0.0, 2.0)),
                        float(np.clip(1.1 - sep_od, 0.0, 1.0)),
                        float(np.clip(1.0 - 0.35 * def_speed, 0.0, 1.0)),
                        float(np.clip(max(0.0, off_into_def) * iou_od, 0.0, 1.0)),
                        float(np.clip(iou_od * max(0.0, apex_diff + 0.3), 0.0, 1.0)),
                    ]

                    prox = float(np.clip(1.20 - 0.80 * sep_od, 0.0, 1.0))
                    ball_tight = float(np.clip(1.15 - 0.55 * (off_ball_d + def_ball_d), 0.0, 1.0))
                    samp_contact[s_idx] = float(
                        np.clip((0.45 * prox + 0.35 * ball_tight + 0.45 * iou_od) * shot_has_ball[s_idx], 0.0, 1.0)
                    )
                    prev_off_center = (ox, oy)
                    prev_def_center = (dx, dy)
                else:
                    samp_contact[s_idx] = 0.06 * shot_has_ball[s_idx]
                    prev_off_center = None
                    prev_def_center = None

        # Smooth boxes and contact scores per shot
        samp_arr = np.array(sampled_indices, dtype=np.int32)
        smooth_ibox = samp_ibox.copy()
        smooth_contact = _zero_phase_smooth(samp_contact, alpha=0.45, passes=1)

        def _interp_player_boxes(
            raw_boxes: List[Optional[Tuple[float, float, float, float]]],
            n_frames: int,
        ) -> List[Optional[Tuple[int, int, int, int]]]:
            out_full: List[Optional[Tuple[int, int, int, int]]] = [None] * n_frames
            for s_pos, e_pos in shot_sample_ranges:
                valid_k = [k for k in range(s_pos, e_pos + 1) if raw_boxes[k] is not None]
                if not valid_k:
                    continue
                f_start = shot_boundaries[shot_sample_ranges.index((s_pos, e_pos))][0]
                f_end = min(n_frames - 1, shot_boundaries[shot_sample_ranges.index((s_pos, e_pos))][1])
                if f_end < f_start:
                    continue
                vk_frames = np.array([sampled_indices[k] for k in valid_k], dtype=np.float64)
                vbox_arr = np.array([raw_boxes[k] for k in valid_k], dtype=np.float64)
                if len(valid_k) >= 3:
                    for c in range(4):
                        vbox_arr[:, c] = _zero_phase_smooth(vbox_arr[:, c], alpha=0.42, passes=1)
                target_f = np.arange(f_start, f_end + 1, dtype=np.float64)
                interp_cols = [np.interp(target_f, vk_frames, vbox_arr[:, c]) for c in range(4)]
                # Only populate frames within 0.45s of an actual player observation
                obs_mask = np.min(np.abs(target_f[:, None] - vk_frames[None, :]), axis=1) <= (0.45 * fps)
                for idx_local, f_abs in enumerate(range(f_start, f_end + 1)):
                    if obs_mask[idx_local]:
                        out_full[f_abs] = (
                            int(round(interp_cols[0][idx_local])),
                            int(round(interp_cols[1][idx_local])),
                            int(round(interp_cols[2][idx_local])),
                            int(round(interp_cols[3][idx_local])),
                        )
            return out_full

        for s_pos, e_pos in shot_sample_ranges:
            if (e_pos - s_pos + 1) >= 2:
                for col in range(4):
                    smooth_ibox[s_pos : e_pos + 1, col] = _zero_phase_smooth(
                        samp_ibox[s_pos : e_pos + 1, col], alpha=0.38, passes=2
                    )

        n_full = max(1, total_read)
        full_frames = np.arange(n_full, dtype=np.float64)
        samp_float = samp_arr.astype(np.float64)

        full_bx = np.interp(full_frames, samp_float, samp_bx)
        full_by = np.interp(full_frames, samp_float, samp_by)
        full_rad = np.interp(full_frames, samp_float, samp_rad)
        full_conf = np.interp(full_frames, samp_float, samp_conf)
        full_contact = np.interp(full_frames, samp_float, smooth_contact)
        full_ib = np.column_stack([np.interp(full_frames, samp_float, smooth_ibox[:, c]) for c in range(4)])
        full_kin = np.column_stack([np.interp(full_frames, samp_float, samp_kin[:, c]) for c in range(ROLE_KINEMATIC_DIM)])
        full_off_boxes = _interp_player_boxes(samp_off_box, n_full)
        full_def_boxes = _interp_player_boxes(samp_def_box, n_full)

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
                    interaction_box=(
                        int(round(full_ib[f_i, 0])),
                        int(round(full_ib[f_i, 1])),
                        int(round(full_ib[f_i, 2])),
                        int(round(full_ib[f_i, 3])),
                    ),
                    offense_box=full_off_boxes[f_i],
                    defense_box=full_def_boxes[f_i],
                    onball_players_count=int(samp_onball_cnt[s_ref]),
                    contact_score=float(full_contact[f_i]),
                    role_kinematics=tuple(float(x) for x in full_kin[f_i]),
                )
            )

        # Discover per-shot multi-angle peaks (for Replay Archive videos with 2-3 replay angles!)
        shot_peaks: List[Tuple[int, float]] = []
        for f_s, f_e in shot_boundaries:
            f_e_clamped = min(n_full - 1, f_e)
            if (f_e_clamped - f_s) < max(6, int(0.35 * fps)):
                continue
            seg = full_contact[f_s : f_e_clamped + 1]
            pk_local = int(np.argmax(seg))
            pk_f = f_s + pk_local
            shot_peaks.append((pk_f, float(full_contact[pk_f])))

        shot_peaks.sort(key=lambda item: item[1], reverse=True)

        active_lo = max(start_frame, int(0.03 * n_full))
        active_hi = max(active_lo + 1, min(n_full, int(0.97 * n_full)))
        search_slice = full_contact[active_lo:active_hi]
        peak_frame_idx = (active_lo + int(np.argmax(search_slice))) if len(search_slice) > 0 else 0
        if shot_peaks and shot_peaks[0][1] > float(full_contact[peak_frame_idx]):
            peak_frame_idx = shot_peaks[0][0]

        return VideoTrackingResult(
            video_path=str(vpath),
            total_frames=n_full,
            fps=fps,
            width=orig_w,
            height=orig_h,
            peak_frame_idx=peak_frame_idx,
            peak_timestamp_sec=float(peak_frame_idx / fps),
            peak_contact_score=float(full_contact[peak_frame_idx]),
            ball_detection_rate=float(direct_ball_hits / max(1, n_samp)),
            median_player_height=median_ph,
            offense_team_color=off_color_name,
            defense_team_color=def_color_name,
            team_separation_confidence=team_sep_conf,
            shot_boundaries=shot_boundaries,
            shot_peaks=shot_peaks,
            frame_tracks=frame_tracks,
        )

    def select_multi_angle_peaks(
        self,
        track_result: VideoTrackingResult,
        max_angles: int = 2,
        min_contact_score: float = 0.14,
    ) -> List[int]:
        """Return up to `max_angles` distinct camera-angle peak frame indices for Replay Archive clips."""
        chosen = [pk for pk, sc in track_result.shot_peaks if sc >= min_contact_score][: max(1, max_angles)]
        if not chosen:
            return [track_result.peak_frame_idx]
        return chosen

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

    def _refine_pose_contact_on_crops(
        self,
        cropped_rgb_frames: List[np.ndarray],
        base_kin: np.ndarray,
    ) -> np.ndarray:
        """
        Run `YOLOv11-Pose` in one micro-batch over the 16 ball-focused crops (`H x W x 3`)
        to populate exact 2-player skeletal contact features `[10..15]`:
          [10] def_wrist_to_off_arm_dist
          [11] def_wrist_to_ball_dist
          [12] torso_hip_penetration
          [13] defender_verticality_cos
          [14] offense_elbow_push_ext
          [15] lower_body_landing_intrusion
        """
        pose_model = self._ensure_pose_yolo()
        if pose_model is None or not cropped_rgb_frames:
            return base_kin

        out_kin = base_kin.copy()
        crop_h, crop_w = cropped_rgb_frames[0].shape[:2]
        norm_s = float(max(32, crop_h))
        ball_xy = np.array([0.50 * crop_w, 0.44 * crop_h], dtype=np.float64)

        try:
            bgr_list = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in cropped_rgb_frames]
            results = pose_model.predict(
                bgr_list,
                conf=0.25,
                imgsz=max(224, min(320, crop_h)),
                device=self.profile.device,
                verbose=False,
                **self._cuda_predict_kwargs(),
            )

            for t_i, res in enumerate(results):
                if res.keypoints is None or res.boxes is None or len(res.boxes) < 2:
                    continue
                kpts = res.keypoints.xy.detach().cpu().numpy()  # (N, 17, 2)
                if kpts.shape[0] < 2 or kpts.shape[1] < 17:
                    continue

                # Pick the 2 skeletons closest to the centered basketball (0=Offense handler, 1=Defender)
                dists = []
                for p_i in range(kpts.shape[0]):
                    valid_pts = kpts[p_i][kpts[p_i, :, 0] > 1.0]
                    if len(valid_pts) == 0:
                        continue
                    c_pt = valid_pts.mean(axis=0)
                    dists.append((float(np.linalg.norm(c_pt - ball_xy)), p_i))
                if len(dists) < 2:
                    continue
                dists.sort(key=lambda x: x[0])
                off_kp = kpts[dists[0][1]]
                def_kp = kpts[dists[1][1]]

                # Wrists (9,10) & Elbows (7,8)
                def_wrists = def_kp[[9, 10]]
                off_arms = off_kp[[7, 8, 9, 10]]
                valid_dw = def_wrists[def_wrists[:, 0] > 1.0]
                valid_oa = off_arms[off_arms[:, 0] > 1.0]
                if len(valid_dw) > 0 and len(valid_oa) > 0:
                    pw_d = np.linalg.norm(valid_dw[:, None, :] - valid_oa[None, :, :], axis=-1).min() / norm_s
                    out_kin[t_i, 10] = float(np.clip(pw_d, 0.0, 2.0))
                if len(valid_dw) > 0:
                    wb_d = np.linalg.norm(valid_dw - ball_xy[None, :], axis=-1).min() / norm_s
                    out_kin[t_i, 11] = float(np.clip(wb_d, 0.0, 2.0))

                # Torso/hip centers (shoulders 5,6 + hips 11,12)
                off_torso = off_kp[[5, 6, 11, 12]]
                def_torso = def_kp[[5, 6, 11, 12]]
                vot = off_torso[off_torso[:, 0] > 1.0]
                vdt = def_torso[def_torso[:, 0] > 1.0]
                if len(vot) > 0 and len(vdt) > 0:
                    t_dist = float(np.linalg.norm(vot.mean(axis=0) - vdt.mean(axis=0)) / norm_s)
                    out_kin[t_i, 12] = float(np.clip(1.0 - 1.6 * t_dist, 0.0, 1.0))

                # Defender verticality cosine (mid-hip -> mid-shoulder/wrist vs straight up [0, -1])
                d_hips = def_kp[[11, 12]]
                d_shld = def_kp[[5, 6]]
                if np.all(d_hips[:, 0] > 1.0) and np.all(d_shld[:, 0] > 1.0):
                    axis_v = d_shld.mean(axis=0) - d_hips.mean(axis=0)
                    anorm = float(np.linalg.norm(axis_v))
                    if anorm > 2.0:
                        vert_cos = float(-axis_v[1] / anorm)
                        out_kin[t_i, 13] = float(np.clip(vert_cos, 0.0, 1.0))

                # Offense elbow push-off extension toward defender torso
                off_elbows = off_kp[[7, 8]]
                voe = off_elbows[off_elbows[:, 0] > 1.0]
                if len(voe) > 0 and len(vdt) > 0:
                    ed_dist = np.linalg.norm(voe - vdt.mean(axis=0)[None, :], axis=-1).min() / norm_s
                    out_kin[t_i, 14] = float(np.clip(1.0 - 2.0 * ed_dist, 0.0, 1.0))

                # Lower-body landing zone intrusion (ankles 15,16)
                o_ank = off_kp[[15, 16]]
                d_ank = def_kp[[15, 16]]
                voa_f = o_ank[o_ank[:, 0] > 1.0]
                vda_f = d_ank[d_ank[:, 0] > 1.0]
                if len(voa_f) > 0 and len(vda_f) > 0:
                    adist = np.linalg.norm(voa_f[:, None, :] - vda_f[None, :, :], axis=-1).min() / norm_s
                    out_kin[t_i, 15] = float(np.clip(1.0 - 2.2 * adist, 0.0, 1.0))
        except Exception as exc:
            logger.debug("Pose refinement skipped on batch: %s", exc)

        return out_kin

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
        """
        Extract BOTH the stabilized ball-focused `(3, T, H, W)` `uint8` RGB tube AND the
        `(T, 16)` `float32` Offense/Defense Role + `YOLOv11-Pose` 2-player contact tensor.
        """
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
        min_dim = min(orig_w, orig_h)
        crop_side = int(round(np.clip(2.00 * track_result.median_player_height, 0.26 * min_dim, 0.80 * min_dim)))
        half_side = crop_side // 2

        # Smooth crop center across the 16 tube frames so the crop camera itself has zero micro-jitter
        raw_cx = np.array([track_result.frame_tracks[int(i)].ball_xy[0] for i in target_indices], dtype=np.float64)
        raw_cy = np.array(
            [track_result.frame_tracks[int(i)].ball_xy[1] + 0.06 * crop_side for i in target_indices],
            dtype=np.float64,
        )
        if len(raw_cx) >= 3:
            raw_cx = _zero_phase_smooth(raw_cx, alpha=0.40, passes=2)
            raw_cy = _zero_phase_smooth(raw_cy, alpha=0.40, passes=2)

        cropped_frames: List[np.ndarray] = []
        base_kin = np.array(
            [track_result.frame_tracks[int(i)].role_kinematics for i in target_indices],
            dtype=np.float32,
        )

        for idx_pos, f_idx in enumerate(target_indices):
            rgb = decoded_rgb.get(int(f_idx), last_valid_rgb)
            cx = raw_cx[idx_pos]
            cy = raw_cy[idx_pos]

            x1 = int(round(np.clip(cx - half_side, 0, max(0, orig_w - crop_side))))
            y1 = int(round(np.clip(cy - half_side, 0, max(0, orig_h - crop_side))))
            x2 = min(orig_w, x1 + crop_side)
            y2 = min(orig_h, y1 + crop_side)

            patch = rgb[y1:y2, x1:x2]
            if patch.size == 0:
                patch = rgb
            resized = cv2.resize(patch, (spatial, spatial), interpolation=cv2.INTER_LINEAR)
            cropped_frames.append(resized)

        if run_pose:
            refined_kin = self._refine_pose_contact_on_crops(cropped_frames, base_kin)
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
