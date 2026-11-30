"""Ball-Focused YOLO Tracker + Jersey-Clustered Offense/Defense Team Analyzer."""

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
    """Per-frame ball focus, Offense/Defense player boxes, and role-aware kinematics."""

    frame_idx: int
    timestamp_sec: float
    ball_xy: Tuple[float, float]
    ball_radius: float
    ball_conf: float
    ball_source: str  # 'yolo' | 'in_hand_hsv' | 'ball_anchor_interp'
    interaction_box: Tuple[int, int, int, int]  # Tight on-ball focus zone around ball
    offense_box: Optional[Tuple[int, int, int, int]] = None  # Ball-handler / shooter
    defense_box: Optional[Tuple[int, int, int, int]] = None  # Primary on-ball defender
    onball_players_count: int = 0
    contact_score: float = 0.0
    role_kinematics: Tuple[float, ...] = field(default_factory=lambda: (0.0,) * ROLE_KINEMATIC_DIM)


@dataclass
class VideoTrackingResult:
    """Full-clip ball focus trajectory, Offense vs. Defense team assignment, and peak contest."""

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
    frame_tracks: List[FrameBallTrack] = field(default_factory=list)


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


def _bidirectional_ema(values: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Zero-phase forward-backward exponential moving average smoothing."""
    if len(values) <= 1:
        return values.copy()
    fwd = np.empty_like(values, dtype=np.float64)
    bwd = np.empty_like(values, dtype=np.float64)
    fwd[0] = values[0]
    for i in range(1, len(values)):
        fwd[i] = alpha * values[i] + (1.0 - alpha) * fwd[i - 1]
    bwd[-1] = values[-1]
    for i in range(len(values) - 2, -1, -1):
        bwd[i] = alpha * values[i] + (1.0 - alpha) * bwd[i + 1]
    return 0.5 * (fwd + bwd)


def _describe_bgr_jersey_color(bgr: np.ndarray) -> str:
    """Convert a mean BGR jersey vector `[B, G, R]` into a human-readable team color name."""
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
    """
    Sample upper-torso jersey color in CIE LAB + BGR and detect whether the person wears a
    referee uniform (low-saturation mid-grey shirt + dark black slacks).
    """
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

    # Check lower-body pants region to spot NBA officials (grey top + black long pants)
    px1 = int(np.clip(x1 + 0.28 * pw, 0, fw - 2))
    px2 = int(np.clip(x2 - 0.28 * pw, px1 + 1, fw))
    py1 = int(np.clip(y1 + 0.56 * ph, 0, fh - 2))
    py2 = int(np.clip(y1 + 0.82 * ph, py1 + 1, fh))
    pants = frame_bgr[py1:py2, px1:px2]

    chroma = float(np.hypot(med_lab[1] - 128.0, med_lab[2] - 128.0))
    is_referee_like = False
    if pants.size > 0:
        pants_v = float(np.median(pants))
        if chroma < 9.5 and 85.0 <= med_lab[0] <= 175.0 and pants_v < 48.0:
            is_referee_like = True

    return med_lab, med_bgr, is_referee_like


def _kmeans_2_teams(
    lab_samples: np.ndarray,
    bgr_samples: np.ndarray,
    iters: int = 12,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Deterministic 2-Means clustering separating Team 0 and Team 1 jersey colors in CIE LAB space.
    Returns `(centers_lab [2,3], centers_bgr [2,3], separation_confidence)`.
    """
    if len(lab_samples) < 2:
        c_lab = np.array([[200.0, 128.0, 128.0], [70.0, 140.0, 110.0]], dtype=np.float64)
        c_bgr = np.array([[220.0, 220.0, 220.0], [180.0, 70.0, 40.0]], dtype=np.float64)
        return c_lab, c_bgr, 0.25

    # Initialize centroids with the lightest and darkest jersey observations (Home vs Away contrast)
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
    lab_dist = float(np.linalg.norm(c0 - c1))
    sep_conf = float(np.clip(lab_dist / 45.0, 0.15, 1.0))
    return np.stack([c0, c1], axis=0), np.stack([bgr0, bgr1], axis=0), sep_conf


def _detect_in_hand_basketball(
    frame_bgr: np.ndarray,
    players: List[Tuple[float, float, float, float, float]],
    scale_x: float,
    scale_y: float,
) -> Optional[Tuple[float, float, float, float, float]]:
    """
    Secondary basketball cue: when COCO `sports ball` misses a ball tucked inside a player's
    gather/dribble, search strictly inside player hand/torso zones for an orange/leather sphere.
    """
    if not players:
        return None
    fh, fw = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # NBA Spalding/Wilson leather orange-brown hue & saturation range
    ball_mask = cv2.inRange(hsv, np.array([4, 95, 75]), np.array([23, 255, 255]))

    best_cand: Optional[Tuple[float, float, float, float, float]] = None
    best_score = 0.0

    for p in players:
        px1 = int(np.clip(round(p[0] / scale_x - 0.10 * (p[2] - p[0]) / scale_x), 0, fw - 2))
        px2 = int(np.clip(round(p[2] / scale_x + 0.10 * (p[2] - p[0]) / scale_x), px1 + 2, fw))
        py1 = int(np.clip(round(p[1] / scale_y - 0.12 * (p[3] - p[1]) / scale_y), 0, fh - 2))
        py2 = int(np.clip(round((p[1] + 0.65 * (p[3] - p[1])) / scale_y), py1 + 2, fh))

        sub = ball_mask[py1:py2, px1:px2]
        if sub.size == 0:
            continue
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        p_h_small = max(12.0, (p[3] - p[1]) / scale_y)
        min_r = max(3.0, 0.045 * p_h_small)
        max_r = max(min_r + 2.0, 0.19 * p_h_small)

        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < np.pi * (min_r**2) * 0.55:
                continue
            rx, ry, rw, rh = cv2.boundingRect(c)
            rad = 0.5 * max(rw, rh)
            if not (min_r <= rad <= max_r):
                continue
            aspect = rw / max(1.0, float(rh))
            if not (0.55 <= aspect <= 1.80):
                continue
            perim = max(1.0, float(cv2.arcLength(c, True)))
            circularity = float(4.0 * np.pi * area / (perim * perim))
            if circularity < 0.42:
                continue
            score = circularity * min(1.0, area / (np.pi * (0.09 * p_h_small) ** 2))
            if score > best_score:
                best_score = score
                bx1 = (px1 + rx) * scale_x
                by1 = (py1 + ry) * scale_y
                bx2 = (px1 + rx + rw) * scale_x
                by2 = (py1 + ry + rh) * scale_y
                best_cand = (bx1, by1, bx2, by2, float(np.clip(0.28 + 0.35 * score, 0.25, 0.58)))

    return best_cand


class BallCentricTracker:
    """
    Strictly Ball-Focused Tracker + Offense/Defense Team Classifier:
      1. Locks onto the basketball continuously (YOLO `sports ball` + in-hand leather HSV + shot-anchored interpolation).
      2. Separates court players into Offense Team vs. Defense Team via CIE LAB jersey clustering + ball-possession voting.
      3. Crops tight ball-centered `(3, T, H, W)` RGB tubes and computes `(T, 10)` Offense/Defense role kinematics.
    """

    def __init__(self, profile: HardwareProfile, allow_heuristic_fallback: bool = True) -> None:
        self.profile = profile
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self._yolo: Any = None
        self._load_attempted: bool = False

    def _ensure_yolo(self) -> Any:
        if self._load_attempted:
            return self._yolo
        self._load_attempted = True

        try:
            from ultralytics import YOLO

            candidates = [
                Path(self.profile.resolve_yolo_weights()),
                WEIGHTS_DIR / "yolo11n.pt",
                PROJECT_ROOT / "yolo11n.pt",
                PROJECT_ROOT.parent / "yolo11n.pt",
            ]
            chosen_path: Optional[str] = None
            for cand in candidates:
                if cand.exists() and cand.stat().st_size > 100_000:
                    chosen_path = str(cand)
                    break
            if chosen_path is None:
                chosen_path = self.profile.resolve_yolo_weights()

            self._yolo = YOLO(chosen_path)
            logger.info("Loaded YOLO detector from %s", chosen_path)
        except Exception as exc:
            if not self.allow_heuristic_fallback:
                raise
            logger.warning("YOLO unavailable (%s); falling back to HSV ball/player heuristic.", exc)
            self._yolo = None

        return self._yolo

    def _detect_batch(
        self,
        frames_bgr: List[np.ndarray],
        orig_w: int,
        orig_h: int,
    ) -> List[Tuple[List[Tuple[float, float, float, float, float]], List[Tuple[float, float, float, float, float]]]]:
        yolo = self._ensure_yolo()
        batch_out: List[
            Tuple[List[Tuple[float, float, float, float, float]], List[Tuple[float, float, float, float, float]]]
        ] = []

        if yolo is not None:
            h_in, w_in = frames_bgr[0].shape[:2]
            sx = orig_w / max(1.0, float(w_in))
            sy = orig_h / max(1.0, float(h_in))

            extra_kwargs: Dict[str, Any] = {}
            if self.profile.amp_fp16 and self.profile.device.startswith("cuda"):
                try:
                    from ultralytics.cfg import DEFAULT_CFG_DICT

                    if "quantize" in DEFAULT_CFG_DICT:
                        extra_kwargs["quantize"] = 16
                    else:
                        extra_kwargs["half"] = True
                except Exception:
                    extra_kwargs["quantize"] = 16

            results = yolo.predict(
                frames_bgr,
                classes=[COCO_PERSON_CLASS_ID, COCO_SPORTS_BALL_CLASS_ID],
                conf=0.06,
                iou=0.50,
                imgsz=self.profile.yolo_imgsz,
                device=self.profile.device,
                verbose=False,
                **extra_kwargs,
            )

            for frm_idx, res in enumerate(results):
                players: List[Tuple[float, float, float, float, float]] = []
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

                        if cid == COCO_PERSON_CLASS_ID and cf >= 0.28:
                            if (
                                0.08 * orig_h <= bh <= 0.75 * orig_h
                                and y2 >= 0.26 * orig_h
                                and y1 <= 0.86 * orig_h
                                and (bh / bw) >= 0.72
                            ):
                                players.append((x1, y1, x2, y2, float(cf)))
                        elif cid == COCO_SPORTS_BALL_CLASS_ID and cf >= 0.06:
                            aspect = bw / bh
                            if (
                                0.007 * orig_h <= max(bw, bh) <= 0.14 * orig_h
                                and 0.45 <= aspect <= 2.15
                                and 0.02 * orig_h <= 0.5 * (y1 + y2) <= 0.92 * orig_h
                            ):
                                # Low-confidence balls (0.06..0.14) must be near an active court player
                                if cf >= 0.14 or any(
                                    np.hypot(0.5 * (x1 + x2) - 0.5 * (p[0] + p[2]), 0.5 * (y1 + y2) - (p[1] + 0.35 * (p[3] - p[1])))
                                    <= 0.95 * (p[3] - p[1])
                                    for p in players
                                ):
                                    balls.append((x1, y1, x2, y2, float(cf)))

                # If YOLO missed the ball on this frame, check player hand zones for the orange basketball
                if not balls and players:
                    hsv_ball = _detect_in_hand_basketball(frames_bgr[frm_idx], players, scale_x=sx, scale_y=sy)
                    if hsv_ball is not None:
                        balls.append(hsv_ball)

                batch_out.append((players, balls))
            return batch_out

        # Fallback for airgapped synthetic tests
        for frm in frames_bgr:
            h_in, w_in = frm.shape[:2]
            sx = orig_w / max(1.0, float(w_in))
            sy = orig_h / max(1.0, float(h_in))
            hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
            orange_mask = cv2.inRange(hsv, np.array([4, 95, 75]), np.array([24, 255, 255]))
            cnts, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            balls = []
            for c in cnts:
                rx, ry, rw, rh = cv2.boundingRect(c)
                if rw * rh >= 20:
                    balls.append((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy, 0.55))

            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            _, p_mask = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
            p_cnts, _ = cv2.findContours(p_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            players = []
            for c in p_cnts:
                rx, ry, rw, rh = cv2.boundingRect(c)
                if rh > rw and rh >= 0.10 * h_in:
                    players.append((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy, 0.50))
            batch_out.append((players, balls))

        return batch_out

    def analyze_video(self, video_path: str | Path) -> VideoTrackingResult:
        """
        1. Scans video, detects camera cuts, and locks onto confirmed basketball detections.
        2. Clusters player jersey colors into Team 0 vs. Team 1 and determines which team is
           OFFENSE (ball possession) vs. DEFENSE (on-ball contesting team).
        3. Computes 10-D Offense/Defense kinematics and selects the peak ON-BALL contest frame.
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

        max_frames_cap = int(round(self.profile.max_live_play_sec * fps))
        scan_stride = max(1, int(round(fps / max(1.0, self.profile.scan_fps))))
        down_w = min(orig_w, max(640, self.profile.yolo_imgsz))
        down_h = max(2, int(round(orig_h * (down_w / max(1, orig_w)))))
        scale_x = orig_w / float(down_w)
        scale_y = orig_h / float(down_h)

        sampled_indices: List[int] = []
        sampled_frames: List[np.ndarray] = []
        sampled_hists: List[np.ndarray] = []

        frame_idx = 0
        total_read = 0
        while True:
            if max_frames_cap > 0 and frame_idx >= max_frames_cap:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            total_read += 1
            if frame_idx % scan_stride == 0:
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
            raise RuntimeError(f"Video {vpath} yielded zero readable frames.")

        # Detect camera-cut shot boundaries
        cut_positions: List[int] = [0]
        for i in range(1, len(sampled_hists)):
            corr = float(cv2.compareHist(sampled_hists[i - 1], sampled_hists[i], cv2.HISTCMP_CORREL))
            if corr < 0.55:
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

        # Run YOLO + in-hand ball detection across sampled frames
        all_detections: List[
            Tuple[List[Tuple[float, float, float, float, float]], List[Tuple[float, float, float, float, float]]]
        ] = []
        bsize = max(1, self.profile.yolo_batch_size)
        for start in range(0, len(sampled_frames), bsize):
            chunk = sampled_frames[start : start + bsize]
            all_detections.extend(self._detect_batch(chunk, orig_w=orig_w, orig_h=orig_h))

        player_heights = [
            (p[3] - p[1]) for players, _ in all_detections for p in players if (p[3] - p[1]) > 20.0
        ]
        median_ph = float(np.median(player_heights)) if player_heights else float(0.28 * orig_h)

        # Extract jersey LAB/BGR signatures for every detected player & cluster into 2 teams globally
        per_sample_player_teams: List[List[Tuple[Tuple[float, float, float, float, float], np.ndarray, bool]]] = []
        all_lab_list: List[np.ndarray] = []
        all_bgr_list: List[np.ndarray] = []

        for s_idx, (players, _) in enumerate(all_detections):
            frm_small = sampled_frames[s_idx]
            p_entries: List[Tuple[Tuple[float, float, float, float, float], np.ndarray, bool]] = []
            for p in players:
                lab, bgr, is_ref = _extract_jersey_signature(frm_small, p[:4], scale_x=scale_x, scale_y=scale_y)
                # Only treat as referee if at least 3 people are visible so 1v1 demos never drop a player
                ref_flag = bool(is_ref and len(players) >= 3)
                p_entries.append((p, lab, ref_flag))
                if not ref_flag:
                    all_lab_list.append(lab)
                    all_bgr_list.append(bgr)
            per_sample_player_teams.append(p_entries)

        if len(all_lab_list) >= 2:
            team_labs, team_bgrs, team_sep_conf = _kmeans_2_teams(
                np.stack(all_lab_list, axis=0),
                np.stack(all_bgr_list, axis=0),
            )
        else:
            team_labs = np.array([[200.0, 128.0, 128.0], [70.0, 140.0, 110.0]], dtype=np.float64)
            team_bgrs = np.array([[220.0, 220.0, 220.0], [180.0, 70.0, 40.0]], dtype=np.float64)
            team_sep_conf = 0.20

        # Two-Pass Shot-Anchored Ball Tracking (strictly locks onto real ball anchors!)
        n_samp = len(sampled_indices)
        samp_bx = np.full(n_samp, 0.5 * orig_w, dtype=np.float64)
        samp_by = np.full(n_samp, 0.48 * orig_h, dtype=np.float64)
        samp_rad = np.full(n_samp, max(9.0, 0.075 * median_ph), dtype=np.float64)
        samp_conf = np.zeros(n_samp, dtype=np.float64)
        samp_src: List[str] = ["ball_anchor_interp"] * n_samp
        shot_has_ball = np.zeros(n_samp, dtype=np.float64)

        direct_ball_hits = 0
        for s_pos, e_pos in shot_sample_ranges:
            anchor_idxs: List[int] = []
            anchor_xs: List[float] = []
            anchor_ys: List[float] = []

            prev_anchor_xy: Optional[Tuple[float, float]] = None
            for k in range(s_pos, e_pos + 1):
                players, balls = all_detections[k]
                if not balls:
                    continue
                # Score ball candidates by confidence + continuity with prior ball anchor + player hand proximity
                best_b = None
                best_b_score = -1e9
                for b in balls:
                    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                    cont_pen = 0.0
                    if prev_anchor_xy is not None:
                        step_d = float(np.hypot(bcx - prev_anchor_xy[0], bcy - prev_anchor_xy[1]))
                        cont_pen = step_d / max(60.0, 3.0 * median_ph)
                    hand_bonus = 0.25 if any(
                        np.hypot(bcx - 0.5 * (p[0] + p[2]), bcy - (p[1] + 0.34 * (p[3] - p[1]))) <= 0.85 * (p[3] - p[1])
                        for p in players
                    ) else 0.0
                    sc = float(b[4]) * 2.2 + hand_bonus - cont_pen
                    if sc > best_b_score:
                        best_b_score = sc
                        best_b = b

                if best_b is not None:
                    bcx = float(np.clip(0.5 * (best_b[0] + best_b[2]), 0.03 * orig_w, 0.97 * orig_w))
                    bcy = float(np.clip(0.5 * (best_b[1] + best_b[3]), 0.03 * orig_h, 0.94 * orig_h))
                    anchor_idxs.append(k)
                    anchor_xs.append(bcx)
                    anchor_ys.append(bcy)
                    prev_anchor_xy = (bcx, bcy)
                    samp_rad[k] = max(8.0, 0.5 * max(best_b[2] - best_b[0], best_b[3] - best_b[1]))
                    samp_conf[k] = float(best_b[4])
                    samp_src[k] = "yolo" if best_b[4] >= 0.30 else "in_hand_hsv"
                    direct_ball_hits += 1

            shot_indices = np.arange(s_pos, e_pos + 1, dtype=np.float64)
            if anchor_idxs:
                # Interpolate strictly between confirmed ball positions in this camera shot!
                interp_x = np.interp(shot_indices, np.array(anchor_idxs, dtype=np.float64), np.array(anchor_xs))
                interp_y = np.interp(shot_indices, np.array(anchor_idxs, dtype=np.float64), np.array(anchor_ys))
                if len(shot_indices) >= 3:
                    interp_x = _bidirectional_ema(interp_x, alpha=0.52)
                    interp_y = _bidirectional_ema(interp_y, alpha=0.52)
                samp_bx[s_pos : e_pos + 1] = interp_x
                samp_by[s_pos : e_pos + 1] = interp_y
                shot_ball_density = len(anchor_idxs) / float(max(1, e_pos - s_pos + 1))
                shot_has_ball[s_pos : e_pos + 1] = float(np.clip(0.45 + shot_ball_density, 0.45, 1.0))
                for k in range(s_pos, e_pos + 1):
                    if samp_conf[k] == 0.0:
                        samp_conf[k] = 0.30
            else:
                # Camera shot has ZERO ball detections (e.g. dead-ball referee closeup) -> mark low priority
                for k in range(s_pos, e_pos + 1):
                    players, _ = all_detections[k]
                    if players:
                        samp_bx[k] = float(np.median([0.5 * (p[0] + p[2]) for p in players]))
                        samp_by[k] = float(np.median([p[1] + 0.35 * (p[3] - p[1]) for p in players]))
                shot_has_ball[s_pos : e_pos + 1] = 0.10

        # Vote on which jersey cluster possesses the ball -> OFFENSE Team vs. DEFENSE Team!
        team_possession_votes = np.zeros(2, dtype=np.float64)
        sample_team_players: List[Dict[int, List[Tuple[float, float, float, float, float]]]] = []

        for s_idx in range(n_samp):
            bx, by = samp_bx[s_idx], samp_by[s_idx]
            by_team: Dict[int, List[Tuple[float, float, float, float, float]]] = {0: [], 1: []}
            non_refs = [entry for entry in per_sample_player_teams[s_idx] if not entry[2]]
            if not non_refs:
                non_refs = per_sample_player_teams[s_idx]

            for p_box, lab, _ in non_refs:
                d0 = float(np.linalg.norm(lab - team_labs[0]))
                d1 = float(np.linalg.norm(lab - team_labs[1]))
                tid = 0 if d0 <= d1 else 1
                by_team[tid].append(p_box)

                # Ball-in-hand / gather proximity vote weighted by ball confidence
                ph = max(20.0, p_box[3] - p_box[1])
                hand_x = 0.5 * (p_box[0] + p_box[2])
                hand_y = p_box[1] + 0.34 * ph
                dist_hand = float(np.hypot(bx - hand_x, by - hand_y))
                if dist_hand <= 0.72 * ph:
                    vote_w = float(np.exp(-dist_hand / (0.35 * ph))) * max(0.20, samp_conf[s_idx]) * shot_has_ball[s_idx]
                    team_possession_votes[tid] += vote_w

            sample_team_players.append(by_team)

        offense_tid = int(np.argmax(team_possession_votes))
        defense_tid = 1 - offense_tid
        off_color_name = _describe_bgr_jersey_color(team_bgrs[offense_tid])
        def_color_name = _describe_bgr_jersey_color(team_bgrs[defense_tid])
        if off_color_name == def_color_name:
            off_color_name = f"{off_color_name} (Ball)"
            def_color_name = f"{def_color_name} (Contest)"

        # Per-sample Offense handler, Defense contester, Tight On-Ball Box, and 10-D Role Kinematics
        onball_radius = 1.45 * median_ph
        samp_off_box: List[Optional[Tuple[float, float, float, float]]] = [None] * n_samp
        samp_def_box: List[Optional[Tuple[float, float, float, float]]] = [None] * n_samp
        samp_ibox = np.zeros((n_samp, 4), dtype=np.float64)
        samp_contact = np.zeros(n_samp, dtype=np.float64)
        samp_onball_cnt = np.zeros(n_samp, dtype=np.int32)
        samp_kin = np.zeros((n_samp, ROLE_KINEMATIC_DIM), dtype=np.float64)

        prev_off_center: Optional[Tuple[float, float]] = None
        prev_def_center: Optional[Tuple[float, float]] = None
        dt_sec = max(1.0 / fps, scan_stride / fps)

        for s_idx in range(n_samp):
            if sampled_indices[s_idx] in {b[0] for b in shot_boundaries}:
                prev_off_center = None
                prev_def_center = None

            bx, by = samp_bx[s_idx], samp_by[s_idx]
            by_team = sample_team_players[s_idx]

            def _closest_to_ball(
                cands: List[Tuple[float, float, float, float, float]],
                max_r: float,
            ) -> Optional[Tuple[float, float, float, float, float]]:
                best_p = None
                best_d = max_r
                for p in cands:
                    pcx = 0.5 * (p[0] + p[2])
                    pcy = p[1] + 0.36 * (p[3] - p[1])
                    d = float(np.hypot(pcx - bx, pcy - by))
                    if d <= best_d:
                        best_d = d
                        best_p = p
                return best_p

            off_p = _closest_to_ball(by_team[offense_tid], onball_radius)
            def_p = _closest_to_ball(by_team[defense_tid], onball_radius)

            # Fallback if both players in a tight scrum mapped to the same cluster on a blurry frame
            all_near = [
                p
                for p in (by_team[0] + by_team[1])
                if np.hypot(0.5 * (p[0] + p[2]) - bx, (p[1] + 0.36 * (p[3] - p[1])) - by) <= onball_radius
            ]
            all_near.sort(key=lambda p: np.hypot(0.5 * (p[0] + p[2]) - bx, (p[1] + 0.36 * (p[3] - p[1])) - by))
            samp_onball_cnt[s_idx] = len(all_near)

            if off_p is None and len(all_near) >= 1:
                off_p = all_near[0]
            if def_p is None and len(all_near) >= 2:
                for cand in all_near:
                    if off_p is None or cand is not off_p:
                        def_p = cand
                        break

            if off_p is not None:
                samp_off_box[s_idx] = off_p[:4]
            if def_p is not None:
                samp_def_box[s_idx] = def_p[:4]

            # Tight Ball-Focused Watch Zone (clamped around the ball so it NEVER drifts off-ball!)
            max_half_box = 1.05 * median_ph
            pts_x = [bx - 2.2 * samp_rad[s_idx], bx + 2.2 * samp_rad[s_idx]]
            pts_y = [by - 2.2 * samp_rad[s_idx], by + 2.8 * samp_rad[s_idx]]
            for p_sel in (off_p, def_p):
                if p_sel is not None:
                    pts_x.extend([max(bx - max_half_box, p_sel[0]), min(bx + max_half_box, p_sel[2])])
                    pts_y.extend([max(by - max_half_box, p_sel[1]), min(by + 1.25 * max_half_box, p_sel[3])])

            pad = 0.06 * median_ph
            samp_ibox[s_idx] = [
                float(np.clip(min(pts_x) - pad, 0, orig_w - 2)),
                float(np.clip(min(pts_y) - pad, 0, orig_h - 2)),
                float(np.clip(max(pts_x) + pad, 2, orig_w)),
                float(np.clip(max(pts_y) + pad, 2, orig_h)),
            ]

            # Compute 10-D Offense vs. Defense Role Kinematics + On-Ball Contact Score
            norm_h = max(32.0, median_ph)
            if off_p is not None and def_p is not None:
                ox, oy = 0.5 * (off_p[0] + off_p[2]), 0.5 * (off_p[1] + off_p[3])
                dx, dy = 0.5 * (def_p[0] + def_p[2]), 0.5 * (def_p[1] + def_p[3])
                off_ball_d = float(np.hypot((0.5 * (off_p[0] + off_p[2])) - bx, (off_p[1] + 0.34 * (off_p[3] - off_p[1])) - by) / norm_h)
                def_ball_d = float(np.hypot((0.5 * (def_p[0] + def_p[2])) - bx, (def_p[1] + 0.34 * (def_p[3] - def_p[1])) - by) / norm_h)
                iou_od = _box_iou(off_p[:4], def_p[:4])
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

                # High (~1.0) when Defender is planted/set in Legal Guarding Position (Charge indicator!)
                def_stationary = float(np.exp(-2.8 * def_speed))

                off_v_norm = float(np.hypot(vox, voy))
                off_into_def = (
                    float(np.dot(np.array([vox, voy]) / off_v_norm, u_hat))
                    if off_v_norm > 0.12
                    else 0.0
                )
                apex_diff = float(np.clip((def_p[1] - off_p[1]) / norm_h, -1.0, 1.0))

                samp_kin[s_idx] = [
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

                prox = float(np.clip(1.20 - 0.80 * sep_od, 0.0, 1.0))
                ball_tight = float(np.clip(1.15 - 0.55 * (off_ball_d + def_ball_d), 0.0, 1.0))
                # Weight by `shot_has_ball` so only genuine ON-BALL contests can become `peak_frame_idx`!
                samp_contact[s_idx] = float(
                    np.clip((0.45 * prox + 0.35 * ball_tight + 0.45 * iou_od) * shot_has_ball[s_idx], 0.0, 1.0)
                )
                prev_off_center = (ox, oy)
                prev_def_center = (dx, dy)
            else:
                samp_contact[s_idx] = 0.08 * shot_has_ball[s_idx]
                prev_off_center = None
                prev_def_center = None

        # Smooth interaction box and contact curve within each camera shot
        samp_arr = np.array(sampled_indices, dtype=np.int32)
        smooth_ibox = samp_ibox.copy()
        smooth_contact = _bidirectional_ema(samp_contact, alpha=0.50)
        for s_pos, e_pos in shot_sample_ranges:
            if (e_pos - s_pos + 1) >= 2:
                for col in range(4):
                    smooth_ibox[s_pos : e_pos + 1, col] = _bidirectional_ema(samp_ibox[s_pos : e_pos + 1, col], alpha=0.45)

        # Interpolate onto all native video frames `[0 .. total_read - 1]`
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

        nearest_samp = np.clip(
            np.searchsorted(samp_arr, np.arange(n_full, dtype=np.int32), side="right") - 1,
            0,
            n_samp - 1,
        )

        frame_tracks: List[FrameBallTrack] = []
        for f_i in range(n_full):
            s_ref = int(nearest_samp[f_i])
            ob = samp_off_box[s_ref]
            db = samp_def_box[s_ref]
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
                    offense_box=(int(ob[0]), int(ob[1]), int(ob[2]), int(ob[3])) if ob is not None else None,
                    defense_box=(int(db[0]), int(db[1]), int(db[2]), int(db[3])) if db is not None else None,
                    onball_players_count=int(samp_onball_cnt[s_ref]),
                    contact_score=float(full_contact[f_i]),
                    role_kinematics=tuple(float(x) for x in full_kin[f_i]),
                )
            )

        margin = min(int(0.05 * n_full), max(0, n_full // 4))
        search_slice = full_contact[margin : n_full - margin] if (n_full - 2 * margin) >= 4 else full_contact
        peak_offset = int(np.argmax(search_slice))
        peak_frame_idx = (margin + peak_offset) if (n_full - 2 * margin) >= 4 else peak_offset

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
            frame_tracks=frame_tracks,
        )

    def select_window_centers(self, track_result: VideoTrackingResult, num_windows: Optional[int] = None) -> List[int]:
        k = num_windows if num_windows is not None else self.profile.inference_windows
        peak = track_result.peak_frame_idx
        if k <= 1 or track_result.total_frames < 8:
            return [peak]

        delta = max(2, int(round(0.30 * track_result.fps)))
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

    def extract_role_kinematics_sequence(
        self,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
    ) -> torch.Tensor:
        """Extract `(T, 10)` float32 Offense-vs-Defense role kinematic sequence aligned with the tube."""
        target_indices = self._compute_window_indices(track_result, center_frame=center_frame, tube_frames=tube_frames)
        rows = [track_result.frame_tracks[int(i)].role_kinematics for i in target_indices]
        return torch.tensor(rows, dtype=torch.float32)

    def extract_ball_centered_tube(
        self,
        video_path: str | Path,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
        tube_size: Optional[int] = None,
        window_duration_sec: float = 1.25,
    ) -> torch.Tensor:
        """
        Crop a TIGHT ball-focused RGB spatiotemporal action tube `(3, T, H, W)` in `uint8`,
        keeping the basketball and immediate on-ball Offense/Defense contest centered on every frame.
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
        # Tight 2.05x player-height crop strictly centered on the ball so off-ball players are excluded!
        crop_side = int(
            round(
                np.clip(
                    2.05 * track_result.median_player_height,
                    0.26 * min_dim,
                    0.82 * min_dim,
                )
            )
        )
        half_side = crop_side // 2

        cropped_frames: List[np.ndarray] = []
        for f_idx in target_indices:
            rgb = decoded_rgb.get(int(f_idx), last_valid_rgb)
            ft = track_result.frame_tracks[int(f_idx)]
            bx, by = ft.ball_xy
            cx = bx
            cy = by + 0.06 * crop_side

            x1 = int(round(np.clip(cx - half_side, 0, max(0, orig_w - crop_side))))
            y1 = int(round(np.clip(cy - half_side, 0, max(0, orig_h - crop_side))))
            x2 = min(orig_w, x1 + crop_side)
            y2 = min(orig_h, y1 + crop_side)

            patch = rgb[y1:y2, x1:x2]
            if patch.size == 0:
                patch = rgb
            resized = cv2.resize(patch, (spatial, spatial), interpolation=cv2.INTER_LINEAR)
            cropped_frames.append(resized)

        arr = np.stack(cropped_frames, axis=0)
        return torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()
