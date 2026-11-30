"""YOLO + 2D Kalman Ball-Following Tracker and Stabilized On-Ball Action Tube Cropper."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("YOLO_VERBOSE", "False")

import cv2
import numpy as np
import torch

from ai_ref.constants import (
    COCO_PERSON_CLASS_ID,
    COCO_SPORTS_BALL_CLASS_ID,
    PROJECT_ROOT,
    WEIGHTS_DIR,
)
from ai_ref.profiles import HardwareProfile

logger = logging.getLogger("ai_ref.tracking")


@dataclass
class FrameBallTrack:
    """Per-frame ball-centric tracking & on-ball interaction telemetry."""

    frame_idx: int
    timestamp_sec: float
    ball_xy: Tuple[float, float]
    ball_radius: float
    ball_conf: float
    ball_source: str  # 'yolo' | 'kalman' | 'handler_cluster'
    interaction_box: Tuple[int, int, int, int]  # (x1, y1, x2, y2) enclosing ball + handler + defender
    onball_players_count: int
    contact_score: float


@dataclass
class VideoTrackingResult:
    """Full-clip ball trajectory, camera-cut segments, and peak on-ball contest metadata."""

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
    shot_boundaries: List[Tuple[int, int]] = field(default_factory=list)
    frame_tracks: List[FrameBallTrack] = field(default_factory=list)


class _KalmanBallFilter2D:
    """Lightweight 2D constant-velocity Kalman filter `[x, y, vx, vy]` for basketball trajectory."""

    def __init__(self, init_x: float, init_y: float) -> None:
        self.state = np.array([init_x, init_y, 0.0, 0.0], dtype=np.float64)
        self.cov = np.diag([400.0, 400.0, 900.0, 900.0]).astype(np.float64)
        self.meas_mat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    def predict(self, dt: float = 1.0) -> Tuple[float, float]:
        f_mat = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.92, 0.0],
                [0.0, 0.0, 0.0, 0.92],
            ],
            dtype=np.float64,
        )
        q_scale = max(dt, 0.2)
        q_mat = np.diag([18.0 * q_scale, 18.0 * q_scale, 85.0 * q_scale, 85.0 * q_scale])
        self.state = f_mat @ self.state
        self.cov = f_mat @ self.cov @ f_mat.T + q_mat
        return float(self.state[0]), float(self.state[1])

    def update(self, meas_x: float, meas_y: float, noise_var: float = 64.0) -> Tuple[float, float]:
        r_mat = np.diag([noise_var, noise_var])
        z = np.array([meas_x, meas_y], dtype=np.float64)
        y_res = z - (self.meas_mat @ self.state)
        s_mat = self.meas_mat @ self.cov @ self.meas_mat.T + r_mat
        k_gain = self.cov @ self.meas_mat.T @ np.linalg.inv(s_mat)
        self.state = self.state + k_gain @ y_res
        eye = np.eye(4, dtype=np.float64)
        self.cov = (eye - k_gain @ self.meas_mat) @ self.cov
        return float(self.state[0]), float(self.state[1])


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


def _bidirectional_ema(values: np.ndarray, alpha: float = 0.42) -> np.ndarray:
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


class BallCentricTracker:
    """
    Follows the basketball and surrounding active court players using Ultralytics YOLO,
    identifies peak on-ball contact moments, and extracts stabilized ball-centered RGB tubes.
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
            logger.warning("YOLO unavailable (%s); falling back to HSV/motion ball heuristic.", exc)
            self._yolo = None

        return self._yolo

    def _detect_batch(
        self,
        frames_bgr: List[np.ndarray],
        orig_w: int,
        orig_h: int,
    ) -> List[Tuple[List[Tuple[float, float, float, float, float]], List[Tuple[float, float, float, float, float]]]]:
        """
        Run YOLO on a batch of frames and return `(player_boxes, ball_boxes)` per frame in
        original video coordinates `(x1, y1, x2, y2, conf)`.
        """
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
                conf=0.10,
                iou=0.50,
                imgsz=self.profile.yolo_imgsz,
                device=self.profile.device,
                verbose=False,
                **extra_kwargs,
            )

            for res in results:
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
                            # Court-plane filter: reject tiny crowd heads, bench, & extreme bottom foreground
                            if (
                                0.08 * orig_h <= bh <= 0.72 * orig_h
                                and y2 >= 0.28 * orig_h
                                and y1 <= 0.86 * orig_h
                                and (bh / bw) >= 0.75
                            ):
                                players.append((x1, y1, x2, y2, float(cf)))
                        elif cid == COCO_SPORTS_BALL_CLASS_ID and cf >= 0.10:
                            aspect = bw / bh
                            if (
                                0.007 * orig_h <= max(bw, bh) <= 0.15 * orig_h
                                and 0.45 <= aspect <= 2.20
                                and 0.03 * orig_h <= 0.5 * (y1 + y2) <= 0.92 * orig_h
                            ):
                                balls.append((x1, y1, x2, y2, float(cf)))

                batch_out.append((players, balls))
            return batch_out

        # Lightweight HSV + contour fallback (used only in airgapped synthetic tests without YOLO weights)
        for frm in frames_bgr:
            h_in, w_in = frm.shape[:2]
            sx = orig_w / max(1.0, float(w_in))
            sy = orig_h / max(1.0, float(h_in))
            hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
            orange_mask = cv2.inRange(hsv, np.array([5, 110, 90]), np.array([24, 255, 255]))
            cnts, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            balls = []
            for c in cnts:
                rx, ry, rw, rh = cv2.boundingRect(c)
                if rw * rh >= 25:
                    balls.append((rx * sx, ry * sy, (rx + rw) * sx, (ry + rh) * sy, 0.55))

            # Bright/distinct vertical figures for synthetic players
            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            _, p_mask = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY)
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
        Scan `video_path` with YOLO, track the basketball continuously across all frames,
        detect camera cuts, and localize the peak on-ball foul/contest interaction.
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
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        max_frames_cap = int(round(self.profile.max_live_play_sec * fps))
        scan_stride = max(1, int(round(fps / max(1.0, self.profile.scan_fps))))
        down_w = min(orig_w, max(640, self.profile.yolo_imgsz))
        down_h = max(2, int(round(orig_h * (down_w / max(1, orig_w)))))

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
        effective_total = max(total_read, len(sampled_indices), 1)
        if reported_frames > effective_total and max_frames_cap <= 0:
            effective_total = reported_frames

        if not sampled_frames:
            raise RuntimeError(f"Video {vpath} yielded zero readable frames.")

        # Detect hard camera cuts from HSV histogram correlation jumps
        cut_sample_positions: List[int] = [0]
        for i in range(1, len(sampled_hists)):
            corr = float(cv2.compareHist(sampled_hists[i - 1], sampled_hists[i], cv2.HISTCMP_CORREL))
            if corr < 0.55:
                cut_sample_positions.append(i)
        cut_sample_positions.append(len(sampled_indices))

        shot_boundaries: List[Tuple[int, int]] = []
        for c_i in range(len(cut_sample_positions) - 1):
            s_pos = cut_sample_positions[c_i]
            e_pos = cut_sample_positions[c_i + 1] - 1
            start_f = sampled_indices[s_pos]
            end_f = sampled_indices[e_pos] if c_i < len(cut_sample_positions) - 2 else (effective_total - 1)
            shot_boundaries.append((start_f, max(start_f, end_f)))

        # Run YOLO in batches across sampled frames
        all_detections: List[
            Tuple[List[Tuple[float, float, float, float, float]], List[Tuple[float, float, float, float, float]]]
        ] = []
        bsize = max(1, self.profile.yolo_batch_size)
        for start in range(0, len(sampled_frames), bsize):
            chunk = sampled_frames[start : start + bsize]
            all_detections.extend(self._detect_batch(chunk, orig_w=orig_w, orig_h=orig_h))

        # Estimate median court player height for scale-invariant ball-interaction radii
        player_heights = [
            (p[3] - p[1]) for players, _ in all_detections for p in players if (p[3] - p[1]) > 20.0
        ]
        median_ph = float(np.median(player_heights)) if player_heights else float(0.28 * orig_h)
        onball_radius = 1.65 * median_ph

        # Track ball across sampled frames (resetting Kalman filter across hard camera cuts)
        n_samp = len(sampled_indices)
        raw_bx = np.zeros(n_samp, dtype=np.float64)
        raw_by = np.zeros(n_samp, dtype=np.float64)
        raw_rad = np.full(n_samp, max(10.0, 0.08 * median_ph), dtype=np.float64)
        raw_conf = np.zeros(n_samp, dtype=np.float64)
        raw_src: List[str] = ["kalman"] * n_samp
        raw_contact = np.zeros(n_samp, dtype=np.float64)
        raw_onball_cnt = np.zeros(n_samp, dtype=np.int32)
        raw_ibox: List[Tuple[float, float, float, float]] = []

        cut_frame_starts = {b[0] for b in shot_boundaries}
        kalman: Optional[_KalmanBallFilter2D] = None
        yolo_hits = 0

        for s_idx, f_num in enumerate(sampled_indices):
            players, balls = all_detections[s_idx]
            if f_num in cut_frame_starts or kalman is None:
                init_x, init_y = 0.5 * orig_w, 0.48 * orig_h
                if balls:
                    best_b = max(balls, key=lambda b: b[4])
                    init_x, init_y = 0.5 * (best_b[0] + best_b[2]), 0.5 * (best_b[1] + best_b[3])
                elif players:
                    xs = [0.5 * (p[0] + p[2]) for p in players]
                    ys = [p[1] + 0.35 * (p[3] - p[1]) for p in players]
                    init_x, init_y = float(np.median(xs)), float(np.median(ys))
                kalman = _KalmanBallFilter2D(init_x, init_y)

            pred_x, pred_y = kalman.predict(dt=1.0)
            pred_x = float(np.clip(pred_x, 0.05 * orig_w, 0.95 * orig_w))
            pred_y = float(np.clip(pred_y, 0.05 * orig_h, 0.92 * orig_h))

            # Score YOLO ball candidates by confidence + Kalman gate + player hand-zone proximity
            best_ball: Optional[Tuple[float, float, float, float, float]] = None
            best_ball_score = -1e9
            for b in balls:
                bcx = 0.5 * (b[0] + b[2])
                bcy = 0.5 * (b[1] + b[3])
                dist_pred = float(np.hypot(bcx - pred_x, bcy - pred_y))
                if dist_pred > 2.8 * median_ph and b[4] < 0.45:
                    continue

                hand_bonus = 0.0
                for p in players:
                    hand_x = 0.5 * (p[0] + p[2])
                    hand_y = p[1] + 0.32 * (p[3] - p[1])
                    if np.hypot(bcx - hand_x, bcy - hand_y) <= 0.85 * (p[3] - p[1]):
                        hand_bonus = 0.25
                        break

                score = float(b[4]) * 2.0 + hand_bonus - (dist_pred / max(40.0, 2.2 * median_ph))
                if score > best_ball_score:
                    best_ball_score = score
                    best_ball = b

            if best_ball is not None:
                meas_x = 0.5 * (best_ball[0] + best_ball[2])
                meas_y = 0.5 * (best_ball[1] + best_ball[3])
                bx, by = kalman.update(meas_x, meas_y, noise_var=36.0 / max(0.15, best_ball[4]))
                raw_rad[s_idx] = max(8.0, 0.5 * max(best_ball[2] - best_ball[0], best_ball[3] - best_ball[1]))
                raw_conf[s_idx] = float(best_ball[4])
                raw_src[s_idx] = "yolo"
                yolo_hits += 1
            else:
                # Occlusion recovery: look for tightest player-contest pair near predicted ball
                best_pair_xy: Optional[Tuple[float, float]] = None
                best_pair_dist = 1e9
                for i in range(len(players)):
                    for j in range(i + 1, len(players)):
                        p1, p2 = players[i], players[j]
                        c1x, c1y = 0.5 * (p1[0] + p1[2]), p1[1] + 0.35 * (p1[3] - p1[1])
                        c2x, c2y = 0.5 * (p2[0] + p2[2]), p2[1] + 0.35 * (p2[3] - p2[1])
                        sep = float(np.hypot(c1x - c2x, c1y - c2y))
                        mid_x, mid_y = 0.5 * (c1x + c2x), 0.5 * (c1y + c2y)
                        d_pred = float(np.hypot(mid_x - pred_x, mid_y - pred_y))
                        if sep <= 1.25 * median_ph and (sep + 0.6 * d_pred) < best_pair_dist:
                            best_pair_dist = sep + 0.6 * d_pred
                            best_pair_xy = (mid_x, mid_y)

                if best_pair_xy is not None:
                    bx, by = kalman.update(best_pair_xy[0], best_pair_xy[1], noise_var=225.0)
                    raw_conf[s_idx] = 0.22
                    raw_src[s_idx] = "handler_cluster"
                else:
                    bx, by = pred_x, pred_y
                    raw_conf[s_idx] = 0.10
                    raw_src[s_idx] = "kalman"

            bx = float(np.clip(bx, 0.04 * orig_w, 0.96 * orig_w))
            by = float(np.clip(by, 0.04 * orig_h, 0.94 * orig_h))
            raw_bx[s_idx] = bx
            raw_by[s_idx] = by

            # Identify players participating in the on-ball interaction around `(bx, by)`
            nearby_players: List[Tuple[float, Tuple[float, float, float, float, float]]] = []
            for p in players:
                pcx = 0.5 * (p[0] + p[2])
                pcy = p[1] + 0.38 * (p[3] - p[1])
                d_ball = float(np.hypot(pcx - bx, pcy - by))
                if d_ball <= onball_radius:
                    nearby_players.append((d_ball, p))
            nearby_players.sort(key=lambda item: item[0])

            raw_onball_cnt[s_idx] = len(nearby_players)

            # Compute on-ball physical contact / contest intensity score in [0, 1]
            if len(nearby_players) >= 2:
                d1, p1 = nearby_players[0]
                d2, p2 = nearby_players[1]
                iou12 = _box_iou(p1[:4], p2[:4])
                c1x, c1y = 0.5 * (p1[0] + p1[2]), 0.5 * (p1[1] + p1[3])
                c2x, c2y = 0.5 * (p2[0] + p2[2]), 0.5 * (p2[1] + p2[3])
                body_sep = float(np.hypot(c1x - c2x, c1y - c2y)) / max(30.0, median_ph)
                proximity_term = float(np.clip(1.25 - 0.75 * body_sep, 0.0, 1.0))
                ball_tightness = float(np.clip(1.15 - (0.5 * (d1 + d2)) / max(30.0, median_ph), 0.0, 1.0))
                ball_vis_bonus = 0.12 if raw_src[s_idx] == "yolo" else 0.0
                contact = float(np.clip(0.45 * proximity_term + 0.30 * ball_tightness + 0.45 * iou12 + ball_vis_bonus, 0.0, 1.0))

                # Enclose ball + the 2 primary on-ball players (handler & primary defender)
                enc_x1 = min(p1[0], p2[0], bx - 2.0 * raw_rad[s_idx]) - 0.08 * median_ph
                enc_y1 = min(p1[1], p2[1], by - 2.0 * raw_rad[s_idx]) - 0.08 * median_ph
                enc_x2 = max(p1[2], p2[2], bx + 2.0 * raw_rad[s_idx]) + 0.08 * median_ph
                enc_y2 = max(p1[3], p2[3], by + 2.0 * raw_rad[s_idx]) + 0.06 * median_ph
                raw_ibox.append(
                    (
                        float(np.clip(enc_x1, 0, orig_w - 2)),
                        float(np.clip(enc_y1, 0, orig_h - 2)),
                        float(np.clip(enc_x2, 2, orig_w)),
                        float(np.clip(enc_y2, 2, orig_h)),
                    )
                )
            elif len(nearby_players) == 1:
                _, p1 = nearby_players[0]
                contact = 0.18
                pad = 0.25 * median_ph
                raw_ibox.append(
                    (
                        float(np.clip(min(p1[0], bx) - pad, 0, orig_w - 2)),
                        float(np.clip(min(p1[1], by) - pad, 0, orig_h - 2)),
                        float(np.clip(max(p1[2], bx) + pad, 2, orig_w)),
                        float(np.clip(max(p1[3], by) + pad, 2, orig_h)),
                    )
                )
            else:
                contact = 0.05
                half = 0.85 * median_ph
                raw_ibox.append(
                    (
                        float(np.clip(bx - half, 0, orig_w - 2)),
                        float(np.clip(by - 0.7 * half, 0, orig_h - 2)),
                        float(np.clip(bx + half, 2, orig_w)),
                        float(np.clip(by + 1.3 * half, 2, orig_h)),
                    )
                )
            raw_contact[s_idx] = contact

        # Smooth ball coordinates & interaction boxes per camera shot (never blending across hard cuts!)
        smooth_bx = raw_bx.copy()
        smooth_by = raw_by.copy()
        ibox_arr = np.array(raw_ibox, dtype=np.float64)
        smooth_ibox = ibox_arr.copy()
        smooth_contact = _bidirectional_ema(raw_contact, alpha=0.50)

        samp_arr = np.array(sampled_indices, dtype=np.int32)
        for shot_s, shot_e in shot_boundaries:
            mask = (samp_arr >= shot_s) & (samp_arr <= shot_e)
            if int(mask.sum()) >= 2:
                smooth_bx[mask] = _bidirectional_ema(raw_bx[mask], alpha=0.42)
                smooth_by[mask] = _bidirectional_ema(raw_by[mask], alpha=0.42)
                for col in range(4):
                    smooth_ibox[mask, col] = _bidirectional_ema(ibox_arr[mask, col], alpha=0.38)

        # Interpolate cleanly onto every native video frame `[0 .. total_read - 1]`
        n_full = max(1, total_read)
        full_frames = np.arange(n_full, dtype=np.float64)
        samp_float = samp_arr.astype(np.float64)

        full_bx = np.interp(full_frames, samp_float, smooth_bx)
        full_by = np.interp(full_frames, samp_float, smooth_by)
        full_rad = np.interp(full_frames, samp_float, raw_rad)
        full_conf = np.interp(full_frames, samp_float, raw_conf)
        full_contact = np.interp(full_frames, samp_float, smooth_contact)
        full_ib_x1 = np.interp(full_frames, samp_float, smooth_ibox[:, 0])
        full_ib_y1 = np.interp(full_frames, samp_float, smooth_ibox[:, 1])
        full_ib_x2 = np.interp(full_frames, samp_float, smooth_ibox[:, 2])
        full_ib_y2 = np.interp(full_frames, samp_float, smooth_ibox[:, 3])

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
                    ball_source=raw_src[s_ref],
                    interaction_box=(
                        int(round(full_ib_x1[f_i])),
                        int(round(full_ib_y1[f_i])),
                        int(round(full_ib_x2[f_i])),
                        int(round(full_ib_y2[f_i])),
                    ),
                    onball_players_count=int(raw_onball_cnt[s_ref]),
                    contact_score=float(full_contact[f_i]),
                )
            )

        # Avoid picking extreme first/last 5% dead-ball frames when selecting peak contact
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
            ball_detection_rate=float(yolo_hits / max(1, n_samp)),
            median_player_height=median_ph,
            shot_boundaries=shot_boundaries,
            frame_tracks=frame_tracks,
        )

    def select_window_centers(self, track_result: VideoTrackingResult, num_windows: Optional[int] = None) -> List[int]:
        """
        Return `1` (`local-lite`) or `K` (`colab-t4`) temporal center frame indices focused on
        the highest-saliency on-ball contact windows.
        """
        k = num_windows if num_windows is not None else self.profile.inference_windows
        peak = track_result.peak_frame_idx
        if k <= 1 or track_result.total_frames < 8:
            return [peak]

        delta = max(2, int(round(0.32 * track_result.fps)))
        # Keep multi-crop offsets inside the same camera shot as `peak` when possible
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

    def extract_ball_centered_tube(
        self,
        video_path: str | Path,
        track_result: VideoTrackingResult,
        center_frame: Optional[int] = None,
        tube_frames: Optional[int] = None,
        tube_size: Optional[int] = None,
        window_duration_sec: float = 1.35,
    ) -> torch.Tensor:
        """
        Crop a stabilized ball-centered RGB spatiotemporal action tube `(3, T, H, W)` in `uint8`
        around `center_frame` (staying strictly inside a single camera shot).
        """
        t_len = tube_frames or self.profile.tube_frames
        spatial = tube_size or self.profile.tube_size
        c_idx = track_result.peak_frame_idx if center_frame is None else int(center_frame)

        # Constrain sampling window to the active camera shot containing `c_idx`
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

        target_indices = np.linspace(win_start, max(win_start, win_end), num=t_len).round().astype(int)
        target_indices = np.clip(target_indices, 0, len(track_result.frame_tracks) - 1)
        needed_set = set(int(x) for x in target_indices)

        # Frame-exact packet stepping: `cap.grab()` skips full RGB decoding on non-sampled frames
        # and avoids FFmpeg keyframe seek drift across variable-GOP broadcast streams.
        max_f = int(target_indices.max())
        decoded_rgb: Dict[int, np.ndarray] = {}

        cap = cv2.VideoCapture(str(video_path))
        cur_f = 0
        last_valid_rgb: Optional[np.ndarray] = None
        while cur_f <= max_f:
            grabbed = cap.grab()
            if not grabbed:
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
        crop_side = int(
            round(
                np.clip(
                    2.65 * track_result.median_player_height,
                    0.30 * min_dim,
                    0.92 * min_dim,
                )
            )
        )
        half_side = crop_side // 2

        cropped_frames: List[np.ndarray] = []
        for f_idx in target_indices:
            rgb = decoded_rgb.get(int(f_idx), last_valid_rgb)
            ft = track_result.frame_tracks[int(f_idx)]
            bx, by = ft.ball_xy
            # Shift crop slightly downward from ball center so full torso + arm + stance stay visible
            cy = by + 0.08 * crop_side
            cx = bx

            x1 = int(round(np.clip(cx - half_side, 0, max(0, orig_w - crop_side))))
            y1 = int(round(np.clip(cy - half_side, 0, max(0, orig_h - crop_side))))
            x2 = min(orig_w, x1 + crop_side)
            y2 = min(orig_h, y1 + crop_side)

            patch = rgb[y1:y2, x1:x2]
            if patch.size == 0:
                patch = rgb
            resized = cv2.resize(patch, (spatial, spatial), interpolation=cv2.INTER_LINEAR)
            cropped_frames.append(resized)

        # Stack `(T, H, W, 3)` -> permute to `(3, T, H, W)` uint8 for compact disk storage
        arr = np.stack(cropped_frames, axis=0)
        return torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()
