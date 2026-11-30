"""Stage 2 Preprocessing: Converts raw on-ball MP4 clips into ball-centered `.pt` action tubes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch

from ai_ref.constants import (
    CLASS_NAMES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    RAW_DIR,
    TEST_DIR,
    TUBES_DIR,
    UNIFIED_METADATA_CSV,
    ensure_data_directories,
    resolve_path,
)
from ai_ref.profiles import HardwareProfile
from ai_ref.scrapers.unified_builder import load_metadata_csv
from ai_ref.tracking.ball_tracker import BallCentricTracker

logger = logging.getLogger("ai_ref.data.preprocess")


def get_isolated_test_stems(test_dir: Path = TEST_DIR) -> Set[str]:
    """Return video stems inside `data/test/` to enforce zero train/test data leakage."""
    resolved = resolve_path(test_dir)
    if not resolved.exists():
        return set()
    stems: Set[str] = set()
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm"):
        for f in resolved.glob(ext):
            stems.add(f.stem)
    return stems


def generate_synthetic_demo_tubes(
    num_samples_per_class: int = 12,
    tube_frames: int = 16,
    tube_size: int = 112,
    output_dir: Path = TUBES_DIR,
    seed: int = 42,
) -> int:
    """
    Generate deterministic synthetic ball-interaction action tubes `(3, T, H, W)` across all
    3 classes (`no_foul`, `defensive_foul`, `offensive_foul`) for offline smoke testing.
    """
    ensure_data_directories()
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    created = 0
    for class_id, class_name in ID_TO_CLASS.items():
        for idx in range(num_samples_per_class):
            play_id = f"synth_{class_name}_{idx:03d}"
            frames = np.full((tube_frames, tube_size, tube_size, 3), 38, dtype=np.uint8)

            # Draw synthetic hardwood floor + two players + orange basketball with class-distinct motion
            ball_r = max(4, tube_size // 18)
            p_w = max(8, tube_size // 7)
            p_h = max(20, tube_size // 3)

            for t in range(tube_frames):
                frac = t / max(1, tube_frames - 1)
                canvas = frames[t]
                # Hardwood court tint
                canvas[:, :, 0] = 165
                canvas[:, :, 1] = 128
                canvas[:, :, 2] = 82

                # Offensive ball-handler moving toward basket
                ox = int(tube_size * (0.28 + 0.32 * frac + rng.normal(0, 0.01)))
                oy = int(tube_size * 0.56)

                if class_id == 0:
                    # Legal vertical contest: defender stays laterally spaced & vertical
                    dx = int(tube_size * (0.68 - 0.06 * frac))
                    dy = int(tube_size * (0.54 - 0.06 * np.sin(np.pi * frac)))
                elif class_id == 1:
                    # Defensive reach-in / shooting foul: defender lunges across ball-handler's arm
                    dx = int(tube_size * (0.72 - 0.34 * frac))
                    dy = int(tube_size * 0.55)
                else:
                    # Offensive charge / push-off: defender stationary in legal guarding position while handler barrels through
                    dx = int(tube_size * 0.54)
                    dy = int(tube_size * (0.56 + (0.10 * max(0.0, frac - 0.5))))

                # Draw offensive player (royal blue) & defender (crimson/white)
                canvas[max(0, oy - p_h // 2) : min(tube_size, oy + p_h // 2), max(0, ox - p_w // 2) : min(tube_size, ox + p_w // 2)] = [40, 95, 220]
                canvas[max(0, dy - p_h // 2) : min(tube_size, dy + p_h // 2), max(0, dx - p_w // 2) : min(tube_size, dx + p_w // 2)] = [225, 225, 235]

                # Draw basketball centered near offensive handler's upper torso / gather
                bx = int(np.clip(ox + p_w // 2, ball_r, tube_size - ball_r - 1))
                by = int(np.clip(oy - p_h // 4 - int(10 * np.sin(np.pi * frac)), ball_r, tube_size - ball_r - 1))
                yy, xx = np.ogrid[:tube_size, :tube_size]
                mask = (xx - bx) ** 2 + (yy - by) ** 2 <= ball_r**2
                canvas[mask] = [245, 120, 25]

            tube_tensor = torch.from_numpy(frames).permute(3, 0, 1, 2).contiguous()
            payload = {
                "play_id": play_id,
                "source": "synthetic_demo",
                "class_id": int(class_id),
                "class_name": class_name,
                "rgb_tube": tube_tensor,  # uint8 (3, T, H, W)
                "peak_frame_idx": tube_frames // 2,
                "peak_contact_score": 0.78 if class_id > 0 else 0.42,
                "ball_detection_rate": 1.0,
            }
            torch.save(payload, out_dir / f"{play_id}.pt")
            created += 1

    logger.info("Generated %d synthetic ball-centered tubes in %s", created, out_dir)
    return created


def preprocess_onball_videos(
    profile: HardwareProfile,
    metadata_csv: Path = UNIFIED_METADATA_CSV,
    output_dir: Path = TUBES_DIR,
    max_clips: int = 0,
    overwrite: bool = False,
    min_contact_score: float = 0.10,
    synthetic_if_empty: bool = False,
) -> Dict[str, Any]:
    """
    Run `BallCentricTracker` across downloaded on-ball videos from Replay Archive + L2M,
    saving stabilized ball-centered `(3, T, H, W)` uint8 `.pt` tensors into `data/tubes/`.
    """
    ensure_data_directories()
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_stems = get_isolated_test_stems()

    rows = load_metadata_csv(metadata_csv)

    # Also discover any raw MP4s placed manually into `data/raw/{no_foul,defensive_foul,offensive_foul}/`
    known_ids = {str(r["play_id"]) for r in rows}
    for cls_name in CLASS_NAMES:
        cls_folder = RAW_DIR / cls_name
        if cls_folder.exists():
            for mp4_file in sorted(cls_folder.glob("*.mp4")):
                if mp4_file.stem not in known_ids:
                    rows.append(
                        {
                            "play_id": mp4_file.stem,
                            "source": "local_raw",
                            "class_id": CLASS_TO_ID[cls_name],
                            "class_name": cls_name,
                            "video_path": str(mp4_file),
                        }
                    )

    candidates: List[Dict[str, Any]] = []
    for row in rows:
        pid = str(row.get("play_id") or "").strip()
        if not pid or pid in test_stems:
            continue
        vpath = resolve_path(str(row.get("video_path") or ""))
        if vpath.stem in test_stems:
            continue
        if vpath.exists() and vpath.stat().st_size > 10_240:
            row_copy = dict(row)
            row_copy["_resolved_video"] = vpath
            candidates.append(row_copy)

    if max_clips > 0:
        candidates = candidates[:max_clips]

    if not candidates:
        if synthetic_if_empty:
            synth_count = generate_synthetic_demo_tubes(
                num_samples_per_class=12,
                tube_frames=profile.tube_frames,
                tube_size=profile.tube_size,
                output_dir=out_dir,
            )
            return {"processed": synth_count, "skipped": 0, "failed": 0, "synthetic": True}
        logger.warning("No downloaded MP4 clips found to preprocess.")
        return {"processed": 0, "skipped": 0, "failed": 0, "synthetic": False}

    tracker = BallCentricTracker(profile=profile)
    processed = 0
    skipped = 0
    failed = 0

    for row in candidates:
        pid = str(row["play_id"])
        dest_pt = out_dir / f"{pid}.pt"
        if dest_pt.exists() and not overwrite:
            skipped += 1
            continue

        vpath: Path = row["_resolved_video"]
        try:
            track_res = tracker.analyze_video(vpath)
            if track_res.peak_contact_score < min_contact_score:
                logger.info(
                    "Skipping %s (peak on-ball contact %.3f < %.3f)",
                    pid,
                    track_res.peak_contact_score,
                    min_contact_score,
                )
                skipped += 1
                continue

            rgb_tube = tracker.extract_ball_centered_tube(
                vpath,
                track_res,
                center_frame=track_res.peak_frame_idx,
                tube_frames=profile.tube_frames,
                tube_size=profile.tube_size,
            )

            cls_id = int(row.get("class_id", 0))
            payload = {
                "play_id": pid,
                "source": str(row.get("source") or "unknown"),
                "game_id": str(row.get("game_id") or ""),
                "class_id": cls_id,
                "class_name": ID_TO_CLASS.get(cls_id, "no_foul"),
                "player_committing": str(row.get("player_committing") or ""),
                "player_disadvantaged": str(row.get("player_disadvantaged") or ""),
                "raw_call_type": str(row.get("raw_call_type") or ""),
                "rgb_tube": rgb_tube,  # uint8 (3, T, H, W)
                "peak_frame_idx": int(track_res.peak_frame_idx),
                "peak_timestamp_sec": float(track_res.peak_timestamp_sec),
                "peak_contact_score": float(track_res.peak_contact_score),
                "ball_detection_rate": float(track_res.ball_detection_rate),
            }
            torch.save(payload, dest_pt)
            processed += 1
        except Exception as exc:
            logger.warning("Failed preprocessing %s (%s): %s", pid, vpath.name, exc)
            failed += 1

    summary = {"processed": processed, "skipped": skipped, "failed": failed, "synthetic": False}
    logger.info("Stage 2 Preprocessing complete: %s", summary)
    return summary
