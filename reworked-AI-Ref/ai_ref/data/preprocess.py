"""Stage 2 Preprocessing: Multi-Angle Ball-Focused Action Tube + Role/Pose Extractor."""

from __future__ import annotations

import json
import logging
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch

from ai_ref.constants import (
    CLASS_NAMES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    RAW_DIR,
    ROLE_KINEMATIC_DIM,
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


def _update_tubes_manifest(out_dir: Path, entries: Dict[str, Dict[str, Any]]) -> None:
    manifest_path = out_dir / "tubes_manifest.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(entries)
    manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def get_tubes_dataset_stats(tubes_dir: Path = TUBES_DIR) -> Dict[str, Any]:
    """Return current preprocessed tube counts per class for UI & CLI inspection."""
    resolved = resolve_path(tubes_dir)
    if not resolved.exists():
        return {"total_tubes": 0, "by_class": {c: 0 for c in CLASS_NAMES}}

    test_stems = get_isolated_test_stems()
    pt_files = [
        f
        for f in sorted(resolved.glob("*.pt"))
        if "cache" not in f.stem.lower() and f.stem not in test_stems
    ]
    manifest_path = resolved / "tubes_manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    counts: Counter[str] = Counter()
    for f in pt_files:
        m = manifest.get(f.name)
        if isinstance(m, dict) and "class_name" in m:
            counts[str(m["class_name"])] += 1
        else:
            payload = torch.load(f, map_location="cpu", weights_only=False)
            cid = int(payload.get("class_id", 0))
            counts[ID_TO_CLASS.get(cid, "no_foul")] += 1

    return {
        "total_tubes": len(pt_files),
        "by_class": {c: int(counts.get(c, 0)) for c in CLASS_NAMES},
        "tubes_dir": str(resolved),
    }


def generate_synthetic_demo_tubes(
    num_samples_per_class: int = 12,
    tube_frames: int = 16,
    tube_size: int = 112,
    output_dir: Path = TUBES_DIR,
    seed: int = 42,
) -> int:
    """Generate deterministic synthetic 3-class ball-focused `(3, T, H, W)` + `(T, 16)` tubes."""
    ensure_data_directories()
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    created = 0
    manifest_entries: Dict[str, Dict[str, Any]] = {}
    for class_id, class_name in ID_TO_CLASS.items():
        for idx in range(num_samples_per_class):
            play_id = f"synth_{class_name}_{idx:03d}"
            frames = np.full((tube_frames, tube_size, tube_size, 3), 38, dtype=np.uint8)
            ball_r = max(4, tube_size // 18)
            p_w = max(8, tube_size // 7)
            p_h = max(20, tube_size // 3)

            for t in range(tube_frames):
                frac = t / max(1, tube_frames - 1)
                canvas = frames[t]
                canvas[:, :, 0] = 165
                canvas[:, :, 1] = 128
                canvas[:, :, 2] = 82

                ox = int(tube_size * (0.30 + 0.28 * frac + rng.normal(0, 0.01)))
                oy = int(tube_size * 0.56)
                if class_id == 0:
                    dx = int(tube_size * (0.68 - 0.05 * frac))
                    dy = int(tube_size * (0.54 - 0.06 * np.sin(np.pi * frac)))
                elif class_id == 1:
                    dx = int(tube_size * (0.72 - 0.34 * frac))
                    dy = int(tube_size * 0.55)
                else:
                    dx = int(tube_size * 0.54)
                    dy = int(tube_size * (0.56 + (0.10 * max(0.0, frac - 0.5))))

                canvas[max(0, oy - p_h // 2) : min(tube_size, oy + p_h // 2), max(0, ox - p_w // 2) : min(tube_size, ox + p_w // 2)] = [40, 95, 220]
                canvas[max(0, dy - p_h // 2) : min(tube_size, dy + p_h // 2), max(0, dx - p_w // 2) : min(tube_size, dx + p_w // 2)] = [225, 225, 235]

                bx = int(np.clip(ox + p_w // 2, ball_r, tube_size - ball_r - 1))
                by = int(np.clip(oy - p_h // 4 - int(8 * np.sin(np.pi * frac)), ball_r, tube_size - ball_r - 1))
                yy, xx = np.ogrid[:tube_size, :tube_size]
                mask = (xx - bx) ** 2 + (yy - by) ** 2 <= ball_r**2
                canvas[mask] = [245, 120, 25]

            tube_tensor = torch.from_numpy(frames).permute(3, 0, 1, 2).contiguous()
            role_kin = torch.zeros((tube_frames, ROLE_KINEMATIC_DIM), dtype=torch.float32)
            if class_id == 0:
                role_kin[:, 3] = 0.75
                role_kin[:, 7] = 0.65
                role_kin[:, 13] = 0.90  # High verticality
            elif class_id == 1:
                role_kin[:, 2] = 0.38
                role_kin[:, 5] = 0.85
                role_kin[:, 7] = 0.12
                role_kin[:, 10] = 0.08  # Defender wrist slapping shooter arm
            else:
                role_kin[:, 2] = 0.42
                role_kin[:, 4] = 0.90
                role_kin[:, 7] = 0.95  # Planted stationary defender
                role_kin[:, 8] = 0.92
                role_kin[:, 12] = 0.85  # Direct torso collision

            payload = {
                "play_id": play_id,
                "base_play_id": play_id,
                "source": "synthetic_demo",
                "class_id": int(class_id),
                "class_name": class_name,
                "rgb_tube": tube_tensor,
                "role_kinematics": role_kin,
                "offense_team_color": "Blue",
                "defense_team_color": "White",
                "peak_frame_idx": tube_frames // 2,
                "peak_contact_score": 0.78 if class_id > 0 else 0.42,
                "ball_detection_rate": 1.0,
            }
            fname = f"{play_id}.pt"
            torch.save(payload, out_dir / fname)
            manifest_entries[fname] = {
                "play_id": play_id,
                "base_play_id": play_id,
                "class_id": int(class_id),
                "class_name": class_name,
            }
            created += 1

    _update_tubes_manifest(out_dir, manifest_entries)
    logger.info("Generated %d synthetic ball-centered tubes in %s", created, out_dir)
    return created


def add_labeled_clip_for_tuning(
    video_path: str | Path,
    class_id: int,
    profile: HardwareProfile,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
    swap_teams: bool = False,
    output_dir: Path = TUBES_DIR,
) -> Dict[str, Any]:
    """
    Extract a ball-focused tube + 16-D Role/Pose kinematics from a user-provided clip
    and append it to `data/tubes/` so the user can fine-tune the AI Referee on custom plays.
    """
    ensure_data_directories()
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vpath = resolve_path(video_path)
    cls_id = int(class_id)
    cls_name = ID_TO_CLASS[cls_id]
    tracker = BallCentricTracker(profile=profile)
    track_res = tracker.analyze_video(vpath, start_sec=start_sec, end_sec=end_sec, swap_teams=swap_teams)
    rgb_tube, role_kin = tracker.extract_tube_and_role_pose(
        vpath,
        track_res,
        center_frame=track_res.peak_frame_idx,
        tube_frames=profile.tube_frames,
        tube_size=profile.tube_size,
        run_pose=True,
    )

    play_id = f"user_{cls_name}_{vpath.stem[:18]}_{uuid.uuid4().hex[:6]}"
    fname = f"{play_id}.pt"
    payload = {
        "play_id": play_id,
        "base_play_id": play_id,
        "source": "user_feedback",
        "class_id": cls_id,
        "class_name": cls_name,
        "rgb_tube": rgb_tube,
        "role_kinematics": role_kin,
        "offense_team_color": track_res.offense_team_color,
        "defense_team_color": track_res.defense_team_color,
        "peak_frame_idx": int(track_res.peak_frame_idx),
        "peak_timestamp_sec": float(track_res.peak_timestamp_sec),
        "peak_contact_score": float(track_res.peak_contact_score),
        "ball_detection_rate": float(track_res.ball_detection_rate),
    }
    torch.save(payload, out_dir / fname)
    _update_tubes_manifest(
        out_dir,
        {fname: {"play_id": play_id, "base_play_id": play_id, "class_id": cls_id, "class_name": cls_name}},
    )
    return {"play_id": play_id, "class_id": cls_id, "class_name": cls_name, "stats": get_tubes_dataset_stats(out_dir)}


def preprocess_onball_videos(
    profile: HardwareProfile,
    metadata_csv: Path = UNIFIED_METADATA_CSV,
    output_dir: Path = TUBES_DIR,
    max_clips: int = 0,
    angles_per_replay: int = 2,
    overwrite: bool = False,
    min_contact_score: float = 0.12,
    synthetic_if_empty: bool = False,
) -> Dict[str, Any]:
    """
    Extract stabilized ball-focused `(3, T, H, W)` RGB tubes + `(T, 16)` Role/Pose kinematics.
    For multi-angle Replay Archive clips, extracts up to `angles_per_replay` distinct camera shots!
    """
    ensure_data_directories()
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_stems = get_isolated_test_stems()

    rows = load_metadata_csv(metadata_csv)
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
            return {"processed_tubes": synth_count, "processed_clips": synth_count, "skipped": 0, "failed": 0, "synthetic": True}
        logger.warning("No downloaded MP4 clips found to preprocess.")
        return {"processed_tubes": 0, "processed_clips": 0, "skipped": 0, "failed": 0, "synthetic": False}

    tracker = BallCentricTracker(profile=profile)
    processed_clips = 0
    processed_tubes = 0
    skipped = 0
    failed = 0
    manifest_entries: Dict[str, Dict[str, Any]] = {}

    try:
        from tqdm.auto import tqdm

        pbar = tqdm(candidates, desc=f"Extracting ball-focused tubes [{profile.name}]", unit="clip")
        has_tqdm = True
    except ImportError:
        pbar = candidates
        has_tqdm = False

    for row in pbar:
        base_pid = str(row["play_id"])
        primary_pt = out_dir / f"{base_pid}.pt"
        multi_pt_0 = out_dir / f"{base_pid}_ang0.pt"
        if (primary_pt.exists() or multi_pt_0.exists()) and not overwrite:
            skipped += 1
            if has_tqdm:
                pbar.set_postfix(tubes=processed_tubes, skip=skipped, fail=failed)
            continue

        vpath: Path = row["_resolved_video"]
        src_type = str(row.get("source") or "unknown")
        try:
            track_res = tracker.analyze_video(vpath)
            if track_res.peak_contact_score < min_contact_score or track_res.ball_detection_rate <= 0.02:
                skipped += 1
                if has_tqdm:
                    pbar.set_postfix(tubes=processed_tubes, skip=skipped, fail=failed)
                continue

            is_replay = ("replay" in src_type.lower()) or base_pid.startswith("rep_")
            max_ang = max(1, angles_per_replay) if is_replay else 1
            peak_centers = tracker.select_multi_angle_peaks(
                track_res,
                max_angles=max_ang,
                min_contact_score=min_contact_score,
            )

            cls_id = int(row.get("class_id", 0))
            cls_name = ID_TO_CLASS.get(cls_id, "no_foul")

            for ang_i, c_frame in enumerate(peak_centers):
                rgb_tube, role_kin = tracker.extract_tube_and_role_pose(
                    vpath,
                    track_res,
                    center_frame=c_frame,
                    tube_frames=profile.tube_frames,
                    tube_size=profile.tube_size,
                    run_pose=True,
                )
                sub_pid = f"{base_pid}_ang{ang_i}" if len(peak_centers) > 1 else base_pid
                fname = f"{sub_pid}.pt"
                payload = {
                    "play_id": sub_pid,
                    "base_play_id": base_pid,
                    "angle_idx": ang_i,
                    "source": src_type,
                    "game_id": str(row.get("game_id") or ""),
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "player_committing": str(row.get("player_committing") or ""),
                    "player_disadvantaged": str(row.get("player_disadvantaged") or ""),
                    "raw_call_type": str(row.get("raw_call_type") or ""),
                    "rgb_tube": rgb_tube,
                    "role_kinematics": role_kin,
                    "offense_team_color": track_res.offense_team_color,
                    "defense_team_color": track_res.defense_team_color,
                    "peak_frame_idx": int(c_frame),
                    "peak_timestamp_sec": float(c_frame / track_res.fps),
                    "peak_contact_score": float(track_res.frame_tracks[c_frame].contact_score),
                    "ball_detection_rate": float(track_res.ball_detection_rate),
                }
                torch.save(payload, out_dir / fname)
                manifest_entries[fname] = {
                    "play_id": sub_pid,
                    "base_play_id": base_pid,
                    "class_id": cls_id,
                    "class_name": cls_name,
                }
                processed_tubes += 1

            processed_clips += 1
        except Exception as exc:
            logger.warning("Failed preprocessing %s (%s): %s", base_pid, vpath.name, exc)
            failed += 1

        if has_tqdm:
            pbar.set_postfix(tubes=processed_tubes, skip=skipped, fail=failed)

    if manifest_entries:
        _update_tubes_manifest(out_dir, manifest_entries)

    summary = {
        "processed_clips": processed_clips,
        "processed_tubes": processed_tubes,
        "skipped": skipped,
        "failed": failed,
        "synthetic": False,
    }
    logger.info("Stage 2 Preprocessing complete: %s", summary)
    return summary
