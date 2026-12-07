"""Stage 2 Preprocessing: High-VRAM T4 GPU Super-Batcher (`224` YOLO / `384` Pose) & Normal-RAM Safe Streaming."""

from __future__ import annotations

import gc
import json
import logging
import shutil
import sys
import threading
import uuid
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from ai_ref.data.drive_cache import save_tubes_to_drive_tar
from ai_ref.profiles import HardwareProfile, release_gpu_memory
from ai_ref.scrapers.unified_builder import load_metadata_csv
from ai_ref.tracking.ball_tracker import BallCentricTracker, DecodedClipScan, decode_video_scan_frames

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


def _load_tubes_manifest(out_dir: Path) -> Dict[str, Dict[str, Any]]:
    manifest_path = out_dir / "tubes_manifest.json"
    if manifest_path.exists():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _write_tubes_manifest(out_dir: Path, manifest: Dict[str, Dict[str, Any]]) -> None:
    manifest_path = out_dir / "tubes_manifest.json"
    manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")


def _update_tubes_manifest(out_dir: Path, entries: Dict[str, Dict[str, Any]]) -> None:
    existing = _load_tubes_manifest(out_dir)
    existing.update(entries)
    _write_tubes_manifest(out_dir, existing)


def get_tubes_dataset_stats(tubes_dir: Path = TUBES_DIR) -> Dict[str, Any]:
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
    """Generate deterministic, temporally dynamic 3-class synthetic tubes for offline smoke testing."""
    ensure_data_directories()
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    created = 0
    manifest_entries: Dict[str, Dict[str, Any]] = {}
    t_grid = np.linspace(0.0, 1.0, num=tube_frames, dtype=np.float32)
    bump = np.exp(-((t_grid - 0.52) ** 2) / 0.045).astype(np.float32)

    for class_id, class_name in ID_TO_CLASS.items():
        for idx in range(num_samples_per_class):
            play_id = f"synth_{class_name}_{idx:03d}"
            frames = np.full((tube_frames, tube_size, tube_size, 3), 38, dtype=np.uint8)
            ball_r = max(4, tube_size // 18)
            p_w = max(8, tube_size // 7)
            p_h = max(20, tube_size // 3)

            for t in range(tube_frames):
                frac = float(t_grid[t])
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

                canvas[
                    max(0, oy - p_h // 2) : min(tube_size, oy + p_h // 2),
                    max(0, ox - p_w // 2) : min(tube_size, ox + p_w // 2),
                ] = [40, 95, 220]
                canvas[
                    max(0, dy - p_h // 2) : min(tube_size, dy + p_h // 2),
                    max(0, dx - p_w // 2) : min(tube_size, dx + p_w // 2),
                ] = [225, 225, 235]

                bx = int(np.clip(ox + p_w // 2, ball_r, tube_size - ball_r - 1))
                by = int(np.clip(oy - p_h // 4 - int(8 * np.sin(np.pi * frac)), ball_r, tube_size - ball_r - 1))
                yy, xx = np.ogrid[:tube_size, :tube_size]
                mask = (xx - bx) ** 2 + (yy - by) ** 2 <= ball_r**2
                canvas[mask] = [245, 120, 25]

            tube_tensor = torch.from_numpy(frames).permute(3, 0, 1, 2).contiguous()
            role_kin = torch.zeros((tube_frames, ROLE_KINEMATIC_DIM), dtype=torch.float32)
            b_t = torch.from_numpy(bump)
            if class_id == 0:
                role_kin[:, 3] = 0.78 - 0.18 * b_t
                role_kin[:, 7] = 0.65
                role_kin[:, 10] = 0.45
                role_kin[:, 11] = 0.12 * (1.0 - 0.5 * b_t)
                role_kin[:, 13] = 0.90
            elif class_id == 1:
                role_kin[:, 2] = 0.42 * b_t
                role_kin[:, 5] = 0.35 + 0.60 * b_t
                role_kin[:, 6] = 0.70 * b_t
                role_kin[:, 7] = 0.12
                role_kin[:, 10] = 0.35 - 0.28 * b_t
                role_kin[:, 13] = 0.52 - 0.20 * b_t
            else:
                role_kin[:, 2] = 0.46 * b_t
                role_kin[:, 4] = 0.85 * (1.0 - 0.3 * torch.from_numpy(t_grid))
                role_kin[:, 7] = 0.95
                role_kin[:, 8] = 0.90 * b_t
                role_kin[:, 12] = 0.85 * b_t
                role_kin[:, 14] = 0.55 * b_t

            payload = {
                "play_id": play_id,
                "base_play_id": play_id,
                "source": "synthetic_demo",
                "class_id": int(class_id),
                "class_name": class_name,
                "rgb_tube": tube_tensor,
                "role_kinematics": role_kin,
                "ball_box_side": int(tube_size),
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
    ball_box_scale: float = 1.0,
    output_dir: Path = TUBES_DIR,
    shared_tracker: Optional[BallCentricTracker] = None,
    cached_track_and_tube: Optional[Tuple[Any, torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, Any]:
    ensure_data_directories()
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vpath = resolve_path(video_path)
    cls_id = int(class_id)
    cls_name = ID_TO_CLASS[cls_id]
    if cached_track_and_tube is not None:
        track_res, rgb_tube, role_kin = cached_track_and_tube
    else:
        owns_tracker = shared_tracker is None
        tracker = shared_tracker or BallCentricTracker(profile=profile, ball_box_scale=ball_box_scale)
        try:
            track_res = tracker.analyze_video(
                vpath, start_sec=start_sec, end_sec=end_sec, ball_box_scale=ball_box_scale
            )
            rgb_tube, role_kin = tracker.extract_tube_and_role_pose(
                vpath,
                track_res,
                center_frame=track_res.peak_frame_idx,
                tube_frames=profile.tube_frames,
                tube_size=profile.tube_size,
                run_pose=True,
            )
        finally:
            if owns_tracker:
                tracker.release_memory()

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
        "ball_box_side": int(track_res.ball_box_side),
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


def _submit_chunk_decode(
    pool: ThreadPoolExecutor,
    chunk_rows: Sequence[Dict[str, Any]],
    profile: HardwareProfile,
) -> List[Future[Tuple[Dict[str, Any], Optional[DecodedClipScan], Optional[str]]]]:
    """Submit `chunk_rows` directly to `pool` without nested ThreadPoolExecutor starvation."""

    def _one(row: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[DecodedClipScan], Optional[str]]:
        try:
            dec = decode_video_scan_frames(
                video_path=row["_resolved_video"],
                max_live_play_sec=profile.max_live_play_sec,
                scan_fps=profile.scan_fps,
                yolo_imgsz=profile.yolo_imgsz,
                compute_cpu_hists=False,
            )
            return row, dec, None
        except Exception as exc:
            return row, None, str(exc)

    return [pool.submit(_one, r) for r in chunk_rows]


def preprocess_onball_videos(
    profile: HardwareProfile,
    metadata_csv: Path = UNIFIED_METADATA_CSV,
    output_dir: Path = TUBES_DIR,
    raw_dir: Optional[Path] = None,
    max_clips: int = 0,
    angles_per_replay: int = 2,
    overwrite: bool = False,
    min_contact_score: float = 0.12,
    synthetic_if_empty: bool = False,
    allow_hf_download: bool = True,
    cleanup_raw_after_crop: bool = False,
    drive_checkpoint_tar: Optional[Path] = None,
    checkpoint_every_clips: int = 200,
) -> Dict[str, Any]:
    """
    High-VRAM GPU `AutoBackend` Super-Batched Preprocessor (`256` YOLO / `512` Pose on T4) + Overnight Resume:
      - Utilizes 7–10 GB of the 15 GB T4 GPU VRAM via direct FP16 `AutoBackend` + `NMS` super-batches
        (zero CPU `LetterBox` or `Results` overhead), GPU 3D-histogram shot cuts, and GPU zero-reopen cropping.
      - Overlaps background CPU H.264 decoding with GPU execution via double-buffered 8-clip chunks
        (`~2.6 GB` total CPU RAM, `< 6.0 GB` RSS on 12.7 GB Normal-RAM Colab) and atomically checkpoints
        `.pt` tubes to Google Drive every `checkpoint_every_clips` so overnight disconnects never lose progress.
    """
    ensure_data_directories()
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_stems = get_isolated_test_stems()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rows = load_metadata_csv(metadata_csv)
    known_ids = {str(r["play_id"]) for r in rows}
    scan_raw_dir = resolve_path(raw_dir) if raw_dir is not None else (
        RAW_DIR if resolve_path(metadata_csv) == resolve_path(UNIFIED_METADATA_CSV) else None
    )
    if scan_raw_dir is not None:
        for cls_name in CLASS_NAMES:
            cls_folder = scan_raw_dir / cls_name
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
            return {
                "processed_tubes": synth_count,
                "processed_clips": synth_count,
                "skipped": 0,
                "failed": 0,
                "peak_vram_gb": 0.0,
                "synthetic": True,
            }
        logger.warning("No downloaded MP4 clips found to preprocess.")
        return {
            "processed_tubes": 0,
            "processed_clips": 0,
            "skipped": 0,
            "failed": 0,
            "peak_vram_gb": 0.0,
            "synthetic": False,
        }

    pending_rows: List[Dict[str, Any]] = []
    skipped = 0
    for row in candidates:
        base_pid = str(row["play_id"])
        if not overwrite and ((out_dir / f"{base_pid}.pt").exists() or (out_dir / f"{base_pid}_ang0.pt").exists()):
            skipped += 1
        else:
            pending_rows.append(row)

    if not pending_rows:
        logger.info("All %d clips already preprocessed in %s!", skipped, out_dir)
        return {
            "processed_clips": 0,
            "processed_tubes": 0,
            "skipped": skipped,
            "failed": 0,
            "peak_vram_gb": 0.0,
            "synthetic": False,
        }

    tracker = BallCentricTracker(profile=profile, allow_hf_download=allow_hf_download)
    tracker._ensure_yolo()
    tracker._ensure_pose_yolo()

    chunk_size = max(1, profile.preprocess_chunk_clips)
    chunks: List[List[Dict[str, Any]]] = [
        pending_rows[i : i + chunk_size] for i in range(0, len(pending_rows), chunk_size)
    ]

    processed_clips = 0
    processed_tubes = 0
    failed = 0
    clips_since_ckpt = 0
    peak_vram_gb = 0.0
    manifest_mem = _load_tubes_manifest(out_dir)
    manifest_dirty = False
    final_yolo_batch = tracker._active_yolo_batch
    final_pose_batch = tracker._active_pose_batch
    # Zero-reopen GPU cropping when scan cadence >= 9.5 Hz and scan width >= 736px (e.g. `colab-t4` 768px/960px @ 10Hz)
    use_zero_reopen_gpu_crop = (profile.scan_fps >= 9.5) and (profile.yolo_imgsz >= 736)
    use_double_buffer = bool(profile.high_ram or (profile.name == "colab-t4" and profile.sys_ram_gb >= 10.0))

    try:
        from tqdm.std import tqdm

        pbar = tqdm(
            total=len(pending_rows),
            desc=f"GPU Super-Batch [{profile.name} | yolo={profile.yolo_batch_size} pose={profile.pose_batch_size}]",
            unit="clip",
            file=sys.stdout,
            mininterval=1.0,
            dynamic_ncols=True,
        )
        has_tqdm = True
    except ImportError:
        pbar = None
        has_tqdm = False

    def _collect_decode_futures(
        futs: Sequence[Future[Tuple[Dict[str, Any], Optional[DecodedClipScan], Optional[str]]]],
        chunk_rows: Sequence[Dict[str, Any]],
    ) -> List[Tuple[Dict[str, Any], Optional[DecodedClipScan], Optional[str]]]:
        results: List[Tuple[Dict[str, Any], Optional[DecodedClipScan], Optional[str]]] = []
        for row_item, fut in zip(chunk_rows, futs):
            try:
                results.append(fut.result(timeout=35.0))
            except FutureTimeoutError:
                fut.cancel()
                results.append((row_item, None, "Video decode timed out (>35s)"))
            except Exception as exc:
                results.append((row_item, None, str(exc)))
        return results

    bg_ckpt_thread: Optional[threading.Thread] = None
    cpu_pool = ThreadPoolExecutor(max_workers=max(1, profile.decode_workers))
    try:
        next_futs: Optional[List[Future[Tuple[Dict[str, Any], Optional[DecodedClipScan], Optional[str]]]]] = None
        if use_double_buffer:
            next_futs = _submit_chunk_decode(cpu_pool, chunks[0], profile)

        for c_idx in range(len(chunks)):
            if use_double_buffer and next_futs is not None:
                decoded_results = _collect_decode_futures(next_futs, chunks[c_idx])
                if c_idx + 1 < len(chunks):
                    next_futs = _submit_chunk_decode(cpu_pool, chunks[c_idx + 1], profile)
                else:
                    next_futs = None
            else:
                cur_futs = _submit_chunk_decode(cpu_pool, chunks[c_idx], profile)
                decoded_results = _collect_decode_futures(cur_futs, chunks[c_idx])

            valid_pairs: List[Tuple[Dict[str, Any], DecodedClipScan]] = []
            for row, dec, err in decoded_results:
                if dec is None:
                    logger.warning("Decode failed for %s: %s", row.get("play_id"), err)
                    failed += 1
                    if has_tqdm and pbar is not None:
                        pbar.update(1)
                else:
                    valid_pairs.append((row, dec))
            del decoded_results

            if valid_pairs:
                # 1. Cross-clip FP16 GPU Super-Batch for Basketball-YOLO11s
                decoded_scans = [vp[1] for vp in valid_pairs]
                super_dets = tracker.detect_super_batch_clips(decoded_scans)

                pending_tubes_meta: List[Dict[str, Any]] = []
                crop_sequences_rgb: List[List[np.ndarray]] = []
                base_kin_sequences: List[np.ndarray] = []
                hint_sequences: List[List[Tuple[float, float, float, float, float, float]]] = []
                chunk_manifest: Dict[str, Dict[str, Any]] = {}
                raw_files_completed: List[Path] = []

                # 2. Solve Kalman + Role tracks & crop tubes (GPU zero-reopen on `colab-t4`, exact full-res on `local-lite`)
                for (row, dec), clip_dets in zip(valid_pairs, super_dets):
                    base_pid = str(row["play_id"])
                    src_type = str(row.get("source") or "unknown")
                    cls_id = int(row.get("class_id", 0))
                    cls_name = ID_TO_CLASS.get(cls_id, "no_foul")
                    try:
                        track_res = tracker.build_tracking_from_decoded(dec, clip_dets)
                        if track_res.peak_contact_score < min_contact_score or track_res.ball_detection_rate <= 0.02:
                            skipped += 1
                            continue

                        is_replay = ("replay" in src_type.lower()) or base_pid.startswith("rep_")
                        max_ang = max(1, angles_per_replay) if is_replay else 1
                        peak_centers = tracker.select_multi_angle_peaks(
                            track_res,
                            max_angles=max_ang,
                            min_contact_score=min_contact_score,
                        )
                        has_hints = len(track_res.frame_crop_hints) == len(track_res.frame_tracks)

                        if use_zero_reopen_gpu_crop:
                            for ang_i, c_frame in enumerate(peak_centers):
                                sub_pid = f"{base_pid}_ang{ang_i}" if len(peak_centers) > 1 else base_pid
                                crops_rgb, b_kin = tracker.crop_tube_from_decoded_ram(
                                    dec,
                                    track_res,
                                    center_frame=c_frame,
                                    tube_frames=profile.tube_frames,
                                    tube_size=profile.tube_size,
                                )
                                win_indices = tracker._compute_window_indices(
                                    track_res, center_frame=c_frame, tube_frames=profile.tube_frames
                                )
                                win_hints = [
                                    track_res.frame_crop_hints[int(fi)]
                                    if has_hints
                                    else (0.50, 0.45, -1.0, -1.0, -1.0, -1.0)
                                    for fi in win_indices
                                ]
                                crop_sequences_rgb.append(crops_rgb)
                                base_kin_sequences.append(b_kin)
                                hint_sequences.append(win_hints)
                                pending_tubes_meta.append(
                                    {
                                        "sub_pid": sub_pid,
                                        "base_pid": base_pid,
                                        "angle_idx": ang_i,
                                        "source": src_type,
                                        "game_id": str(row.get("game_id") or ""),
                                        "class_id": cls_id,
                                        "class_name": cls_name,
                                        "player_committing": str(row.get("player_committing") or ""),
                                        "player_disadvantaged": str(row.get("player_disadvantaged") or ""),
                                        "raw_call_type": str(row.get("raw_call_type") or ""),
                                        "ball_box_side": int(track_res.ball_box_side),
                                        "peak_frame_idx": int(c_frame),
                                        "peak_timestamp_sec": float(c_frame / track_res.fps),
                                        "peak_contact_score": float(track_res.frame_tracks[c_frame].contact_score),
                                        "ball_detection_rate": float(track_res.ball_detection_rate),
                                    }
                                )
                        else:
                            raw_windows = tracker.extract_multi_window_tubes_and_poses(
                                video_path=row["_resolved_video"],
                                track_result=track_res,
                                center_frames=peak_centers,
                                tube_frames=profile.tube_frames,
                                tube_size=profile.tube_size,
                                run_pose=False,
                            )
                            for ang_i, (c_frame, (rgb_t, kin_t)) in enumerate(zip(peak_centers, raw_windows)):
                                sub_pid = f"{base_pid}_ang{ang_i}" if len(peak_centers) > 1 else base_pid
                                win_indices = tracker._compute_window_indices(
                                    track_res, center_frame=c_frame, tube_frames=profile.tube_frames
                                )
                                crops_rgb = [
                                    rgb_t[:, t_i].permute(1, 2, 0).numpy() for t_i in range(rgb_t.shape[1])
                                ]
                                win_hints = [
                                    track_res.frame_crop_hints[int(fi)]
                                    if has_hints
                                    else (0.50, 0.45, -1.0, -1.0, -1.0, -1.0)
                                    for fi in win_indices
                                ]
                                crop_sequences_rgb.append(crops_rgb)
                                base_kin_sequences.append(kin_t.numpy())
                                hint_sequences.append(win_hints)
                                pending_tubes_meta.append(
                                    {
                                        "sub_pid": sub_pid,
                                        "base_pid": base_pid,
                                        "angle_idx": ang_i,
                                        "source": src_type,
                                        "game_id": str(row.get("game_id") or ""),
                                        "class_id": cls_id,
                                        "class_name": cls_name,
                                        "player_committing": str(row.get("player_committing") or ""),
                                        "player_disadvantaged": str(row.get("player_disadvantaged") or ""),
                                        "raw_call_type": str(row.get("raw_call_type") or ""),
                                        "ball_box_side": int(track_res.ball_box_side),
                                        "peak_frame_idx": int(c_frame),
                                        "peak_timestamp_sec": float(c_frame / track_res.fps),
                                        "peak_contact_score": float(track_res.frame_tracks[c_frame].contact_score),
                                        "ball_detection_rate": float(track_res.ball_detection_rate),
                                    }
                                )
                        processed_clips += 1
                        clips_since_ckpt += 1
                        raw_files_completed.append(Path(row["_resolved_video"]))
                    except Exception as exc:
                        logger.warning("Failed tracking/cropping %s: %s", base_pid, exc)
                        failed += 1
                    finally:
                        if has_tqdm and pbar is not None:
                            pbar.update(1)

                # Free decoded raw video scan buffers BEFORE launching Pose GPU super-batch
                del decoded_scans
                del valid_pairs
                del super_dets
                if not profile.high_ram:
                    gc.collect()

                # 3. Cross-clip FP16 GPU Super-Batch for YOLOv11-Pose
                if crop_sequences_rgb:
                    refined_kins = tracker.refine_pose_super_batch(
                        crop_sequences_rgb,
                        base_kin_sequences,
                        crop_hint_sequences=hint_sequences,
                    )
                    for meta_info, crops_rgb, r_kin in zip(pending_tubes_meta, crop_sequences_rgb, refined_kins):
                        arr = np.stack(crops_rgb, axis=0)
                        rgb_tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()
                        kin_tensor = torch.from_numpy(r_kin.astype(np.float32)).contiguous()
                        fname = f"{meta_info['sub_pid']}.pt"
                        payload = {
                            "play_id": meta_info["sub_pid"],
                            "base_play_id": meta_info["base_pid"],
                            "angle_idx": meta_info["angle_idx"],
                            "source": meta_info["source"],
                            "game_id": meta_info["game_id"],
                            "class_id": meta_info["class_id"],
                            "class_name": meta_info["class_name"],
                            "player_committing": meta_info["player_committing"],
                            "player_disadvantaged": meta_info["player_disadvantaged"],
                            "raw_call_type": meta_info["raw_call_type"],
                            "rgb_tube": rgb_tensor,
                            "role_kinematics": kin_tensor,
                            "ball_box_side": meta_info["ball_box_side"],
                            "peak_frame_idx": meta_info["peak_frame_idx"],
                            "peak_timestamp_sec": meta_info["peak_timestamp_sec"],
                            "peak_contact_score": meta_info["peak_contact_score"],
                            "ball_detection_rate": meta_info["ball_detection_rate"],
                        }
                        torch.save(payload, out_dir / fname)
                        chunk_manifest[fname] = {
                            "play_id": meta_info["sub_pid"],
                            "base_play_id": meta_info["base_pid"],
                            "class_id": meta_info["class_id"],
                            "class_name": meta_info["class_name"],
                        }
                        processed_tubes += 1

                    manifest_mem.update(chunk_manifest)
                    manifest_dirty = True
                    del crop_sequences_rgb, base_kin_sequences, hint_sequences, refined_kins

                # Auto disk guard: delete already-converted raw MP4s if requested or if free disk < 10 GB on Colab
                free_disk_gb = shutil.disk_usage(out_dir).free / (1024**3)
                if cleanup_raw_after_crop or (profile.is_colab and free_disk_gb < 10.0):
                    for rmp4 in raw_files_completed:
                        rmp4.unlink(missing_ok=True)

                # Non-blocking background Drive `.tar` checkpoint so GPU loop NEVER pauses on Drive FUSE I/O
                if (
                    drive_checkpoint_tar is not None
                    and checkpoint_every_clips > 0
                    and clips_since_ckpt >= checkpoint_every_clips
                    and (bg_ckpt_thread is None or not bg_ckpt_thread.is_alive())
                ):
                    if manifest_dirty:
                        _write_tubes_manifest(out_dir, manifest_mem)
                        manifest_dirty = False
                    clips_since_ckpt = 0

                    def _bg_save_tar(tar_dest: Path, t_dir: Path) -> None:
                        try:
                            save_tubes_to_drive_tar(tar_dest, tubes_dir=t_dir)
                        except Exception as ckpt_exc:
                            logger.warning("Incremental Drive tar flush skipped: %s", ckpt_exc)

                    bg_ckpt_thread = threading.Thread(
                        target=_bg_save_tar,
                        args=(drive_checkpoint_tar, out_dir),
                        daemon=True,
                    )
                    bg_ckpt_thread.start()

            final_yolo_batch = tracker._active_yolo_batch
            final_pose_batch = tracker._active_pose_batch
            if torch.cuda.is_available():
                peak_vram_gb = max(peak_vram_gb, round(torch.cuda.max_memory_allocated() / (1024**3), 2))

            if has_tqdm and pbar is not None:
                postfix: Dict[str, Any] = {
                    "tubes": processed_tubes,
                    "skip": skipped,
                    "fail": failed,
                }
                if torch.cuda.is_available():
                    postfix["peak_vram"] = f"{peak_vram_gb:.1f}GB"
                pbar.set_postfix(**postfix)
    finally:
        cpu_pool.shutdown(wait=False, cancel_futures=True)
        if manifest_dirty:
            _write_tubes_manifest(out_dir, manifest_mem)
        if bg_ckpt_thread is not None and bg_ckpt_thread.is_alive():
            bg_ckpt_thread.join(timeout=45.0)
        if has_tqdm and pbar is not None:
            pbar.close()
        if torch.cuda.is_available():
            peak_vram_gb = max(peak_vram_gb, round(torch.cuda.max_memory_allocated() / (1024**3), 2))
        tracker.release_memory()
        release_gpu_memory()

    summary = {
        "processed_clips": processed_clips,
        "processed_tubes": processed_tubes,
        "skipped": skipped,
        "failed": failed,
        "yolo_super_batch": final_yolo_batch,
        "pose_super_batch": final_pose_batch,
        "peak_vram_gb": peak_vram_gb,
        "synthetic": False,
    }
    logger.info("Stage 2 GPU Super-Batched Preprocessing complete: %s", summary)
    return summary
