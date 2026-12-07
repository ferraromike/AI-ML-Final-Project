"""Unified On-Ball Dataset Builder combining Pre-Seeded Repo Metadata + Live NBA Replay/L2M Scrapers."""

from __future__ import annotations

import csv
import logging
import re
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from ai_ref.constants import (
    L2M_METADATA_CSV,
    PROJECT_ROOT,
    REPLAY_METADATA_CSV,
    TEST_DIR,
    TUBES_DIR,
    UNIFIED_METADATA_COLUMNS,
    UNIFIED_METADATA_CSV,
    ensure_data_directories,
    resolve_path,
)
from ai_ref.scrapers.http_utils import (
    build_http_session,
    download_video_file,
    write_rows_to_csv,
)
from ai_ref.scrapers.l2m_scraper import scrape_l2m_onball_metadata
from ai_ref.scrapers.replay_scraper import scrape_replay_onball_metadata

logger = logging.getLogger("ai_ref.scrapers.unified")


def _get_test_stems() -> Set[str]:
    resolved = resolve_path(TEST_DIR)
    if not resolved.exists():
        return set()
    stems: Set[str] = set()
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm"):
        for f in resolved.glob(ext):
            stems.add(f.stem)
    return stems


def load_metadata_csv(csv_path: Path = UNIFIED_METADATA_CSV) -> List[Dict[str, Any]]:
    """Read unified on-ball play metadata rows from CSV."""
    resolved = resolve_path(csv_path)
    if not resolved.exists():
        return []
    with open(resolved, "r", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        r["class_id"] = int(r.get("class_id", 0) or 0)
    return rows


def _adapt_replay_url_quality(mp4_url: str, quality: str = "hd") -> str:
    url = str(mp4_url or "").strip()
    if not url:
        return ""
    target_res = "1280x720" if quality == "hd" else "320x180"
    return re.sub(r"_(?:1280x720|320x180)\.mp4$", f"_{target_res}.mp4", url, flags=re.I)


def seed_from_repo_datasets(
    quality: str = "hd",
    write_csvs: bool = False,
) -> List[Dict[str, Any]]:
    """
    Load verified ON-BALL plays (`no_foul`, `defensive_foul`, `offensive_foul`) from
    bundled `data/metadata/{onball_plays,replay_onball,l2m_onball}.csv` manifests so
    Colab and Local runs have 8,000+ verified plays & direct CDN MP4 URLs out-of-the-box.
    """
    ensure_data_directories()
    test_stems = _get_test_stems()
    merged: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for src_csv in (UNIFIED_METADATA_CSV, REPLAY_METADATA_CSV, L2M_METADATA_CSV):
        for row in load_metadata_csv(src_csv):
            pid = str(row.get("play_id") or "").strip()
            if not pid or pid in seen_ids or pid in test_stems:
                continue
            row_copy = dict(row)
            if row_copy.get("mp4_url"):
                row_copy["mp4_url"] = _adapt_replay_url_quality(str(row_copy["mp4_url"]), quality=quality)
                url_stem = Path(str(row_copy["mp4_url"]).split("?")[0]).stem
                if url_stem in test_stems:
                    continue
            seen_ids.add(pid)
            merged.append(row_copy)

    if write_csvs and merged:
        write_rows_to_csv(UNIFIED_METADATA_CSV, UNIFIED_METADATA_COLUMNS, merged)
        logger.info("Seeded %d on-ball plays -> %s", len(merged), UNIFIED_METADATA_CSV)
    return merged


def ensure_demo_test_clip(
    metadata_csv: Path = UNIFIED_METADATA_CSV,
    test_dir: Path = TEST_DIR,
) -> Optional[Path]:
    """Ensure at least one playable basketball `.mp4` exists in `data/test/` (fetching 1 CDN clip on fresh Colab clones)."""
    ensure_data_directories()
    resolved_test = resolve_path(test_dir)
    for ext in ("*.mp4", "*.mov", "*.webm"):
        existing = sorted(resolved_test.glob(ext))
        if existing:
            return existing[0]

    local_fallback = PROJECT_ROOT / "off_foul_cavsheat.mp4"
    if local_fallback.exists() and local_fallback.stat().st_size >= 10_240:
        return local_fallback

    rows = load_metadata_csv(metadata_csv)
    session = build_http_session(retries=1, pool_maxsize=4)
    for row in rows[:25]:
        mp4_url = str(row.get("mp4_url") or "").strip()
        pid = str(row.get("play_id") or "demo_play").strip()
        if not mp4_url:
            continue
        dest = resolved_test / f"demo_{pid}.mp4"
        if download_video_file(session, mp4_url, dest, timeout=10, max_wall_sec=20.0):
            return dest
    return None


def download_dataset_videos(
    rows: List[Dict[str, Any]],
    max_clips: int = 0,
    workers: int = 12,
    quality: str = "hd",
    base_dir: Path = PROJECT_ROOT,
) -> int:
    """
    Download MP4 clips referenced in `rows` with balanced round-robin ordering across classes
    (`no_foul`, `defensive_foul`, `offensive_foul`) and non-blocking straggler timeouts.
    """
    ensure_data_directories()
    eff_workers = max(1, min(int(workers), 16))
    session = build_http_session(retries=1, pool_maxsize=max(8, eff_workers * 2))
    test_stems = _get_test_stems()

    usable_rows: List[Dict[str, Any]] = []
    for r in rows:
        pid = str(r.get("play_id") or "").strip()
        if not pid or pid in test_stems:
            continue
        url = str(r.get("mp4_url") or "").strip()
        rel_path = str(r.get("video_path") or "").strip()
        if not rel_path:
            continue
        dest = resolve_path(rel_path, base_dir=base_dir)
        if url or (dest.exists() and dest.stat().st_size >= 10_240):
            usable_rows.append(r)

    by_class: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in usable_rows:
        cid = int(r.get("class_id", 0))
        by_class.setdefault(cid, []).append(r)

    interleaved: List[Dict[str, Any]] = []
    max_len = max((len(v) for v in by_class.values()), default=0)
    for i in range(max_len):
        for cid in (0, 1, 2):
            bucket = by_class.get(cid, [])
            if i < len(bucket):
                interleaved.append(bucket[i])

    targets = interleaved[:max_clips] if max_clips > 0 else interleaved
    if not targets:
        return 0

    downloaded = 0
    tubes_root = resolve_path(TUBES_DIR, base_dir=base_dir)

    def _task(row: Dict[str, Any]) -> bool:
        pid = str(row.get("play_id") or "").strip()
        if pid and ((tubes_root / f"{pid}.pt").exists() or (tubes_root / f"{pid}_ang0.pt").exists()):
            return True
        rel_path = str(row.get("video_path") or "").strip()
        if not rel_path:
            return False
        dest = resolve_path(rel_path, base_dir=base_dir)
        if dest.exists() and dest.stat().st_size >= 10_240:
            return True
        url = _adapt_replay_url_quality(str(row.get("mp4_url") or ""), quality=quality)
        if not url:
            return False
        return download_video_file(session, url, dest, timeout=10, max_wall_sec=24.0)

    try:
        from tqdm.std import tqdm

        pbar = tqdm(
            total=len(targets),
            desc="Preparing MP4 clips",
            unit="clip",
            file=sys.stdout,
            mininterval=1.0,
            dynamic_ncols=True,
        )
    except ImportError:
        pbar = None

    pool = ThreadPoolExecutor(max_workers=eff_workers)
    try:
        pending = {pool.submit(_task, r) for r in targets}
        while pending:
            done, pending = wait(pending, timeout=30.0, return_when=FIRST_COMPLETED)
            if not done:
                logger.warning("Aborting %d stalled CDN video downloads after 30s idle timeout.", len(pending))
                for f in pending:
                    f.cancel()
                break
            for fut in done:
                try:
                    if fut.result():
                        downloaded += 1
                except Exception:
                    pass
                if pbar is not None:
                    pbar.update(1)
    finally:
        if pbar is not None:
            pbar.close()
        pool.shutdown(wait=False, cancel_futures=True)
        try:
            session.close()
        except Exception:
            pass

    logger.info("Downloaded/verified %d / %d on-ball MP4 video clips.", downloaded, len(targets))
    return downloaded


def build_unified_onball_dataset(
    l2m_max_games: int = 25,
    l2m_include_archive: bool = False,
    replay_seasons: Sequence[str] = ("2026-27", "2025-26", "2024-25", "2023-24"),
    replay_max_inspect: int = 600,
    replay_quality: str = "hd",
    max_download_clips: int = 180,
    download_videos: bool = True,
    workers: int = 6,
    use_seed_metadata: bool = True,
    run_live_scrape: bool = True,
    output_csv: Path = UNIFIED_METADATA_CSV,
) -> Dict[str, Any]:
    """
    Build unified ON-BALL dataset (`data/metadata/onball_plays.csv`):
      - Instantly loads/seeds 600+ verified on-ball plays when `use_seed_metadata=True`!
      - Optionally runs live scraping against `official.nba.com` (`run_live_scrape=True`)
        to pull the newest games and merges deduplicated plays seamlessly.
    """
    ensure_data_directories()

    seed_rows: List[Dict[str, Any]] = []
    if use_seed_metadata:
        existing = load_metadata_csv(output_csv)
        if existing:
            for r in existing:
                if r.get("mp4_url"):
                    r["mp4_url"] = _adapt_replay_url_quality(str(r["mp4_url"]), quality=replay_quality)
            seed_rows = existing
        else:
            seed_rows = seed_from_repo_datasets(quality=replay_quality, write_csvs=False)

    live_replay_rows: List[Dict[str, Any]] = []
    live_l2m_rows: List[Dict[str, Any]] = []

    if run_live_scrape:
        logger.info("Scraping NBA Last Two Minute (L2M) reports for on-ball plays...")
        l2m_cap = max(80, max_download_clips) if max_download_clips > 0 else 0
        live_l2m_rows = scrape_l2m_onball_metadata(
            max_games=l2m_max_games,
            include_archive=l2m_include_archive,
            resolve_videos=True,
            max_resolved_clips=l2m_cap,
            workers=workers,
        )

        logger.info("Scraping NBA Official Replay Archive for on-ball foul challenges...")
        live_replay_rows = scrape_replay_onball_metadata(
            seasons=replay_seasons,
            max_inspect=replay_max_inspect,
            quality=replay_quality,
            workers=workers,
        )

    merged: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    test_stems = _get_test_stems()
    # Put rows with direct CDN `mp4_url` first so Colab downloads succeed immediately
    ordered_candidates = [
        *live_replay_rows,
        *live_l2m_rows,
        *[r for r in seed_rows if r.get("mp4_url")],
        *[r for r in seed_rows if not r.get("mp4_url")],
    ]
    for row in ordered_candidates:
        pid = str(row["play_id"])
        if pid not in seen_ids and pid not in test_stems:
            seen_ids.add(pid)
            merged.append(row)

    if merged:
        write_rows_to_csv(output_csv, UNIFIED_METADATA_COLUMNS, merged)

    downloaded = 0
    if download_videos and merged:
        downloaded = download_dataset_videos(
            merged,
            max_clips=max_download_clips,
            workers=workers,
            quality=replay_quality,
        )

    class_counts = Counter(str(r["class_name"]) for r in merged)
    source_counts = Counter(str(r["source"]) for r in merged)

    summary = {
        "total_plays": len(merged),
        "downloaded_videos": downloaded,
        "by_class": dict(class_counts),
        "by_source": dict(source_counts),
        "metadata_csv": str(output_csv),
    }
    logger.info("Unified On-Ball Dataset Summary: %s", summary)
    return summary
