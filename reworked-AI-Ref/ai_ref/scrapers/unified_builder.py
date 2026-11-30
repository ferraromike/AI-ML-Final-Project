"""Unified On-Ball Dataset Builder combining NBA Replay Archive + L2M Reports."""

from __future__ import annotations

import csv
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ai_ref.constants import (
    PROJECT_ROOT,
    UNIFIED_METADATA_COLUMNS,
    UNIFIED_METADATA_CSV,
    ensure_data_directories,
    resolve_path,
)
from ai_ref.scrapers.http_utils import build_http_session, download_video_file, write_rows_to_csv
from ai_ref.scrapers.l2m_scraper import scrape_l2m_onball_metadata
from ai_ref.scrapers.replay_scraper import scrape_replay_onball_metadata

logger = logging.getLogger("ai_ref.scrapers.unified")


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


def download_dataset_videos(
    rows: List[Dict[str, Any]],
    max_clips: int = 0,
    workers: int = 6,
    base_dir: Path = PROJECT_ROOT,
) -> int:
    """
    Download MP4 clips referenced in `rows` with balanced round-robin ordering across
    classes (`no_foul`, `defensive_foul`, `offensive_foul`) when `max_clips > 0`.
    """
    ensure_data_directories()
    session = build_http_session(pool_maxsize=max(8, workers * 2))

    # Interleave classes so capped downloads (--max-clips) maintain healthy class balance
    by_class: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in rows:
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
    downloaded = 0

    def _task(row: Dict[str, Any]) -> bool:
        url = str(row.get("mp4_url") or "").strip()
        rel_path = str(row.get("video_path") or "").strip()
        if not url or not rel_path:
            return False
        dest = resolve_path(rel_path, base_dir=base_dir)
        return download_video_file(session, url, dest)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_task, r) for r in targets]
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(as_completed(futures), total=len(futures), desc="Downloading MP4 clips", unit="clip")
        except ImportError:
            iterator = as_completed(futures)

        for fut in iterator:
            if fut.result():
                downloaded += 1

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
    output_csv: Path = UNIFIED_METADATA_CSV,
) -> Dict[str, Any]:
    """
    Scrape both NBA L2M Reports and the NBA Official Replay Archive from scratch,
    strictly filter to ON-BALL foul plays, merge into `data/metadata/onball_plays.csv`,
    and optionally download balanced MP4 clips.
    """
    ensure_data_directories()

    logger.info("Scraping NBA Last Two Minute (L2M) reports for on-ball plays...")
    l2m_cap = max(80, max_download_clips) if max_download_clips > 0 else 0
    l2m_rows = scrape_l2m_onball_metadata(
        max_games=l2m_max_games,
        include_archive=l2m_include_archive,
        resolve_videos=True,
        max_resolved_clips=l2m_cap,
        workers=workers,
    )

    logger.info("Scraping NBA Official Replay Archive for on-ball foul challenges...")
    replay_rows = scrape_replay_onball_metadata(
        seasons=replay_seasons,
        max_inspect=replay_max_inspect,
        quality=replay_quality,
        workers=workers,
    )

    merged: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in [*replay_rows, *l2m_rows]:
        pid = str(row["play_id"])
        if pid not in seen_ids:
            seen_ids.add(pid)
            merged.append(row)

    write_rows_to_csv(output_csv, UNIFIED_METADATA_COLUMNS, merged)

    downloaded = 0
    if download_videos and merged:
        downloaded = download_dataset_videos(
            merged,
            max_clips=max_download_clips,
            workers=workers,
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
