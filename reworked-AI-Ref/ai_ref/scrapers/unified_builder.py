"""Unified On-Ball Dataset Builder combining Pre-Seeded Repo Metadata + Live NBA Replay/L2M Scrapers."""

from __future__ import annotations

import csv
import logging
import os
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    normalize_game_id,
    write_rows_to_csv,
)
from ai_ref.scrapers.l2m_scraper import scrape_l2m_onball_metadata
from ai_ref.scrapers.onball_filter import classify_l2m_onball_play, classify_replay_onball_play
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
    Extract strictly verified ON-BALL plays (`no_foul`, `defensive_foul`, `offensive_foul`)
    from pre-scraped sibling repository CSVs (`NBA-Replay-Foul-Classifier` & `NBA-Foul-Classifier-WIP`)
    so Colab and Local runs have 600+ verified plays & direct CDN MP4 URLs out-of-the-box!
    """
    ensure_data_directories()
    repo_root = PROJECT_ROOT.parent
    test_stems = _get_test_stems()

    replay_seed_csv = repo_root / "NBA-Replay-Foul-Classifier" / "data" / "replay_metadata.csv"
    l2m_reviews_csv = repo_root / "NBA-Foul-Classifier-WIP" / "data" / "l2m_incorrect_fouls.csv"
    l2m_master_csv = repo_root / "NBA-Foul-Classifier-WIP" / "data" / "l2m_metadata.csv"

    replay_rows: List[Dict[str, Any]] = []
    l2m_rows: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    if replay_seed_csv.exists():
        with open(replay_seed_csv, "r", encoding="utf-8-sig") as handle:
            for entry in csv.DictReader(handle):
                title = str(entry.get("title") or "").strip()
                trigger = str(entry.get("trigger") or "").strip()
                ruling_text = str(entry.get("ruling_text") or "").strip()
                raw_mp4 = _adapt_replay_url_quality(str(entry.get("mp4_url") or ""), quality=quality)
                if not raw_mp4 or not ruling_text:
                    continue

                url_stem = Path(raw_mp4.split("?")[0]).stem
                if url_stem in test_stems:
                    continue

                verdict = classify_replay_onball_play(title, trigger, ruling_text, mp4_url=raw_mp4)
                if not verdict.is_onball or verdict.class_id is None or verdict.class_name is None:
                    continue

                gid = normalize_game_id(entry.get("game_id"))
                ops_id = re.sub(r"\D", "", str(entry.get("ops_video_id") or entry.get("archive_id") or "0"))
                play_id = f"rep_{gid}_{ops_id}"
                if play_id in seen_ids or play_id in test_stems or f"{gid}_{ops_id}" in test_stems:
                    continue
                seen_ids.add(play_id)

                clock_m = re.match(r"^([\d:.]+)\s+(\d+(?:st|nd|rd|th)\s+Quarter|OT\d*)", ruling_text, flags=re.I)
                clock_str = clock_m.group(1) if clock_m else ""
                period_str = clock_m.group(2) if clock_m else ""
                resolution = "OVERTURNED" if "overturned" in verdict.reason else "STANDS"

                replay_rows.append(
                    {
                        "play_id": play_id,
                        "source": "replay_archive",
                        "game_id": gid,
                        "season": str(entry.get("season") or ""),
                        "game_date": str(entry.get("game_date") or ""),
                        "period": period_str,
                        "clock": clock_str,
                        "player_committing": "",
                        "player_disadvantaged": "",
                        "raw_call_type": title,
                        "review_decision": resolution,
                        "onball_reason": verdict.reason,
                        "class_id": verdict.class_id,
                        "class_name": verdict.class_name,
                        "mp4_url": raw_mp4,
                        "video_path": f"data/raw/{verdict.class_name}/{play_id}.mp4",
                        "source_url": str(entry.get("permalink") or ""),
                        "description": ruling_text,
                    }
                )

    # Also harvest local L2M Shooting Fouls that either have comments or local raw MP4s
    comments_by_pid: Dict[str, Dict[str, str]] = {}
    if l2m_reviews_csv.exists():
        with open(l2m_reviews_csv, "r", encoding="utf-8-sig") as handle:
            for r in csv.DictReader(handle):
                pid_raw = str(r.get("play_id") or "").strip()
                if pid_raw:
                    comments_by_pid[pid_raw] = r

    if l2m_master_csv.exists():
        l2m_raw_root = repo_root / "NBA-Foul-Classifier-WIP"
        with open(l2m_master_csv, "r", encoding="utf-8-sig") as handle:
            for r in csv.DictReader(handle):
                orig_pid = str(r.get("play_id") or "").strip()
                if not orig_pid or orig_pid in test_stems:
                    continue
                extra = comments_by_pid.get(orig_pid, {})
                call_type = str(r.get("call_type") or extra.get("call_type") or "").strip()
                # Without full play-by-play comment text, restrict strictly to Shooting/Offensive Fouls
                # unless verbatim comment is available in `l2m_incorrect_fouls.csv`
                comment = str(extra.get("comments") or "").strip()
                if "SHOOTING" not in call_type.upper() and not comment:
                    continue

                decision = str(r.get("review_decision") or extra.get("review_decision") or "").strip()
                verdict = classify_l2m_onball_play(call_type, decision, comment)
                if not verdict.is_onball or verdict.class_id is None or verdict.class_name is None:
                    continue

                gid = normalize_game_id(r.get("game_id"))
                play_id = f"l2m_{orig_pid}"
                if play_id in seen_ids or play_id in test_stems:
                    continue

                # Check if raw clip exists locally in sibling folder
                sib_rel = str(r.get("video_path") or "").strip()
                sib_mp4 = (l2m_raw_root / sib_rel) if sib_rel else Path("")
                has_local_mp4 = sib_mp4.is_file() and sib_mp4.stat().st_size > 10_240
                # Only include in cross-machine CSV if it has a resolvable URL or exists locally
                ev_parts = orig_pid.split("_")
                ev_num = ev_parts[1] if len(ev_parts) >= 2 and ev_parts[1].isdigit() else ""
                src_page = (
                    f"https://official.nba.com/last-two-minute-report/?gameNo={gid}&eventNum={ev_num}"
                    if ev_num
                    else ""
                )
                if not has_local_mp4 and not src_page:
                    continue

                seen_ids.add(play_id)
                yr = int(gid[3:5]) if (len(gid) == 10 and gid[3:5].isdigit()) else 26
                season_lbl = f"20{yr:02d}-{(yr + 1) % 100:02d}"

                l2m_rows.append(
                    {
                        "play_id": play_id,
                        "source": "l2m",
                        "game_id": gid,
                        "season": season_lbl,
                        "game_date": str(extra.get("game_date") or ""),
                        "period": str(extra.get("period") or "Q4"),
                        "clock": str(extra.get("time_remaining") or ""),
                        "player_committing": str(r.get("player_committing") or ""),
                        "player_disadvantaged": str(r.get("player_disadvantaged") or ""),
                        "raw_call_type": call_type,
                        "review_decision": decision,
                        "onball_reason": verdict.reason,
                        "class_id": verdict.class_id,
                        "class_name": verdict.class_name,
                        "mp4_url": "",
                        "video_path": f"data/raw/{verdict.class_name}/{play_id}.mp4",
                        "source_url": src_page,
                        "description": comment,
                    }
                )

    merged = [*replay_rows, *l2m_rows]
    if write_csvs and merged:
        if replay_rows:
            write_rows_to_csv(REPLAY_METADATA_CSV, UNIFIED_METADATA_COLUMNS, replay_rows)
        if l2m_rows:
            write_rows_to_csv(L2M_METADATA_CSV, UNIFIED_METADATA_COLUMNS, l2m_rows)
        write_rows_to_csv(UNIFIED_METADATA_CSV, UNIFIED_METADATA_COLUMNS, merged)
        logger.info(
            "Seeded %d on-ball plays (%d Replay CDN + %d L2M) -> %s",
            len(merged),
            len(replay_rows),
            len(l2m_rows),
            UNIFIED_METADATA_CSV,
        )
    return merged


def _try_reuse_local_sibling_video(play_id: str, dest: Path) -> bool:
    """If an identical raw clip is already downloaded in a sibling folder on this machine, link/copy it."""
    if dest.exists() and dest.stat().st_size >= 10_240:
        return True

    repo_root = PROJECT_ROOT.parent
    candidates: List[Path] = []
    if play_id.startswith("rep_"):
        bare = play_id[len("rep_") :]
        rep_raw = repo_root / "NBA-Replay-Foul-Classifier" / "data" / "raw"
        if rep_raw.exists():
            for sub in ("foul", "oob", "goaltending", "flagrant"):
                candidates.append(rep_raw / sub / f"{bare}.mp4")
    elif play_id.startswith("l2m_"):
        bare = play_id[len("l2m_") :]
        l2m_raw = repo_root / "NBA-Foul-Classifier-WIP" / "data" / "raw"
        if l2m_raw.exists():
            for sub in ("foul", "no_foul"):
                candidates.append(l2m_raw / sub / f"{bare}.mp4")

    for src in candidates:
        if src.is_file() and src.stat().st_size >= 10_240:
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dest)
            except OSError:
                shutil.copy2(src, dest)
            return True
    return False


def download_dataset_videos(
    rows: List[Dict[str, Any]],
    max_clips: int = 0,
    workers: int = 6,
    quality: str = "hd",
    base_dir: Path = PROJECT_ROOT,
) -> int:
    """
    Download or locally link MP4 clips referenced in `rows` with balanced round-robin ordering
    across classes (`no_foul`, `defensive_foul`, `offensive_foul`).
    """
    ensure_data_directories()
    session = build_http_session(pool_maxsize=max(8, workers * 2))
    test_stems = _get_test_stems()

    # Prioritize rows that either have a direct CDN `mp4_url` or a local sibling MP4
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
        if url or dest.exists() or _try_reuse_local_sibling_video(pid, dest):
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
        if _try_reuse_local_sibling_video(pid, dest):
            return True
        url = _adapt_replay_url_quality(str(row.get("mp4_url") or ""), quality=quality)
        if not url:
            return False
        return download_video_file(session, url, dest)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_task, r) for r in targets]
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(as_completed(futures), total=len(futures), desc="Preparing MP4 clips", unit="clip")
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
