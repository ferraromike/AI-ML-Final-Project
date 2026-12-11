"""Full-Scale NBA Official Replay Archive Scraper strictly targeting on-ball foul challenges."""

from __future__ import annotations

import csv
import html
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ai_ref.constants import REPLAY_METADATA_CSV, UNIFIED_METADATA_COLUMNS
from ai_ref.scrapers.http_utils import (
    OFFICIAL_NBA_HEADERS,
    build_http_session,
    decode_json_bom_safe,
    normalize_game_id,
    write_rows_to_csv,
)
from ai_ref.scrapers.l2m_scraper import chronological_nba_game_key
from ai_ref.scrapers.onball_filter import classify_replay_onball_play

try:
    from bs4 import BeautifulSoup

    HAS_BS4 = True
except ImportError:
    BeautifulSoup = None  # type: ignore[assignment]
    HAS_BS4 = False

logger = logging.getLogger("ai_ref.scrapers.replay")

REPLAY_ARCHIVE_PORTAL = "https://official.nba.com/replay/archive/"
REPLAY_FEED_ENDPOINT = "https://official.nba.com/wp-json/api/v1/query_replay_feed"
REPLAY_RSS_FEED_URL = "https://official.nba.com/archive/feed/"

DEFAULT_REPLAY_SEASONS: Tuple[str, ...] = (
    "2026-27",
    "2025-26",
    "2024-25",
    "2023-24",
    "2022-23",
    "2021-22",
    "2020-21",
    "2019-20",
)

# Strictly discard non-foul replay triggers BEFORE counting toward `max_inspect`
_NON_ONBALL_FEED_TRIGGERS = re.compile(
    r"last-second-field-goal|two-point-three-point|review-of-called-foul|"
    r"player-altercation|shot-clock|clear-path|goaltending|clock-malfunction|"
    r"free-throw-shooter|off-ball-foul|trigger(?:1|2|3|4|6|7|8|10|11|12|13|14|15|18)_",
    re.I,
)
_CANDIDATE_FOUL_FEED_CUES = re.compile(
    r"coachs-challenge|block-charge|challenge-oob|trigger(?:5|16|17)_|called\s+foul|block|charge",
    re.I,
)


def _derive_replay_mp4_from_thumb(thumb_url: str, quality: str = "hd") -> str:
    """Convert an official replay thumbnail URL directly into its CDN MP4 stream URL."""
    thumb = str(thumb_url or "").strip()
    if "videos.nba.com/nba/official-replay/media/" not in thumb:
        return ""
    res = "1280x720" if quality == "hd" else "320x180"
    candidate = re.sub(r"_(?:1280x720|320x180)\.\d+\.jpg$", f"_{res}.mp4", thumb, flags=re.I)
    return candidate if candidate.lower().endswith(".mp4") else ""


def _harvest_rss_foul_rulings(session: Any, max_pages: int = 90, workers: int = 8) -> Dict[str, str]:
    """
    Bulk-fetch verbatim Replay Center ruling descriptions via WordPress RSS search feeds
    for 'Challenge of Called Foul' across up to `max_pages` (~10x faster than HTML permalinks).
    """
    cache: Dict[str, str] = {}
    if max_pages <= 0:
        return cache

    def _fetch_page(page_num: int) -> List[Tuple[str, str, str]]:
        try:
            resp = session.get(
                REPLAY_RSS_FEED_URL,
                headers=OFFICIAL_NBA_HEADERS,
                params={"s": "Challenge of Called Foul", "paged": page_num},
                timeout=12,
            )
            if resp.status_code >= 400 or "<item>" not in resp.text:
                return []
            items: List[Tuple[str, str, str]] = []
            for m in re.finditer(r"<item>(.*?)</item>", resp.text, flags=re.S | re.I):
                blk = m.group(1)
                link_m = re.search(r"<link>\s*(https?://[^\s<]+)\s*</link>", blk, flags=re.I)
                guid_m = re.search(r"[?&]p=(\d+)", blk, flags=re.I)
                desc_m = re.search(r"<description><!\[CDATA\[(.*?)\]\]></description>", blk, flags=re.S | re.I)
                if desc_m:
                    txt = re.sub(r"<[^>]+>", " ", desc_m.group(1))
                    txt = re.sub(r"\s+", " ", html.unescape(txt)).strip()
                    lnk = link_m.group(1).strip().rstrip("/") if link_m else ""
                    aid = guid_m.group(1).strip() if guid_m else ""
                    if txt and (lnk or aid):
                        items.append((lnk, aid, txt))
            return items
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=min(max(1, workers), 8)) as pool:
        futs = [pool.submit(_fetch_page, p) for p in range(1, max_pages + 1)]
        for fut in as_completed(futs):
            for lnk, aid, txt in fut.result():
                if lnk:
                    cache[lnk] = txt
                if aid:
                    cache[f"id:{aid}"] = txt
    return cache


def _parse_permalink_page(raw_html: str, quality: str = "hd") -> Tuple[str, str]:
    """Extract `(ruling_text, mp4_url)` from a single Replay Archive HTML permalink."""
    ruling_text = ""
    mp4_list: List[str] = []

    if HAS_BS4 and BeautifulSoup is not None:
        soup = BeautifulSoup(raw_html, "html.parser")
        details = soup.find("div", class_=lambda c: c and "trigger-details" in str(c))
        if details is not None:
            parts = []
            for p_tag in details.find_all("p"):
                cls_str = " ".join(p_tag.get("class") or [])
                if "video-date" in cls_str or p_tag.find_parent("h2") is not None:
                    continue
                txt = re.sub(r"\s+", " ", p_tag.get_text(" ", strip=True)).strip()
                if txt and "Game Box Score" not in txt:
                    parts.append(txt)
            ruling_text = " ".join(parts).strip()

        for src in soup.find_all("source"):
            s_url = str(src.get("src") or "").strip()
            if ".mp4" in s_url.lower():
                mp4_list.append(s_url)

    if not ruling_text:
        m = re.search(
            r'<div[^>]*class=["\'][^"\']*trigger-details[^"\']*["\'][^>]*>(.*?)</div>',
            raw_html,
            flags=re.S | re.I,
        )
        if m:
            txt = re.sub(r"<[^>]+>", " ", m.group(1))
            ruling_text = re.sub(r"\s+", " ", html.unescape(txt)).strip()

    if not mp4_list:
        mp4_list = re.findall(r"https?://[^\s'\"<>]+\.mp4(?:\?[^\s'\"<>]*)?", raw_html, flags=re.I)

    chosen_mp4 = ""
    target_token = "320x180" if quality == "sd" else "1280x720"
    for u in mp4_list:
        clean_u = u.replace("\\/", "/").strip()
        if target_token in clean_u:
            chosen_mp4 = clean_u
            break
    if not chosen_mp4 and mp4_list:
        chosen_mp4 = mp4_list[0].replace("\\/", "/").strip()

    return ruling_text, chosen_mp4


def _query_season_foul_challenges(session: Any, season: str, max_items: int = 0) -> List[Dict[str, Any]]:
    """
    Query `/wp-json/api/v1/query_replay_feed` across all paginated offsets in `season`,
    filtering strictly to foul-challenge triggers BEFORE applying `max_items` so non-foul
    field-goal/flagrant/clock reviews never starve candidate foul discovery!
    """
    entries: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    offset = 0

    for _ in range(16):
        try:
            resp = session.get(
                REPLAY_FEED_ENDPOINT,
                headers=OFFICIAL_NBA_HEADERS,
                params={"offset": offset, "season": season, "trigger": "coachs-challenge", "outcome": 0},
                timeout=20,
            )
            if resp.status_code >= 400:
                break
            batch = decode_json_bom_safe(resp.content)
        except Exception as exc:
            logger.debug("Replay feed query failed for season=%s offset=%d: %s", season, offset, exc)
            break

        if not isinstance(batch, list) or not batch:
            break

        new_raw_in_batch = 0
        for item in batch:
            if not isinstance(item, dict):
                continue
            uid = str(item.get("id") or item.get("opsreporting_video_id") or item.get("permalink") or "")
            if not uid or uid in seen:
                continue
            seen.add(uid)
            new_raw_in_batch += 1

            meta_sig = f"{item.get('title', '')} {item.get('trigger', '')} {item.get('thumbnail_url', '')}"
            if _NON_ONBALL_FEED_TRIGGERS.search(meta_sig):
                continue
            if not _CANDIDATE_FOUL_FEED_CUES.search(meta_sig):
                continue

            row = dict(item)
            row["_season"] = season
            entries.append(row)
            if 0 < max_items <= len(entries):
                return entries

        if new_raw_in_batch == 0 or len(batch) < 1000:
            break
        offset += len(batch)
        time.sleep(0.10)

    return entries


def _load_existing_replay_cache(
    csv_path: Optional[Path],
) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, Dict[str, Any]]]:
    by_permalink: Dict[str, Tuple[str, str]] = {}
    by_pid: Dict[str, Dict[str, Any]] = {}
    if csv_path is None or not csv_path.exists():
        return by_permalink, by_pid
    try:
        with open(csv_path, "r", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                pid = str(row.get("play_id") or "").strip()
                if not pid:
                    continue
                row["class_id"] = int(row.get("class_id", 0) or 0)
                by_pid[pid] = row
                src_u = str(row.get("source_url") or "").strip().rstrip("/")
                desc = str(row.get("description") or "").strip()
                mp4 = str(row.get("mp4_url") or "").strip()
                if src_u and desc:
                    by_permalink[src_u] = (desc, mp4)
    except Exception:
        pass
    return by_permalink, by_pid


def scrape_replay_onball_metadata(
    seasons: Sequence[str] = DEFAULT_REPLAY_SEASONS,
    max_inspect: int = 0,
    quality: str = "hd",
    rss_pages: int = 90,
    workers: int = 12,
    output_csv: Optional[Path] = REPLAY_METADATA_CSV,
    reuse_existing_cache: bool = True,
) -> List[Dict[str, Any]]:
    """
    Scrape NBA Official Replay Archive across all seasons (`2019-20`..`2026-27`),
    keep strictly ON-BALL foul challenges, and map them into the 3-class AI Referee schema.
    """
    cached_permalinks, cached_rows = _load_existing_replay_cache(output_csv if reuse_existing_cache else None)
    session = build_http_session(retries=1, backoff_factor=0.3, pool_maxsize=max(16, workers * 2))
    eff_rss_pages = min(rss_pages, max(12, 14 * len(seasons))) if rss_pages > 0 else 0
    rss_cache = _harvest_rss_foul_rulings(session, max_pages=eff_rss_pages, workers=min(12, max(1, workers)))

    candidates: List[Dict[str, Any]] = []
    if max_inspect == 0 and len(seasons) > 1:
        with ThreadPoolExecutor(max_workers=min(len(seasons), max(1, workers))) as spool:
            sfuts = {spool.submit(_query_season_foul_challenges, session, s, 0): idx for idx, s in enumerate(seasons)}
            season_batches: List[Tuple[int, List[Dict[str, Any]]]] = []
            for sf in as_completed(sfuts):
                season_batches.append((sfuts[sf], sf.result()))
            season_batches.sort(key=lambda it: it[0])
            for _, sb in season_batches:
                candidates.extend(sb)
    else:
        for season in seasons:
            rem = (max_inspect - len(candidates)) if max_inspect > 0 else 0
            if max_inspect > 0 and rem <= 0:
                break
            candidates.extend(_query_season_foul_challenges(session, season=season, max_items=rem))

    logger.info("Discovered %d candidate Replay foul challenges across %d seasons.", len(candidates), len(seasons))

    def _resolve_candidate(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        permalink = str(entry.get("permalink") or "").strip()
        if not permalink:
            return None
        norm_link = permalink.rstrip("/")
        aid = str(entry.get("id") or "").strip()
        cached_hit = cached_permalinks.get(norm_link)
        ruling_text = (
            (cached_hit[0] if cached_hit else "")
            or rss_cache.get(norm_link)
            or (rss_cache.get(f"id:{aid}") if aid else "")
            or ""
        )
        mp4_url = _derive_replay_mp4_from_thumb(str(entry.get("thumbnail_url") or ""), quality=quality)
        if not mp4_url and cached_hit and cached_hit[1]:
            res_tok = "1280x720" if quality == "hd" else "320x180"
            mp4_url = re.sub(r"_(?:1280x720|320x180)\.mp4$", f"_{res_tok}.mp4", cached_hit[1], flags=re.I)

        if not ruling_text or not mp4_url:
            try:
                resp = session.get(permalink, headers=OFFICIAL_NBA_HEADERS, timeout=8)
                if resp.status_code < 400:
                    p_ruling, p_mp4 = _parse_permalink_page(resp.text, quality=quality)
                    ruling_text = ruling_text or p_ruling
                    mp4_url = mp4_url or p_mp4
            except Exception:
                return None

        if not ruling_text or not mp4_url:
            return None

        title = html.unescape(str(entry.get("title") or "").strip())
        trigger = str(entry.get("trigger") or "").strip("[] ")
        verdict = classify_replay_onball_play(title, trigger, ruling_text, mp4_url=mp4_url)
        if not verdict.is_onball or verdict.class_id is None or verdict.class_name is None:
            return None

        gid = normalize_game_id(entry.get("game_id"))
        ops_id = re.sub(r"\D", "", str(entry.get("opsreporting_video_id") or entry.get("id") or "0"))
        play_id = f"rep_{gid}_{ops_id}"
        rel_video = f"data/raw/{verdict.class_name}/{play_id}.mp4"

        clock_m = re.match(r"^([\d:.]+)\s+(\d+(?:st|nd|rd|th)\s+Quarter|OT\d*)", ruling_text, flags=re.I)
        clock_str = clock_m.group(1) if clock_m else ""
        period_str = clock_m.group(2) if clock_m else ""
        resolution = "OVERTURNED" if "overturned" in verdict.reason else "STANDS"

        return {
            "play_id": play_id,
            "source": "replay_archive",
            "game_id": gid,
            "season": str(entry.get("_season") or entry.get("season") or ""),
            "game_date": str(entry.get("game_date") or entry.get("date") or ""),
            "period": period_str,
            "clock": clock_str,
            "player_committing": "",
            "player_disadvantaged": "",
            "raw_call_type": title,
            "review_decision": resolution,
            "onball_reason": verdict.reason,
            "class_id": verdict.class_id,
            "class_name": verdict.class_name,
            "mp4_url": mp4_url,
            "video_path": rel_video,
            "source_url": permalink,
            "description": ruling_text,
        }

    collected: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 16))) as pool:
        futures = [pool.submit(_resolve_candidate, item) for item in candidates]
        try:
            import sys
            from tqdm.std import tqdm

            iterator = tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Inspecting Replay Archive",
                unit="play",
                file=sys.stdout,
                mininterval=1.0,
                dynamic_ncols=True,
            )
        except ImportError:
            iterator = as_completed(futures)

        for fut in iterator:
            row = fut.result()
            if row and row["play_id"] not in seen_ids:
                seen_ids.add(row["play_id"])
                collected.append(row)

    # Preserve verified historical rows when running a single-season delta scrape (e.g. seasons=('2026-27',))
    if cached_rows:
        res_tok = "1280x720" if quality == "hd" else "320x180"
        for pid_old, row_old in cached_rows.items():
            if pid_old not in seen_ids:
                rc = dict(row_old)
                if rc.get("mp4_url"):
                    rc["mp4_url"] = re.sub(r"_(?:1280x720|320x180)\.mp4$", f"_{res_tok}.mp4", str(rc["mp4_url"]), flags=re.I)
                collected.append(rc)
                seen_ids.add(pid_old)

    collected.sort(
        key=lambda r: chronological_nba_game_key(
            str(r.get("game_id") or ""),
            str(r.get("season") or ""),
            str(r.get("play_id") or ""),
        ),
        reverse=True,
    )

    if output_csv is not None:
        write_rows_to_csv(output_csv, UNIFIED_METADATA_COLUMNS, collected)
        logger.info("Saved %d on-ball Replay Archive plays -> %s", len(collected), output_csv)

    return collected
