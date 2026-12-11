"""Full-Scale Multi-Season NBA Last Two Minute (L2M) Scraper strictly targeting on-ball foul plays."""

from __future__ import annotations

import csv
import html
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import parse_qs, urlparse

from ai_ref.constants import L2M_METADATA_CSV, UNIFIED_METADATA_COLUMNS
from ai_ref.scrapers.http_utils import (
    OFFICIAL_NBA_HEADERS,
    build_http_session,
    decode_json_bom_safe,
    normalize_game_id,
    write_rows_to_csv,
)
from ai_ref.scrapers.onball_filter import classify_l2m_onball_play

try:
    from bs4 import BeautifulSoup

    HAS_BS4 = True
except ImportError:
    BeautifulSoup = None  # type: ignore[assignment]
    HAS_BS4 = False

logger = logging.getLogger("ai_ref.scrapers.l2m")

DEFAULT_L2M_INDEX_URLS: Tuple[str, ...] = (
    "https://official.nba.com/2026-27-nba-officiating-last-two-minute-reports/",
    "https://official.nba.com/2025-26-nba-officiating-last-two-minute-reports/",
    "https://official.nba.com/2024-25-nba-officiating-last-two-minute-reports/",
    "https://official.nba.com/2023-24-nba-officiating-last-two-minute-reports/",
    "https://official.nba.com/2022-23-nba-officiating-last-two-minute-reports/",
    "https://official.nba.com/2021-22-nba-officiating-last-two-minute-reports/",
    "https://official.nba.com/nba-officiating-last-two-minute-reports-archive/",
)
L2M_JSON_URL_TEMPLATE = "https://official.nba.com/l2m/json/{game_id}.json"
L2M_HTML_URL_TEMPLATE = "https://official.nba.com/l2m/L2MReport.html?gameId={game_id}"
L2M_VIDEO_PAGE_TEMPLATE = "https://official.nba.com/last-two-minute-report/?gameNo={game_id}&eventNum={event_id}"


_L2M_HREF_RE = re.compile(r"""href\s*=\s*['"]([^'"]*(?:L2MReport\.html|gameId=)[^'"]*)['"]""", re.I)


def discover_l2m_game_ids(
    session: Any,
    index_urls: Sequence[str] = DEFAULT_L2M_INDEX_URLS,
    max_games: int = 300,
) -> List[str]:
    """Discover unique 10-digit NBA game IDs concurrently across multi-season L2M index pages."""
    discovered: List[str] = []
    seen: Set[str] = set()

    def _fetch_idx(idx_pos: int, url: str) -> Tuple[int, List[str]]:
        try:
            resp = session.get(url, headers=OFFICIAL_NBA_HEADERS, timeout=15)
            if resp.status_code >= 400:
                return idx_pos, []
            return idx_pos, _L2M_HREF_RE.findall(resp.text)
        except Exception as exc:
            logger.warning("Could not fetch L2M index %s: %s", url, exc)
            return idx_pos, []

    pages: List[Tuple[int, List[str]]] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(index_urls)))) as pool:
        futs = [pool.submit(_fetch_idx, i, u) for i, u in enumerate(index_urls)]
        for fut in as_completed(futs):
            pages.append(fut.result())
    pages.sort(key=lambda it: it[0])

    for _, hrefs in pages:
        for href in hrefs:
            qs = parse_qs(urlparse(href).query)
            cands = qs.get("gameId") or qs.get("gameid") or []
            if not cands:
                m = re.search(r"gameId=(\d+)", href, flags=re.I)
                if m:
                    cands = [m.group(1)]
            for raw_gid in cands:
                gid = normalize_game_id(raw_gid)
                if len(gid) == 10 and gid not in seen:
                    seen.add(gid)
                    discovered.append(gid)
                    if 0 < max_games <= len(discovered):
                        logger.info("Discovered %d L2M game IDs.", len(discovered))
                        return discovered

    logger.info("Discovered %d L2M game IDs.", len(discovered))
    return discovered


def _fetch_game_l2m_entries(session: Any, game_id: str) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    """Load play entries for a single game via L2M JSON API (with HTML report fallback)."""
    gid = normalize_game_id(game_id)
    json_url = L2M_JSON_URL_TEMPLATE.format(game_id=gid)
    try:
        resp = session.get(json_url, headers=OFFICIAL_NBA_HEADERS, timeout=12)
        if resp.status_code == 200:
            payload = decode_json_bom_safe(resp.content)
            if isinstance(payload, dict):
                rows = payload.get("l2m") or payload.get("L2M") or []
                meta_raw = payload.get("game") or payload.get("Game") or [{}]
                meta = (
                    meta_raw[0]
                    if isinstance(meta_raw, list) and meta_raw
                    else (meta_raw if isinstance(meta_raw, dict) else {})
                )
                if isinstance(rows, list) and rows:
                    return gid, meta, rows
    except Exception as exc:
        logger.debug("L2M JSON fallback for game %s: %s", gid, exc)

    html_url = L2M_HTML_URL_TEMPLATE.format(game_id=gid)
    try:
        resp = session.get(html_url, headers=OFFICIAL_NBA_HEADERS, timeout=12)
        resp.raise_for_status()
        if HAS_BS4 and BeautifulSoup is not None:
            soup = BeautifulSoup(resp.text, "html.parser")
            parsed_rows: List[Dict[str, Any]] = []
            for tr in soup.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all("td")]
                if len(cells) >= 6:
                    ev_id = ""
                    a_tag = tr.find("a", href=True)
                    if a_tag:
                        qs = parse_qs(urlparse(a_tag["href"]).query)
                        ev_id = (qs.get("eventId") or qs.get("eventNum") or [""])[0]
                    parsed_rows.append(
                        {
                            "PeriodName": cells[0].replace("Period:", "").strip(),
                            "PCTime": cells[1].replace("Time:", "").strip(),
                            "CallType": cells[2].replace("Call Type:", "").strip(),
                            "CP": cells[3].replace("Committing Player:", "").strip(),
                            "DP": cells[4].replace("Disadvantaged Player:", "").strip(),
                            "Decision": cells[5].replace("Review Decision:", "").strip(),
                            "Comment": cells[6] if len(cells) > 6 else "",
                            "VideolLink": ev_id,
                        }
                    )
            return gid, {"GameId": gid}, parsed_rows
    except Exception as exc:
        logger.debug("L2M HTML fallback failed for game %s: %s", gid, exc)

    return gid, {"GameId": gid}, []


def _normalize_mp4_url(raw_url: str) -> str:
    cleaned = raw_url.strip().replace("\\/", "/")
    if cleaned.startswith("//"):
        return f"https:{cleaned}"
    return cleaned


def _resolve_l2m_mp4_url(session: Any, game_id: str, raw_video_ref: str) -> str:
    """
    Resolve an L2M `VideolLink` / `eventNum` into a direct `.mp4` stream from
    `official.nba.com/last-two-minute-report/` (avoiding `stats.nba.com` cloud-IP blocks).
    """
    val = str(raw_video_ref or "").strip()
    if not val:
        return ""
    if ".mp4" in val.lower():
        return _normalize_mp4_url(val)

    event_id = re.sub(r"\D", "", val)
    if not event_id:
        return ""

    gid = normalize_game_id(game_id)
    page_url = L2M_VIDEO_PAGE_TEMPLATE.format(game_id=gid, event_id=event_id)
    try:
        resp = session.get(page_url, headers=OFFICIAL_NBA_HEADERS, timeout=8)
        if resp.status_code == 200:
            html_text = resp.text
            candidates = re.findall(
                r"""(?:src|href|source)\s*[:=]\s*['"]([^'"]+?\.mp4[^'"]*)['"]""",
                html_text,
                flags=re.I,
            )
            if not candidates and HAS_BS4 and BeautifulSoup is not None:
                soup = BeautifulSoup(html_text, "html.parser")
                for tag in soup.find_all(["video", "source", "a"]):
                    src = str(tag.get("src") or tag.get("href") or "").strip()
                    if ".mp4" in src.lower():
                        candidates.append(src)
            if not candidates:
                candidates = re.findall(
                    r"(?:https?:)?//[^\s'\"<>]+?\.mp4(?:\?[^\s'\"<>]*)?",
                    html_text,
                    flags=re.I,
                )

            if candidates:
                for cand in candidates:
                    if any(hq in cand.lower() for hq in ("1509", "1500", "1280", "high")):
                        return _normalize_mp4_url(cand)
                return _normalize_mp4_url(candidates[0])
    except Exception:
        pass

    return ""


def _infer_season_from_game_id(game_id: str) -> str:
    gid = normalize_game_id(game_id)
    if len(gid) == 10 and gid[3:5].isdigit():
        yr = int(gid[3:5])
        return f"20{yr:02d}-{(yr + 1) % 100:02d}"
    return ""


def chronological_nba_game_key(game_id: str, season: str = "", tie_id: str = "") -> Tuple[str, str, int, str, str]:
    """
    Sort key ordering NBA games strictly newest-season & most-recent-game first:
      - `0022601215` (2026-27 Reg/Cup) sorts ABOVE `0042500407` (2025-26 Playoffs), avoiding raw
        game-type prefix (`004`/`005` > `002`) inversion across seasons.
    """
    gid = normalize_game_id(game_id)
    yr_str = gid[3:5] if (len(gid) == 10 and gid[3:5].isdigit()) else "00"
    eff_season = season or _infer_season_from_game_id(gid)
    gtype = int(gid[2]) if (len(gid) == 10 and gid[2].isdigit()) else 0
    stage_rank = {4: 3, 5: 2, 2: 1, 3: 1, 1: 0}.get(gtype, 0)
    gnum = gid[5:] if len(gid) == 10 else gid
    return (eff_season, yr_str, stage_rank, gnum, str(tie_id))


def _load_existing_l2m_cache(csv_path: Optional[Path]) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    url_by_pid: Dict[str, str] = {}
    rows_by_pid: Dict[str, Dict[str, Any]] = {}
    if csv_path is None or not csv_path.exists():
        return url_by_pid, rows_by_pid
    try:
        with open(csv_path, "r", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                pid = str(row.get("play_id") or "").strip()
                if not pid:
                    continue
                row["class_id"] = int(row.get("class_id", 0) or 0)
                rows_by_pid[pid] = row
                mp4 = str(row.get("mp4_url") or "").strip()
                if mp4:
                    url_by_pid[pid] = mp4
    except Exception:
        pass
    return url_by_pid, rows_by_pid


def scrape_l2m_onball_metadata(
    max_games: int = 350,
    include_archive: bool = True,
    resolve_videos: bool = True,
    max_resolved_clips: int = 2400,
    workers: int = 12,
    output_csv: Optional[Path] = L2M_METADATA_CSV,
    reuse_existing_cache: bool = True,
) -> List[Dict[str, Any]]:
    """
    Scrape multi-season NBA L2M reports concurrently, keep strictly ON-BALL foul plays,
    prioritize the newest season/games & scarce Offensive Fouls, and resolve direct CDN `.mp4` streams.
    """
    cached_urls, cached_rows = _load_existing_l2m_cache(output_csv if reuse_existing_cache else None)
    session = build_http_session(retries=1, backoff_factor=0.3, pool_maxsize=max(16, workers * 2))
    urls = list(DEFAULT_L2M_INDEX_URLS if include_archive else DEFAULT_L2M_INDEX_URLS[:4])
    game_ids = discover_l2m_game_ids(session, index_urls=urls, max_games=max_games)

    # Fetch game L2M JSON reports in parallel across `workers` threads (~15x faster than sequential!)
    fetched_games: List[Tuple[str, Dict[str, Any], List[Dict[str, Any]]]] = []
    if game_ids:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as gpool:
            gfuts = [gpool.submit(_fetch_game_l2m_entries, session, g) for g in game_ids]
            for fut in as_completed(gfuts):
                fetched_games.append(fut.result())
        fetched_games.sort(key=lambda item: chronological_nba_game_key(item[0]), reverse=True)

    pending: List[Dict[str, Any]] = []
    seen_play_ids: Set[str] = set()

    for gid, game_meta, entries in fetched_games:
        game_date = str(
            game_meta.get("GameDateOut")
            or game_meta.get("GameDate")
            or game_meta.get("gameDate")
            or ""
        ).strip()
        season = _infer_season_from_game_id(gid)

        for idx, entry in enumerate(entries):
            raw_call = html.unescape(
                str(
                    entry.get("CallType")
                    or entry.get("call_type")
                    or entry.get("callType")
                    or entry.get("Type")
                    or ""
                )
            ).strip()
            decision_raw = html.unescape(
                str(
                    entry.get("CallRatingName")
                    or entry.get("callRatingName")
                    or entry.get("CallRating")
                    or entry.get("Decision")
                    or entry.get("decision")
                    or ""
                )
            ).strip().upper().rstrip("*")
            if decision_raw == "NCC":
                decision_raw = "CNC"
            elif decision_raw == "NCI":
                decision_raw = "INC"

            comment = html.unescape(
                str(
                    entry.get("Comment")
                    or entry.get("L2M_Comments")
                    or entry.get("comment")
                    or entry.get("Comments")
                    or entry.get("comments")
                    or ""
                )
            ).strip()

            verdict = classify_l2m_onball_play(raw_call, decision_raw, comment)
            if not verdict.is_onball or verdict.class_id is None or verdict.class_name is None:
                continue

            video_ref = str(
                entry.get("VideolLink")
                or entry.get("VideoLink")
                or entry.get("video_event_id")
                or entry.get("posId")
                or entry.get("posID")
                or entry.get("EventNum")
                or ""
            ).strip()
            ev_digits = re.sub(r"\D", "", video_ref) or f"{idx:03d}"
            play_id = f"l2m_{gid}_{ev_digits}_{idx:02d}"
            if play_id in seen_play_ids:
                continue
            seen_play_ids.add(play_id)

            period = str(entry.get("PeriodName") or entry.get("period_name") or entry.get("Period") or "Q4").strip()
            clock = str(entry.get("PCTime") or entry.get("pc_time") or entry.get("Time") or "").strip()
            committing = html.unescape(
                str(entry.get("CP") or entry.get("committing") or entry.get("CommittingPlayer") or "")
            ).strip()
            disadvantaged = html.unescape(
                str(entry.get("DP") or entry.get("disadvantaged") or entry.get("DisadvantagedPlayer") or "")
            ).strip()
            rel_video = f"data/raw/{verdict.class_name}/{play_id}.mp4"

            pending.append(
                {
                    "_video_ref": video_ref,
                    "play_id": play_id,
                    "source": "l2m",
                    "game_id": gid,
                    "season": season,
                    "game_date": game_date,
                    "period": period,
                    "clock": clock,
                    "player_committing": committing,
                    "player_disadvantaged": disadvantaged,
                    "raw_call_type": raw_call,
                    "review_decision": decision_raw,
                    "onball_reason": verdict.reason,
                    "class_id": verdict.class_id,
                    "class_name": verdict.class_name,
                    "mp4_url": "",
                    "video_path": rel_video,
                    "source_url": L2M_HTML_URL_TEMPLATE.format(game_id=gid),
                    "description": comment,
                }
            )

    # Prioritize scarce Offensive Fouls (class 2) + balanced Defensive/No-Foul interleaving!
    by_cls: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    for r in pending:
        by_cls.setdefault(int(r["class_id"]), []).append(r)

    ordered_pending: List[Dict[str, Any]] = []
    # Put all discovered Offensive Fouls first so none are ever dropped by URL-resolution caps
    ordered_pending.extend(by_cls.get(2, []))
    max_01 = max(len(by_cls.get(0, [])), len(by_cls.get(1, [])))
    for i in range(max_01):
        for cid in (1, 0):
            b = by_cls.get(cid, [])
            if i < len(b):
                ordered_pending.append(b[i])

    if max_resolved_clips > 0 and resolve_videos:
        ordered_pending = ordered_pending[: int(max_resolved_clips * 1.4)]

    collected: List[Dict[str, Any]] = []
    if resolve_videos and ordered_pending:
        def _resolve_row(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            pid_k = str(item["play_id"])
            mp4 = cached_urls.get(pid_k) or _resolve_l2m_mp4_url(session, str(item["game_id"]), str(item["_video_ref"]))
            if not mp4:
                return None
            out = dict(item)
            out.pop("_video_ref", None)
            out["mp4_url"] = mp4
            return out

        with ThreadPoolExecutor(max_workers=max(1, min(workers, 16))) as pool:
            futs = [pool.submit(_resolve_row, r) for r in ordered_pending]
            try:
                import sys
                from tqdm.std import tqdm

                iterator = tqdm(
                    as_completed(futs),
                    total=len(futs),
                    desc="Resolving L2M video URLs",
                    unit="play",
                    file=sys.stdout,
                    mininterval=1.0,
                    dynamic_ncols=True,
                )
            except ImportError:
                iterator = as_completed(futs)

            for fut in iterator:
                res_row = fut.result()
                if res_row is not None:
                    collected.append(res_row)
        if max_resolved_clips > 0:
            collected = collected[:max_resolved_clips]
    else:
        for item in ordered_pending:
            out = dict(item)
            out.pop("_video_ref", None)
            if out["play_id"] in cached_urls and not out.get("mp4_url"):
                out["mp4_url"] = cached_urls[str(out["play_id"])]
            collected.append(out)

    # Preserve previously verified L2M plays from disk so partial/delta scrapes only grow the manifest
    if cached_rows:
        seen_out = {str(r["play_id"]) for r in collected}
        for pid_old, row_old in cached_rows.items():
            if pid_old not in seen_out and (not resolve_videos or row_old.get("mp4_url")):
                collected.append(dict(row_old))
                seen_out.add(pid_old)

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
        logger.info("Saved %d on-ball L2M plays -> %s", len(collected), output_csv)

    return collected
