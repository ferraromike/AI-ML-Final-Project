"""AI Referee Studio Web App: Broadcast VAR Play Review, Instant Calibration & Live Model Fine-Tuner."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import csv
import hashlib
import json
import logging
import re
import socket
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import torch

from ai_ref.constants import (
    ANNOTATED_DIR,
    CLASS_HEX_COLORS,
    CLASS_NAMES,
    DEFAULT_WHISTLE_SENSITIVITY,
    MAX_WHISTLE_SENSITIVITY,
    MIN_WHISTLE_SENSITIVITY,
    PROJECT_ROOT,
    RAW_DIR,
    TEST_DIR,
    TEST_METADATA_CSV,
    TUBES_DIR,
    UNIFIED_METADATA_CSV,
    WEIGHTS_DIR,
    ensure_data_directories,
    list_available_checkpoints,
)
from ai_ref.data.preprocess import (
    add_labeled_clip_for_tuning,
    generate_synthetic_demo_tubes,
    get_tubes_dataset_stats,
    prepare_base_tuning_dataset,
)
from ai_ref.inference.referee import AIRefereeEngine, select_default_checkpoint
from ai_ref.profiles import configure_runtime_environment, get_hardware_profile, is_running_in_colab
from ai_ref.scrapers.unified_builder import ensure_demo_test_clip
from ai_ref.training.trainer import train_ai_referee

logger = logging.getLogger("ai_ref.ui")

_ENGINE_CACHE: Dict[str, AIRefereeEngine] = {}
_ENGINE_LOCK = threading.Lock()

_UPLOAD_DIR = Path(tempfile.gettempdir()) / "ai_ref_studio_uploads"
_UPLOAD_CACHE: OrderedDict[str, Tuple[Path, str]] = OrderedDict()
_UPLOAD_LOCK = threading.Lock()

_CKPT_META_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
_CSV_PLAY_META_CACHE: Dict[Tuple[str, int, int], Tuple[List[Dict[str, str]], Dict[str, Dict[str, str]]]] = {}
_CSV_CACHE_LOCK = threading.Lock()
_VIDEO_RES_CACHE: Dict[Tuple[str, int, int], Tuple[int, int]] = {}
_VIDEO_RES_LOCK = threading.Lock()

_TEAM_SHORT_NAMES: Dict[str, str] = {
    "Trail Blazers": "Blazers",
    "Timberwolves": "Wolves",
    "76ers": "Sixers",
    "Mavericks": "Mavs",
    "Cavaliers": "Cavs",
}
_CLASS_ID_TO_TAG: Dict[int, str] = {0: "No Foul", 1: "Def Foul", 2: "Off Foul"}
_FRIENDLY_DEMO_TITLES: Dict[str, Tuple[str, Optional[int], str]] = {
    "celticsfoul": ("Celtics Rim Contest", None, "Demo"),
    "off_foul_cavsheat": ("Cavs @ Heat Charge", 2, "Demo"),
}

_EVAL_PROGRESS_LOCK = threading.Lock()
_EVAL_PROGRESS: OrderedDict[str, Dict[str, Any]] = OrderedDict()

_TUNE_LOCK = threading.Lock()
_TUNE_STATE: Dict[str, Any] = {
    "running": False,
    "message": "Idle — ready to fine-tune.",
    "current_epoch": 0,
    "total_epochs": 0,
    "history": [],
    "last_result": None,
    "saved_name": None,
    "error": None,
    "elapsed_sec": 0.0,
}

_BASE_DATA_LOCK = threading.Lock()
_BASE_DATA_STATE: Dict[str, Any] = {
    "running": False,
    "progress": 0.0,
    "message": "Ready to expand real NBA base dataset.",
    "error": None,
    "last_result": None,
}

_BG_SERVER_LOCK = threading.Lock()
_BG_SERVER_INFO: Optional[Dict[str, Any]] = None


def _get_or_store_uploaded_clip(filename: str, body: bytes) -> Tuple[str, Path, str]:
    """Persist up to 8 recent uploaded clips by content hash so re-renders & tuning need zero re-uploads."""
    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    clean_label = Path(filename or "clip.mp4").name
    suffix = Path(clean_label).suffix.lower() or ".mp4"
    if suffix not in (".mp4", ".mov", ".webm", ".avi", ".mkv"):
        suffix = ".mp4"
    digest = hashlib.blake2b(body, digest_size=12).hexdigest()
    with _UPLOAD_LOCK:
        cached_item = _UPLOAD_CACHE.get(digest)
        if cached_item is not None and cached_item[0].exists() and cached_item[0].stat().st_size == len(body):
            _UPLOAD_CACHE.move_to_end(digest)
            return digest, cached_item[0], clean_label
        dest = _UPLOAD_DIR / f"clip_{digest}{suffix}"
        dest.write_bytes(body)
        _UPLOAD_CACHE[digest] = (dest, clean_label)
        while len(_UPLOAD_CACHE) > 8:
            _, (old_p, _) = _UPLOAD_CACHE.popitem(last=False)
            old_p.unlink(missing_ok=True)
        return digest, dest, clean_label


def _resolve_cached_upload(clip_id: str) -> Optional[Tuple[Path, str]]:
    cid = (clip_id or "").strip()
    if not cid:
        return None
    with _UPLOAD_LOCK:
        item = _UPLOAD_CACHE.get(cid)
        if item is not None and item[0].exists():
            _UPLOAD_CACHE.move_to_end(cid)
            return item
    for cand in _UPLOAD_DIR.glob(f"clip_{cid}.*"):
        if cand.is_file():
            return cand, cand.name
    return None


def _load_cached_csv_metadata(csv_path: Path) -> Tuple[List[Dict[str, str]], Dict[str, Dict[str, str]]]:
    """Load and index play metadata CSV by `play_id` and video basename, cached by `(path, size, mtime_ns)`."""
    if not csv_path.is_file():
        return [], {}
    try:
        st = csv_path.stat()
    except OSError:
        return [], {}
    cache_key = (str(csv_path), int(st.st_size), int(st.st_mtime_ns))
    with _CSV_CACHE_LOCK:
        cached = _CSV_PLAY_META_CACHE.get(cache_key)
        if cached is not None:
            return cached

    rows: List[Dict[str, str]] = []
    lookup: Dict[str, Dict[str, str]] = {}
    try:
        with open(csv_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
                pid = (row.get("play_id") or "").strip()
                if pid:
                    lookup[pid] = row
                vp = (row.get("video_path") or "").strip()
                if vp:
                    v_stem = Path(vp).stem
                    if v_stem:
                        lookup.setdefault(v_stem, row)
                mp4_u = (row.get("mp4_url") or "").strip()
                if mp4_u:
                    u_stem = Path(mp4_u.split("?")[0]).stem
                    if u_stem:
                        lookup.setdefault(u_stem, row)
    except Exception:
        return [], {}

    with _CSV_CACHE_LOCK:
        if len(_CSV_PLAY_META_CACHE) > 8:
            _CSV_PLAY_META_CACHE.clear()
        _CSV_PLAY_META_CACHE[cache_key] = (rows, lookup)
    return rows, lookup


def _short_player_surname(full_name: str) -> str:
    s = (full_name or "").strip()
    if not s:
        return ""
    if "Gilgeous-Alexander" in s:
        return "SGA"
    if "Karl-Anthony Towns" in s:
        return "Towns"
    parts = [p for p in s.split() if p.rstrip(".") not in ("Jr", "Sr", "II", "III", "IV")]
    return parts[-1] if parts else s


def _build_clean_clip_title(
    stem: str,
    meta: Optional[Dict[str, str]],
    used_titles: set[str],
) -> Tuple[str, Optional[int], str, str]:
    """Return `(title, class_id, class_tag, source_tag)` with concise human-readable play title (<=28 chars)."""
    if stem in _FRIENDLY_DEMO_TITLES and not meta:
        base_t, c_id, s_tag = _FRIENDLY_DEMO_TITLES[stem]
        c_tag = _CLASS_ID_TO_TAG.get(c_id, "Demo") if c_id is not None else "Demo"
        used_titles.add(base_t)
        return base_t, c_id, c_tag, s_tag

    cls_id: Optional[int] = None
    src_tag = "Demo"
    base = ""

    if meta:
        raw_cid = (meta.get("class_id") or "").strip()
        if raw_cid in ("0", "1", "2"):
            cls_id = int(raw_cid)
        else:
            cname = (meta.get("class_name") or "").strip()
            if cname in CLASS_NAMES:
                cls_id = CLASS_NAMES.index(cname)

        raw_src = (meta.get("source") or "").strip().lower()
        if "replay" in raw_src:
            src_tag = "Replay"
        elif "l2m" in raw_src:
            src_tag = "L2M"

        p1 = _short_player_surname(meta.get("player_committing", ""))
        p2 = _short_player_surname(meta.get("player_disadvantaged", ""))
        call = (meta.get("raw_call_type") or "").strip()
        desc = (meta.get("description") or "").strip().lower()
        period = (meta.get("period") or "").strip()
        q_short = f"Q{period[0]}" if (period and period[0].isdigit()) else (period if period.startswith("Q") else "")

        if "Challenge" in call and ":" in call:
            matchup = call.split(":", 1)[1].strip()
            for k, v in _TEAM_SHORT_NAMES.items():
                matchup = matchup.replace(k, v)
            base = f"{matchup} ({q_short})" if (q_short and len(matchup) <= 21) else matchup
        elif p1 and p2:
            if cls_id == 2:
                cand = f"{p1} vs {p2} Charge"
                base = cand if len(cand) <= 27 else f"{p1} vs {p2}"
            else:
                if "block" in desc:
                    act = "Block"
                elif "deflect" in desc or "steal" in desc:
                    act = "Strip"
                elif "shot" in desc or "Shooting" in call:
                    act = "Contest" if cls_id == 0 else "Shot"
                else:
                    act = "Drive"
                cand = f"{p2} vs {p1} {act}"
                base = cand if len(cand) <= 27 else f"{p2} vs {p1}"
        elif p2 or p1:
            who = p2 or p1
            base = f"{who} Challenge ({q_short})" if ("Challenge" in call and q_short) else f"{who} Drive"

    if not base:
        cleaned = re.sub(r"^(rep|l2m|trigger\d+)_", "", stem)
        cleaned = re.sub(r"_approved_\d+x\d+$", "", cleaned)
        cleaned = re.sub(r"\b\d{4,}\b", "", cleaned).replace("_", " ").strip()
        base = cleaned.title() if cleaned else "NBA Play Clip"

    base = re.sub(r"\s+", " ", base).strip()
    if len(base) > 28:
        base = base[:27].rstrip() + "…"

    title = base
    if title in used_titles:
        clk = ((meta or {}).get("clock") or "").split(".")[0].lstrip("0")
        if clk.startswith(":"):
            clk = "0" + clk
        cand2 = f"{base[:20].rstrip()} ({clk})" if clk else f"{base[:23].rstrip()} #2"
        if len(cand2) > 28:
            cand2 = cand2[:28]
        idx_dup = 2
        while cand2 in used_titles:
            idx_dup += 1
            cand2 = f"{base[:23].rstrip()} #{idx_dup}"
        title = cand2
    used_titles.add(title)

    cls_tag = _CLASS_ID_TO_TAG.get(cls_id, "Demo") if cls_id is not None else "Demo"
    return title, cls_id, cls_tag, src_tag


def _get_cached_video_resolution(path: Path) -> Tuple[int, int]:
    """Return `(width, height)` in pixels for `path`, cached by `(resolved_path, size, mtime_ns)`."""
    try:
        st = path.stat()
    except OSError:
        return 0, 0
    cache_key = (str(path), int(st.st_size), int(st.st_mtime_ns))
    with _VIDEO_RES_LOCK:
        cached = _VIDEO_RES_CACHE.get(cache_key)
        if cached is not None:
            return cached

    w, h = 0, 0
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.isOpened():
            w = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)))
            h = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)))
    except Exception:
        w, h = 0, 0
    finally:
        cap.release()

    with _VIDEO_RES_LOCK:
        if len(_VIDEO_RES_CACHE) > 1024:
            _VIDEO_RES_CACHE.clear()
        _VIDEO_RES_CACHE[cache_key] = (w, h)
    return w, h


def _discover_sample_clips(
    target_total: int = 36,
    min_width: int = 960,
    min_height: int = 540,
) -> Dict[str, Dict[str, Any]]:
    """
    Discover up to `36` balanced held-out recommended HD basketball test clips (`>= 960x540`) with human titles:
      1) Playable HD clips in `data/test/` (plus optional featured root demo),
      2) Additional local held-out HD test clips from `data/metadata/test_onball.csv`
         balanced across `No Foul`, `Def Foul`, and `Off Foul` (never pulling training tubes!).
    Falls back to unrestricted resolution only when zero `>= 960x540` clips exist on disk (e.g. synthetic tests).
    """
    test_rows, test_lookup = _load_cached_csv_metadata(TEST_METADATA_CSV)
    _, unified_lookup = _load_cached_csv_metadata(UNIFIED_METADATA_CSV)

    def _scan_samples(req_w: int, req_h: int) -> OrderedDict[str, Dict[str, Any]]:
        samples: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        seen_paths: set[Path] = set()
        seen_play_ids: set[str] = set()
        used_titles: set[str] = set()
        class_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0}

        def _probe_ok(cand: Path) -> Optional[Tuple[Path, int, int, int]]:
            try:
                if not cand.is_file():
                    return None
                st = cand.stat()
                if st.st_size < 10_240:
                    return None
                resolved = cand.resolve()
            except OSError:
                return None
            w, h = _get_cached_video_resolution(resolved)
            if req_w > 0 and req_h > 0 and (w < req_w or h < req_h):
                return None
            return resolved, int(st.st_size), w, h

        def _register(
            path: Path,
            explicit_meta: Optional[Dict[str, str]] = None,
            fallback_cat: str = "Held-Out Test",
        ) -> bool:
            probed = _probe_ok(path)
            if probed is None:
                return False
            resolved, size_bytes, w, h = probed
            if resolved in seen_paths:
                return False

            stem = path.stem
            meta = explicit_meta or test_lookup.get(stem) or unified_lookup.get(stem)
            pid = ((meta or {}).get("play_id") or stem).strip()
            if pid in seen_play_ids:
                return False

            seen_paths.add(resolved)
            seen_play_ids.add(pid)

            title, cls_id, cls_tag, src_tag = _build_clean_clip_title(stem, meta, used_titles)
            if cls_id in class_counts:
                class_counts[cls_id] += 1

            key = hashlib.blake2b(str(resolved).encode("utf-8"), digest_size=8).hexdigest()
            cat = CLASS_NAMES[cls_id] if (cls_id is not None and 0 <= cls_id < len(CLASS_NAMES)) else fallback_cat
            samples[key] = {
                "key": key,
                "filename": path.name,
                "title": title,
                "label": title,
                "category": cat,
                "class_id": cls_id,
                "class_tag": cls_tag,
                "source_tag": src_tag,
                "resolution": f"{w}x{h}" if (w > 0 and h > 0) else "unknown",
                "width": w,
                "height": h,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "path": resolved,
                "url": f"/samples/{key}",
            }
            return True

        root_demo = PROJECT_ROOT / "off_foul_cavsheat.mp4"
        if root_demo.exists():
            _register(root_demo, fallback_cat="Featured")

        if TEST_DIR.exists():
            for ext in ("*.mp4", "*.mov", "*.webm"):
                for f in sorted(TEST_DIR.glob(ext)):
                    _register(f, fallback_cat="Held-Out Test")

        # Fill up to `target_total` (36) strictly from held-out `test_onball.csv`, balanced across 3 classes & sources
        if len(samples) < target_total and test_rows:
            buckets: Dict[int, List[Tuple[Path, Dict[str, str]]]] = {0: [], 1: [], 2: []}
            for row in test_rows:
                pid = (row.get("play_id") or "").strip()
                if not pid or pid in seen_play_ids:
                    continue
                raw_cid = (row.get("class_id") or "").strip()
                if raw_cid not in ("0", "1", "2"):
                    continue
                cid = int(raw_cid)
                cname = CLASS_NAMES[cid]
                vp_str = (row.get("video_path") or "").strip()
                candidates = []
                if vp_str:
                    vp = Path(vp_str)
                    candidates.append(vp if vp.is_absolute() else (PROJECT_ROOT / vp))
                candidates.append(TEST_DIR / f"{pid}.mp4")
                candidates.append(RAW_DIR / cname / f"{pid}.mp4")
                found_p = next((c for c in candidates if _probe_ok(c) is not None), None)
                if found_p is not None and found_p.resolve() not in seen_paths:
                    buckets[cid].append((found_p, row))

            # Prioritize Replay Archive + L2M variety within each class bucket
            for cid in (0, 1, 2):
                reps = [item for item in buckets[cid] if "replay" in (item[1].get("source") or "").lower()]
                l2ms = [item for item in buckets[cid] if "replay" not in (item[1].get("source") or "").lower()]
                interleaved: List[Tuple[Path, Dict[str, str]]] = []
                i_r, i_l = 0, 0
                while i_r < len(reps) or i_l < len(l2ms):
                    if i_r < len(reps):
                        interleaved.append(reps[i_r])
                        i_r += 1
                    if i_l < len(l2ms):
                        interleaved.append(l2ms[i_l])
                        i_l += 1
                buckets[cid] = interleaved

            cursors = {0: 0, 1: 0, 2: 0}
            while len(samples) < target_total:
                avail_cids = [c for c in (0, 1, 2) if cursors[c] < len(buckets[c])]
                if not avail_cids:
                    break
                # Pick class with fewest registered clips so far to balance 1:1:1
                pick_cid = min(avail_cids, key=lambda c: (class_counts[c], c))
                cand_path, cand_row = buckets[pick_cid][cursors[pick_cid]]
                cursors[pick_cid] += 1
                _register(cand_path, explicit_meta=cand_row)

        return samples

    hd_samples = _scan_samples(min_width, min_height)
    if hd_samples or (min_width <= 0 and min_height <= 0):
        return hd_samples
    return _scan_samples(0, 0)


def _set_eval_progress(job_id: str, progress: float, message: str, running: bool = True) -> None:
    if not job_id:
        return
    with _EVAL_PROGRESS_LOCK:
        entry = _EVAL_PROGRESS.get(job_id)
        t0 = entry["t0"] if entry is not None else time.perf_counter()
        _EVAL_PROGRESS[job_id] = {
            "job_id": job_id,
            "running": running,
            "progress": round(float(max(0.0, min(1.0, progress))), 3),
            "message": message,
            "t0": t0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        while len(_EVAL_PROGRESS) > 24:
            _EVAL_PROGRESS.popitem(last=False)


def _get_eval_progress(job_id: str) -> Dict[str, Any]:
    with _EVAL_PROGRESS_LOCK:
        entry = _EVAL_PROGRESS.get(job_id)
        if entry is None:
            return {"job_id": job_id, "running": False, "progress": 0.0, "message": "Waiting...", "elapsed_sec": 0.0}
        out = dict(entry)
        if out["running"]:
            out["elapsed_sec"] = round(time.perf_counter() - out["t0"], 2)
        out.pop("t0", None)
        return out


def _find_available_port(host: str, preferred_port: int, max_tries: int = 15) -> int:
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    for offset in range(max_tries):
        cand = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((bind_host, cand))
                return cand
            except OSError:
                continue
    return preferred_port


def _checkpoint_choices(default_checkpoint: Optional[str] = None) -> List[str]:
    names = ["auto"] + [p.name for p in list_available_checkpoints()]
    if default_checkpoint and default_checkpoint not in names:
        names.insert(1, default_checkpoint)
    return list(dict.fromkeys(names))


def _inspect_checkpoint_summaries() -> List[Dict[str, Any]]:
    """Return lightweight metadata summaries for all `.pt` checkpoints in `weights/` (cached by mtime)."""
    summaries: List[Dict[str, Any]] = []
    for p in list_available_checkpoints():
        try:
            st = p.stat()
            cache_k = (str(p), int(st.st_size), int(st.st_mtime_ns))
            if cache_k not in _CKPT_META_CACHE:
                info: Dict[str, Any] = {
                    "name": p.name,
                    "size_mb": round(st.st_size / (1024 * 1024), 1),
                    "backbone_arch": "swin3d_s",
                    "temperature": 1.0,
                    "val_acc": None,
                    "val_macro_f1": None,
                    "epochs": None,
                }
                try:
                    ckpt = torch.load(p, map_location="cpu", weights_only=False)
                    if isinstance(ckpt, dict):
                        info["backbone_arch"] = str(ckpt.get("backbone_arch") or "swin3d_s")
                        info["temperature"] = round(float(ckpt.get("temperature", 1.0)), 3)
                        meta = ckpt.get("metadata") or {}
                        bm = meta.get("best_metrics") or {}
                        if "val_acc" in bm:
                            info["val_acc"] = round(float(bm["val_acc"]), 4)
                        if "val_macro_f1" in bm:
                            info["val_macro_f1"] = round(float(bm["val_macro_f1"]), 4)
                        if "epochs_completed" in meta:
                            info["epochs"] = int(meta["epochs_completed"])
                    del ckpt
                except Exception:
                    pass
                _CKPT_META_CACHE[cache_k] = info
            summaries.append(_CKPT_META_CACHE[cache_k])
        except OSError:
            continue
    return summaries


def _get_cached_engine(
    profile_name: str,
    detector_mode: str = "basketball_yolo11s",
    checkpoint_choice: Optional[str] = None,
) -> AIRefereeEngine:
    ckpt_str = (checkpoint_choice or "auto").strip()
    key = f"{profile_name}::{detector_mode}::{ckpt_str}"
    with _ENGINE_LOCK:
        if key not in _ENGINE_CACHE:
            prof = get_hardware_profile(profile_name, detector_mode=detector_mode)
            configure_runtime_environment(prof)
            ckpt_arg: Optional[Path | str] = None if ckpt_str in ("", "auto") else ckpt_str
            _ENGINE_CACHE[key] = AIRefereeEngine(profile=prof, checkpoint_path=ckpt_arg)
        return _ENGINE_CACHE[key]


def _invalidate_engine_cache() -> None:
    with _ENGINE_LOCK:
        _ENGINE_CACHE.clear()
    _CKPT_META_CACHE.clear()


def _format_ruling_markdown(ruling_dict: Dict[str, Any]) -> str:
    cls_id = int(ruling_dict["predicted_class_id"])
    color = CLASS_HEX_COLORS.get(cls_id, "#22c55e")
    ckpt_note = (
        f"ACTIVE WEIGHTS: <b>{ruling_dict.get('checkpoint_name')}</b> "
        f"({ruling_dict.get('backbone_arch', 'swin3d_s').upper()} &bull; DETECTOR: {ruling_dict.get('detector_used')})"
        if ruling_dict.get("checkpoint_loaded")
        else f"PRETRAINED BASELINE ({ruling_dict.get('backbone_arch', 'swin3d_s').upper()} — fine-tune in Lab 02 for calibrated weights)"
    )
    probs = ruling_dict.get("probabilities", {})
    p_no = float(probs.get("no_foul", 0.0)) * 100.0
    p_def = float(probs.get("defensive_foul", 0.0)) * 100.0
    p_off = float(probs.get("offensive_foul", 0.0)) * 100.0
    foul_prob = p_def + p_off
    win_conf = float(ruling_dict.get("confidence", 0.0)) * 100.0
    ruling_conf_pct = (
        float(ruling_dict["ruling_confidence"]) * 100.0
        if "ruling_confidence" in ruling_dict
        else (p_no if cls_id == 0 else foul_prob)
    )
    grade = str(
        ruling_dict.get("review_grade")
        or (
            "CALL CONFIRMED"
            if ruling_conf_pct >= 58.0
            else ("CALL STANDS" if ruling_conf_pct >= 46.0 else "MARGINAL — FLOOR OFFICIAL REVIEW")
        )
    )
    primary_line = (
        f"CLEAN CONTEST PROBABILITY: <b>{p_no:.1f}%</b>"
        if cls_id == 0
        else f"FOUL PROBABILITY: <b>{foul_prob:.1f}%</b> &bull; WINNING CALL CONF: <b>{win_conf:.1f}%</b>"
    )
    v_attn = ruling_dict.get("view_attention_weights") or []
    attn_str = (
        f" &bull; VARS ATTN: <b>[{' / '.join(f'{w * 100:.0f}%' for w in v_attn)}]</b>"
        if len(v_attn) > 1
        else ""
    )

    return (
        f"<div style='padding:16px 20px;border-radius:10px;border-left:5px solid {color};"
        f"background:linear-gradient(135deg,#0f172a 0%,#0a101d 100%);border-top:1px solid #1e293b;"
        f"border-right:1px solid #1e293b;border-bottom:1px solid #1e293b;color:#f1f5f9;"
        f"font-family:Inter,-apple-system,BlinkMacSystemFont,system-ui,sans-serif;font-variant-numeric:tabular-nums;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;"
        f"font-size:10.5px;text-transform:uppercase;letter-spacing:0.12em;color:#94a3b8;font-weight:800;'>"
        f"<span>OFFICIAL VARS RECOMMENDATION // NBA RULE 12B &bull; {ruling_dict['profile_used'].upper()} ({ruling_dict['device_used']})</span>"
        f"<span style='padding:2px 8px;border-radius:4px;background:rgba(15,23,42,0.9);border:1px solid {color};color:{color};'>{grade}</span>"
        f"</div>"
        f"<div style='font-size:22px;font-weight:900;color:{color};margin:6px 0 4px 0;letter-spacing:-0.01em;'>"
        f"{ruling_dict['predicted_display_call']}"
        f"</div>"
        f"<div style='font-size:12.5px;color:#e2e8f0;margin-bottom:7px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;'>"
        f"{primary_line}"
        f"</div>"
        f"<div style='font-size:12.5px;color:#38bdf8;margin-bottom:6px;'>"
        f"BALL LOCK BOX: <b>{ruling_dict.get('ball_box_side', 0)}px</b> &nbsp;|&nbsp; "
        f"<span style='color:#fbbf24;'>BODIES IN BOX @ WHISTLE: <b>{ruling_dict.get('bodies_in_ball_box', 0)}</b></span>"
        f"{attn_str}"
        f"</div>"
        f"<div style='font-size:12.5px;color:#cbd5e1;margin-bottom:8px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;'>"
        f"NO FOUL (VERTICALITY): <b>{p_no:.1f}%</b> &bull; DEFENSIVE ON-BALL: <b>{p_def:.1f}%</b> &bull; OFFENSIVE CHARGE/PUSH: <b>{p_off:.1f}%</b>"
        f"</div>"
        f"<div style='font-size:11.5px;color:#94a3b8;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;'>"
        f"WHISTLE IMPACT @ <b>{ruling_dict['whistle_timestamp_sec']:.2f}s</b> "
        f"(FRM {ruling_dict['whistle_frame_idx']:04d}) &bull; "
        f"CONTACT: <b>{ruling_dict['peak_contact_score']:.2f}</b> &bull; "
        f"BALL LOCK: <b>{ruling_dict['ball_detection_rate'] * 100:.0f}%</b> &bull; "
        f"LATENCY: <b>{ruling_dict['latency_sec']:.2f}s</b><br/>"
        f"<span style='font-size:10.5px;color:#64748b;'>{ckpt_note}</span>"
        f"</div></div>"
    )


def build_gradio_interface(default_checkpoint: Optional[str] = None) -> Any:
    """Build the 2-Tab Gradio `Blocks` application (used when `--share` or `--gradio` is requested)."""
    import gradio as gr

    samples = list(_discover_sample_clips().values())
    sample_paths = [[str(s["path"])] for s in samples[:6]]

    def _run_gradio_eval(
        video_file: Any,
        ckpt_choice: str,
        profile_choice: str,
        detector_choice: str,
        start_s: float,
        end_s: float,
        sensitivity: float,
        cb_bias: float,
        temp_val: float,
        box_scale: float,
        ball_box_on: bool,
        spot_on: bool,
        hud_on: bool,
        speed_val: float,
    ) -> Tuple[Optional[str], str, Dict[str, float], Dict[str, Any]]:
        if isinstance(video_file, dict):
            video_file = video_file.get("name") or video_file.get("video") or video_file.get("path")
        if not video_file:
            return None, "Please upload or select a basketball video clip first.", {}, {}

        engine = _get_cached_engine(profile_choice, detector_choice, ckpt_choice or default_checkpoint)
        out_name = f"ui_{Path(video_file).stem}_{uuid.uuid4().hex[:6]}_ai_ref.mp4"
        out_path = ANNOTATED_DIR / out_name
        t_override = float(temp_val) if float(temp_val) > 0.05 else None
        ruling = engine.evaluate_video(
            video_path=video_file,
            render_annotated=True,
            output_video_path=out_path,
            foul_sensitivity=float(sensitivity),
            charge_block_bias=float(cb_bias),
            temperature_override=t_override,
            start_sec=float(start_s or 0.0),
            end_sec=float(end_s or 0.0),
            ball_box_scale=float(box_scale),
            show_ball_box=bool(ball_box_on),
            show_ball_spotlight=bool(spot_on),
            show_hud=bool(hud_on),
            playback_speed=float(speed_val),
        )
        r_dict = ruling.to_dict()
        probs_pretty = {
            "No Foul (Legal Guarding)": r_dict["probabilities"]["no_foul"],
            "Defensive On-Ball Foul": r_dict["probabilities"]["defensive_foul"],
            "Offensive On-Ball Foul": r_dict["probabilities"]["offensive_foul"],
        }
        return r_dict["annotated_video_path"], _format_ruling_markdown(r_dict), probs_pretty, r_dict

    def _gradio_add_sample(
        video_file: Any,
        cls_choice: str,
        start_s: float,
        end_s: float,
        box_scale: float,
        foul_f: float,
        nofoul_f: float,
    ) -> str:
        if isinstance(video_file, dict):
            video_file = video_file.get("name") or video_file.get("video") or video_file.get("path")
        if not video_file:
            return "Upload a video clip in the player first before adding it to the tuning set."
        cls_map = {"0: No Foul": 0, "1: Defensive Foul": 1, "2: Offensive Foul": 2}
        engine = _get_cached_engine("auto", "basketball_yolo11s", default_checkpoint)
        s_val, e_val, bs_val = float(start_s or 0.0), float(end_s or 0.0), float(box_scale)
        cached_tr = engine.get_cached_tracking(video_file, s_val, e_val, bs_val)
        cached_tt = engine.get_cached_track_and_peak_tube(video_file, s_val, e_val, bs_val)
        f_idx = int(round(foul_f)) if (foul_f is not None and int(round(foul_f)) >= 0) else None
        nf_idx = int(round(nofoul_f)) if (nofoul_f is not None and int(round(nofoul_f)) >= 0) else None
        res = add_labeled_clip_for_tuning(
            video_path=video_file,
            class_id=cls_map.get(cls_choice, 0),
            profile=engine.profile,
            start_sec=s_val,
            end_sec=e_val,
            ball_box_scale=bs_val,
            foul_frame_idx=f_idx,
            no_foul_frame_idx=nf_idx,
            shared_tracker=engine.tracker,
            cached_tracking=cached_tr,
            cached_track_and_tube=cached_tt,
        )
        st_cnt = res.get("saved_tubes", 1)
        n_saved = int(st_cnt) if isinstance(st_cnt, int) else len(st_cnt)
        return (
            f"Saved `{res['play_id']}` ({res['class_name']}, +{n_saved} tubes; "
            f"whistle frame={res.get('foul_frame_idx')}). Dataset now has {res['stats']['total_tubes']} tubes: {res['stats']['by_class']}"
        )

    def _gradio_tune(
        init_mode: str,
        arch_choice: str,
        bmode_choice: str,
        ep: int,
        lr_val: float,
        gamma_val: float,
        drop_val: float,
        save_name: str,
    ) -> Tuple[Dict[str, Any], Any]:
        stats = get_tubes_dataset_stats(TUBES_DIR)
        if stats["total_tubes"] < 3:
            generate_synthetic_demo_tubes(num_samples_per_class=8, output_dir=TUBES_DIR)

        prof = get_hardware_profile("auto", backbone_arch=arch_choice)
        configure_runtime_environment(prof)
        init_ckpt = select_default_checkpoint(prof) if init_mode.startswith("Warm") else None
        clean_name = Path(save_name.strip() or "tuned_ai_ref.pt").name
        if not clean_name.endswith(".pt"):
            clean_name += ".pt"
        dest_ckpt = WEIGHTS_DIR / clean_name

        out = train_ai_referee(
            profile=prof,
            tubes_dir=TUBES_DIR,
            checkpoint_path=dest_ckpt,
            local_lite_path=None,
            init_from_checkpoint=init_ckpt,
            epochs=int(ep),
            learning_rate=float(lr_val),
            backbone_arch=arch_choice,
            backbone_mode=bmode_choice,
            focal_gamma=float(gamma_val),
            dropout=float(drop_val),
        )
        _invalidate_engine_cache()
        return out["best_metrics"], gr.update(choices=_checkpoint_choices(), value=clean_name)

    with gr.Blocks(title="AI Referee Studio — VAR & Model Tuner") as demo:
        gr.Markdown(
            "# AI Referee Studio: Single Ball-Box VAR Officiating & Model Tuner\n"
            "Powered by **`Basketball-YOLO11s`** + **`Swin3D-S` (49.8M)** + **`YOLOv11-Pose`** + **VARS Multi-View Attention**."
        )
        with gr.Tabs():
            with gr.TabItem("1. Live Play Review & VAR Desk"):
                with gr.Row():
                    with gr.Column(scale=5):
                        video_in = gr.Video(label="Basketball Video Clip")
                        if sample_paths:
                            gr.Examples(examples=sample_paths, inputs=[video_in], label="Built-In Sample Plays")
                        run_btn = gr.Button("⚡ Review Play with AI Referee", variant="primary")
                        with gr.Row():
                            ckpt_dd = gr.Dropdown(
                                choices=_checkpoint_choices(default_checkpoint),
                                value=default_checkpoint or "auto",
                                label="Model Checkpoint (.pt)",
                            )
                            prof_dd = gr.Dropdown(["auto", "local-lite", "colab-t4"], value="auto", label="Profile")
                            det_dd = gr.Dropdown(
                                ["basketball_yolo11s", "yolo11n"],
                                value="basketball_yolo11s",
                                label="Ball Detector",
                            )
                        with gr.Row():
                            start_num = gr.Number(value=0.0, label="Trim Start (sec)")
                            end_num = gr.Number(value=0.0, label="Trim End (sec, 0=full)")
                            speed_dd = gr.Dropdown(
                                choices=[("1.0x Normal", 1.0), ("0.5x Slow-Mo Replay", 0.5)],
                                value=1.0,
                                label="Export Speed",
                            )
                        sens_sl = gr.Slider(
                            MIN_WHISTLE_SENSITIVITY,
                            MAX_WHISTLE_SENSITIVITY,
                            value=DEFAULT_WHISTLE_SENSITIVITY,
                            step=0.01,
                            label="Whistle Sensitivity",
                        )
                        bias_sl = gr.Slider(-0.35, 0.35, value=0.0, step=0.05, label="Charge <-> Block Balance (-Def / +Off)")
                        temp_sl = gr.Slider(0.0, 2.50, value=0.0, step=0.10, label="Temperature Override (0 = Calibrated)")
                        box_scale_sl = gr.Slider(0.70, 1.40, value=1.00, step=0.05, label="Ball Box Size Multiplier")
                        with gr.Row():
                            ball_box_cb = gr.Checkbox(True, label="Show Ball Box")
                            spot_cb = gr.Checkbox(True, label="Ball Spotlight & Trail")
                            hud_cb = gr.Checkbox(True, label="Scoreboard HUD")

                        with gr.Accordion("Teach Referee: Add Clip & Whistle Timing to Tuning Dataset", open=False):
                            lbl_dd = gr.Dropdown(
                                ["0: No Foul", "1: Defensive Foul", "2: Offensive Foul"],
                                value="1: Defensive Foul",
                                label="True On-Ball Ruling",
                            )
                            with gr.Row():
                                foul_f_num = gr.Number(value=-1, precision=0, label="Foul / Whistle Frame (-1 = auto)")
                                nofoul_f_num = gr.Number(value=-1, precision=0, label="No-Foul Window Frame (-1 = none)")
                            add_btn = gr.Button("Save Clip to Tuning Set")
                            add_msg = gr.Markdown()

                    with gr.Column(scale=6):
                        banner_html = gr.HTML()
                        video_out = gr.Video(label="Annotated Single Ball-Box Broadcast HUD")
                        probs_label = gr.Label(num_top_classes=3, label="3-Class Referee Probabilities")
                        with gr.Accordion("Raw Frame & Ball Telemetry JSON", open=False):
                            telemetry_json = gr.JSON(label="Telemetry")

            with gr.TabItem("2. Model Studio & Fine-Tuner"):
                gr.Markdown(
                    "Fine-tune the AI Referee on tubes in `data/tubes/` and hot-reload the `.pt` checkpoint into Tab 1."
                )
                with gr.Row():
                    init_dd = gr.Dropdown(
                        ["Warm-Start from Current Checkpoint", "Fresh Pretrained Backbone"],
                        value="Warm-Start from Current Checkpoint",
                        label="Initialization",
                    )
                    arch_dd = gr.Dropdown(["swin3d_s", "r2plus1d_18"], value="swin3d_s", label="Video Backbone")
                    bmode_dd = gr.Dropdown(
                        ["frozen_cached", "partial_finetune", "full_finetune"],
                        value="frozen_cached",
                        label="Tuning Scope ('frozen_cached' runs in seconds locally!)",
                    )
                with gr.Row():
                    ep_sl = gr.Slider(1, 30, value=14, step=1, label="Epochs")
                    lr_num = gr.Number(value=0.00028, label="Learning Rate")
                    gamma_sl = gr.Slider(0.5, 3.0, value=1.35, step=0.05, label="Focal Loss Gamma")
                    drop_sl = gr.Slider(0.10, 0.60, value=0.40, step=0.05, label="Head Dropout")
                save_txt = gr.Textbox(value="tuned_ai_ref.pt", label="Output Checkpoint Filename (in weights/)")
                tune_btn = gr.Button("🚀 Start Model Fine-Tuning", variant="primary")
                tune_json = gr.JSON(label="Best Validation Metrics & Confusion Matrix")

        run_btn.click(
            fn=_run_gradio_eval,
            inputs=[
                video_in,
                ckpt_dd,
                prof_dd,
                det_dd,
                start_num,
                end_num,
                sens_sl,
                bias_sl,
                temp_sl,
                box_scale_sl,
                ball_box_cb,
                spot_cb,
                hud_cb,
                speed_dd,
            ],
            outputs=[video_out, banner_html, probs_label, telemetry_json],
        )
        add_btn.click(
            fn=_gradio_add_sample,
            inputs=[video_in, lbl_dd, start_num, end_num, box_scale_sl, foul_f_num, nofoul_f_num],
            outputs=[add_msg],
        )
        tune_btn.click(
            fn=_gradio_tune,
            inputs=[init_dd, arch_dd, bmode_dd, ep_sl, lr_num, gamma_sl, drop_sl, save_txt],
            outputs=[tune_json, ckpt_dd],
        )

    return demo


_LOCAL_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>NBA VAR Co-Pilot</title>
<style>
  :root {
    --bg: #080C14;
    --panel: #0F1624;
    --surface: #0A0F1A;
    --surface-hover: #152033;
    --border: #1E293B;
    --border-hi: #2E3F5C;
    --accent: #2563EB;
    --accent-hi: #3B82F6;
    --cyan: #38BDF8;
    --green: #22C55E;
    --crimson: #F43F5E;
    --amber: #F59E0B;
    --text: #F8FAFC;
    --text-sec: #CBD5E1;
    --muted: #94A3B8;
    --dim: #64748B;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    --mono: "SF Mono", "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  body {
    background-image: radial-gradient(900px 380px at 18% -10%, rgba(37, 99, 235, 0.10), transparent 60%);
    padding-bottom: 40px;
  }
  .tabular {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }

  /* ================= MINIMAL HEADER ================= */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(8, 12, 20, 0.90);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--border);
  }
  .topbar-inner {
    max-width: 1440px;
    margin: 0 auto;
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-mark {
    width: 30px;
    height: 30px;
    border-radius: 7px;
    background: linear-gradient(135deg, #2563EB 0%, #F43F5E 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 11px;
    letter-spacing: 0.04em;
    color: #FFF;
  }
  .brand-title {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #FFF;
  }

  .nav-tabs {
    display: inline-flex;
    background: var(--surface);
    padding: 3px;
    border-radius: 9px;
    border: 1px solid var(--border);
    gap: 3px;
  }
  .tab-btn {
    background: transparent;
    color: var(--muted);
    border: none;
    padding: 6px 15px;
    border-radius: 6px;
    cursor: pointer;
    font-family: var(--sans);
    font-weight: 600;
    font-size: 13px;
    transition: all 0.14s ease;
  }
  .tab-btn:hover { color: #FFF; }
  .tab-btn.active {
    background: var(--accent);
    color: #FFF;
  }

  .status-strip {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .status-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--text-sec);
  }
  .led-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--green);
    flex-shrink: 0;
  }
  .led-dot.cyan { background: var(--cyan); }
  .led-dot.amber { background: var(--amber); }
  .led-dot.crimson { background: var(--crimson); }

  /* ================= LAYOUT ================= */
  .wrap {
    max-width: 1440px;
    margin: 20px auto 0 auto;
    padding: 0 24px;
  }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .studio-grid {
    display: grid;
    grid-template-columns: 360px minmax(0, 1fr);
    gap: 22px;
    align-items: start;
  }
  @media (max-width: 1040px) {
    .studio-grid { grid-template-columns: 1fr; }
  }

  /* ================= CARDS & COLLAPSIBLE DRAWERS ================= */
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 15px 16px;
  }
  .card + .card, .card + details.drawer-card, details.drawer-card + .card, details.drawer-card + details.drawer-card {
    margin-top: 12px;
  }
  .card-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }
  .sec-title {
    font-size: 13px;
    font-weight: 600;
    color: #F1F5F9;
    margin: 0;
  }
  .badge-mini {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    color: var(--muted);
    background: var(--surface);
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--border);
  }

  details.drawer-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 11px 16px;
  }
  details.drawer-card > summary {
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    color: var(--text-sec);
    user-select: none;
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  details.drawer-card > summary::-webkit-details-marker { display: none; }
  details.drawer-card > summary::after {
    content: "▾";
    color: var(--muted);
    font-size: 12px;
    transition: transform 0.15s ease;
  }
  details.drawer-card[open] > summary::after {
    transform: rotate(180deg);
  }
  .drawer-body {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
  }

  /* ================= UPLOAD & RECOMMENDED CLIPS ================= */
  .upload-row {
    display: flex;
    gap: 8px;
    align-items: stretch;
    margin-bottom: 10px;
  }
  .dropzone {
    flex: 1;
    border: 1px dashed var(--border-hi);
    border-radius: 8px;
    background: var(--surface);
    padding: 8px 11px;
    text-align: center;
    cursor: pointer;
    transition: all 0.14s ease;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--cyan);
    background: rgba(56, 189, 248, 0.07);
  }
  .dropzone input[type=file] {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
    width: 100%;
    height: 100%;
  }
  .dz-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-sec);
  }

  .active-clip-bar {
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
    padding: 6px 10px;
    border-radius: 8px;
    background: rgba(37, 99, 235, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.35);
    font-size: 12px;
    color: #BFDBFE;
  }
  .active-clip-bar.show { display: flex; }
  .clip-name-trunc {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-weight: 600;
  }

  .filter-pills {
    display: flex;
    gap: 5px;
    margin-bottom: 8px;
    flex-wrap: wrap;
  }
  .flt-btn {
    flex: 1;
    background: var(--surface);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 7px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.13s ease;
  }
  .flt-btn:hover { color: #FFF; border-color: var(--border-hi); }
  .flt-btn.active {
    background: rgba(37, 99, 235, 0.22);
    border-color: var(--accent-hi);
    color: #FFF;
  }

  .sample-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    max-height: 280px;
    overflow-y: auto;
    padding-right: 3px;
  }
  .sample-list::-webkit-scrollbar { width: 5px; }
  .sample-list::-webkit-scrollbar-track { background: transparent; }
  .sample-list::-webkit-scrollbar-thumb { background: #26344D; border-radius: 99px; }

  .clip-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    width: 100%;
    text-align: left;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    cursor: pointer;
    color: var(--text-sec);
    transition: all 0.12s ease;
  }
  .clip-card:hover {
    background: var(--surface-hover);
    border-color: var(--border-hi);
    color: #FFF;
  }
  .clip-card.selected {
    background: rgba(37, 99, 235, 0.18);
    border-color: var(--accent-hi);
    color: #FFF;
  }
  .clip-card-title {
    font-size: 12.5px;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    flex: 1;
  }
  .clip-card-tags {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    flex-shrink: 0;
  }
  .ctag {
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    border: 1px solid transparent;
  }
  .ctag-0 { background: rgba(34, 197, 94, 0.14); color: #86EFAC; border-color: rgba(34, 197, 94, 0.30); }
  .ctag-1 { background: rgba(244, 63, 94, 0.14); color: #FDA4AF; border-color: rgba(244, 63, 94, 0.30); }
  .ctag-2 { background: rgba(245, 158, 11, 0.14); color: #FCD34D; border-color: rgba(245, 158, 11, 0.30); }
  .ctag-demo { background: rgba(56, 189, 248, 0.14); color: #BAE6FD; border-color: rgba(56, 189, 248, 0.30); }
  .stag {
    font-size: 10px;
    color: var(--dim);
    font-weight: 600;
  }

  /* ================= FORMS & BUTTONS ================= */
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
  label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: var(--text-sec);
    margin-top: 8px;
    margin-bottom: 4px;
    font-weight: 500;
  }
  .val-pill {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    color: var(--cyan);
    font-weight: 600;
  }
  input[type=number], input[type=text], select {
    width: 100%;
    background: var(--surface);
    color: #F8FAFC;
    border: 1px solid var(--border-hi);
    border-radius: 8px;
    padding: 7px 9px;
    font-size: 12.5px;
    font-family: var(--sans);
    outline: none;
  }
  input[type=number]:focus, input[type=text]:focus, select:focus {
    border-color: var(--accent-hi);
  }
  input[type=range] {
    width: 100%;
    accent-color: var(--accent-hi);
    margin: 4px 0 2px 0;
    cursor: pointer;
  }
  .range-ends {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--dim);
  }

  .btn-primary {
    width: 100%;
    padding: 11px 16px;
    background: var(--accent);
    color: #FFF;
    font-weight: 600;
    font-size: 13.5px;
    border: 1px solid rgba(96, 165, 250, 0.35);
    border-radius: 9px;
    cursor: pointer;
    box-shadow: 0 4px 16px rgba(37, 99, 235, 0.28);
    transition: background 0.14s ease, transform 0.1s ease, opacity 0.14s;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 7px;
  }
  .btn-primary:hover:not(:disabled) {
    background: var(--accent-hi);
    transform: translateY(-1px);
  }
  .btn-primary:disabled { opacity: 0.55; cursor: wait; }

  .btn-secondary {
    width: 100%;
    padding: 8px 12px;
    background: #162238;
    color: #E2E8F0;
    border: 1px solid var(--border-hi);
    border-radius: 8px;
    font-weight: 600;
    font-size: 12.5px;
    cursor: pointer;
    transition: all 0.13s;
  }
  .btn-secondary:hover:not(:disabled) {
    background: #1E2E4A;
    border-color: var(--cyan);
    color: #FFF;
  }
  .btn-rerender {
    display: none;
    margin-top: 9px;
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.45);
    color: #FDE68A;
  }
  .btn-rerender.show { display: block; }

  .mini-btn {
    background: var(--surface);
    color: var(--text-sec);
    border: 1px solid var(--border-hi);
    border-radius: 7px;
    padding: 5px 9px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.12s;
  }
  .mini-btn:hover { background: var(--surface-hover); color: #FFF; border-color: var(--cyan); }
  .trim-helpers { display: flex; gap: 5px; margin-top: 6px; }
  .trim-helpers .mini-btn { flex: 1; }

  .toggle-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 9px; }
  .tpill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 5px 9px;
    border-radius: 7px;
    font-size: 11.5px;
    color: var(--text-sec);
    cursor: pointer;
    user-select: none;
    margin: 0;
  }
  .tpill input { margin: 0; accent-color: var(--accent-hi); }

  /* ================= PROGRESS CARD ================= */
  .progress-card {
    display: none;
    margin-bottom: 14px;
    padding: 12px 15px;
    border-radius: 11px;
    background: var(--panel);
    border: 1px solid rgba(56, 189, 248, 0.4);
  }
  .progress-card.show { display: block; }
  .prog-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12.5px;
    font-weight: 600;
    color: #E2E8F0;
  }
  .prog-track {
    height: 6px;
    background: var(--surface);
    border-radius: 999px;
    overflow: hidden;
    margin: 8px 0;
  }
  .prog-fill {
    height: 100%;
    width: 8%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2563EB, #38BDF8, #22C55E);
    transition: width 0.24s ease;
  }
  .prog-steps {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    font-size: 11px;
    color: var(--dim);
  }
  .pstep {
    padding: 3px 6px;
    border-radius: 6px;
    background: var(--surface);
    text-align: center;
    font-weight: 600;
  }
  .pstep.active { color: var(--cyan); background: rgba(56, 189, 248, 0.12); }
  .pstep.done { color: #86EFAC; }

  /* ================= CLEAN VERDICT CARD ================= */
  .ruling-hero {
    border-radius: 12px;
    padding: 16px 18px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent-hi);
    transition: border-color 0.18s ease;
  }
  .hero-top-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }
  .hero-title-group {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .hero-call {
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.02em;
  }
  .grade-badge {
    display: none;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border-hi);
    color: var(--muted);
  }
  .grade-badge.show { display: inline-block; }
  .grade-badge.confirmed {
    background: rgba(34, 197, 94, 0.14);
    border-color: rgba(34, 197, 94, 0.45);
    color: #86EFAC;
  }
  .grade-badge.stands {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.45);
    color: #FCD34D;
  }
  .grade-badge.marginal {
    background: rgba(244, 63, 94, 0.14);
    border-color: rgba(244, 63, 94, 0.45);
    color: #FDA4AF;
  }
  .live-cal-tag {
    display: none;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 9px;
    border-radius: 999px;
    background: rgba(245, 158, 11, 0.16);
    color: #FDE68A;
    border: 1px solid rgba(245, 158, 11, 0.4);
  }
  .live-cal-tag.show { display: inline-block; }

  .hero-summary-right {
    display: flex;
    align-items: baseline;
    gap: 12px;
    font-size: 13px;
    color: var(--text-sec);
  }
  .hero-conf {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 18px;
    font-weight: 700;
    color: var(--cyan);
  }

  .prob-bars {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 12px;
  }
  @media (max-width: 680px) {
    .prob-bars { grid-template-columns: 1fr; gap: 7px; }
  }
  .pbar-row {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
  }
  .pbar-row.winning {
    border-color: var(--border-hi);
    background: rgba(255, 255, 255, 0.03);
  }
  .pbar-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 5px;
    font-size: 12px;
  }
  .pbar-lbl { font-weight: 600; color: var(--muted); }
  .pbar-row.winning .pbar-lbl { color: #FFF; }
  .pbar-pct {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    color: #E2E8F0;
  }
  .pbar-track {
    height: 6px;
    background: #060910;
    border-radius: 999px;
    overflow: hidden;
  }
  .pbar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.16s ease;
  }

  /* ================= VIDEO STAGE & SIMPLE TRANSPORT ================= */
  .player-card {
    margin-top: 14px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  .player-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 9px 14px;
    border-bottom: 1px solid var(--border);
    background: rgba(10, 15, 26, 0.65);
  }
  .player-time-info {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text-sec);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .player-hdr-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .view-modes {
    display: inline-flex;
    background: var(--surface);
    padding: 2px;
    border-radius: 8px;
    border: 1px solid var(--border);
    gap: 2px;
  }
  .vm-btn {
    background: transparent;
    color: var(--muted);
    border: none;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .vm-btn:hover { color: #FFF; }
  .vm-btn.active {
    background: #1D2B45;
    color: #FFF;
  }

  .video-grid { display: grid; grid-template-columns: 1fr; background: #000; }
  .video-grid.dual { grid-template-columns: 1fr 1fr; gap: 2px; background: var(--border); }
  @media (max-width: 800px) { .video-grid.dual { grid-template-columns: 1fr; } }
  .vid-box {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    max-height: 560px;
    background: #000;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .vid-tag {
    position: absolute;
    top: 10px;
    left: 10px;
    z-index: 5;
    background: rgba(8, 12, 20, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #E2E8F0;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    pointer-events: none;
  }
  video,
  #outVideo,
  #srcVideo {
    width: 100%;
    height: 100%;
    aspect-ratio: 16 / 9;
    object-fit: contain;
    display: block;
    background: #000;
  }
  .empty-stage {
    padding: 64px 24px;
    text-align: center;
    color: var(--muted);
    font-size: 13.5px;
  }

  .transport-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 9px 14px;
    background: var(--surface);
    border-top: 1px solid var(--border);
  }
  .t-group {
    display: flex;
    align-items: center;
    gap: 5px;
    flex-wrap: wrap;
  }
  .t-btn {
    background: var(--panel);
    color: var(--text-sec);
    border: 1px solid var(--border-hi);
    padding: 5px 10px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .t-btn:hover { background: var(--surface-hover); color: #FFF; border-color: var(--cyan); }
  .t-btn.play-toggle {
    min-width: 78px;
    background: #17253F;
    color: #FFF;
  }
  .t-btn.play-toggle.playing {
    background: rgba(34, 197, 94, 0.18);
    border-color: rgba(34, 197, 94, 0.55);
    color: #86EFAC;
  }
  .t-btn.active {
    background: rgba(37, 99, 235, 0.24);
    border-color: var(--accent-hi);
    color: #FFF;
  }
  .t-btn.whistle-btn {
    background: rgba(244, 63, 94, 0.16);
    border-color: rgba(244, 63, 94, 0.55);
    color: #FECDD3;
  }
  .t-btn.whistle-btn:hover {
    background: rgba(244, 63, 94, 0.30);
    color: #FFF;
  }

  .keys-help {
    position: relative;
    display: inline-flex;
    align-items: center;
  }
  .keys-badge {
    font-size: 11.5px;
    color: var(--muted);
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 8px;
    cursor: default;
    font-weight: 600;
  }
  .keys-popover {
    display: none;
    position: absolute;
    right: 0;
    bottom: calc(100% + 7px);
    z-index: 30;
    white-space: nowrap;
    background: #0B111E;
    border: 1px solid var(--border-hi);
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 11.5px;
    color: var(--text-sec);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.5);
  }
  .keys-help:hover .keys-popover { display: block; }

  /* Compact Single-Row Camera Angle Pills */
  .cam-pills-row {
    display: none;
    align-items: center;
    gap: 6px;
    padding: 8px 14px;
    border-top: 1px solid var(--border);
    background: rgba(10, 15, 26, 0.5);
    flex-wrap: wrap;
  }
  .cam-pills-row.show { display: flex; }
  .cam-row-lbl {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted);
    margin-right: 4px;
  }
  .cam-matrix-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    flex: 1;
  }
  .cam-pill {
    background: var(--surface);
    border: 1px solid var(--border-hi);
    color: var(--text-sec);
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    font-variant-numeric: tabular-nums;
    transition: all 0.12s ease;
  }
  .cam-pill:hover { border-color: var(--cyan); color: #FFF; background: var(--surface-hover); }
  .cam-pill.primary-impact {
    background: rgba(244, 63, 94, 0.15);
    border-color: rgba(244, 63, 94, 0.55);
    color: #FECDD3;
  }
  .cam-pill.active-cue {
    box-shadow: 0 0 0 1.5px var(--cyan);
    color: #FFF;
  }

  /* Keep redundant HTML middle frame slider hidden while preserving DOM elements */
  #frameScrubberBar { display: none !important; }

  /* Clean Single Interactive Canvas Timeline */
  .timeline-wrap {
    padding: 10px 14px 12px 14px;
    border-top: 1px solid var(--border);
    background: var(--panel);
  }
  .tl-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 6px;
    flex-wrap: wrap;
    gap: 8px;
  }
  .tl-legend { display: flex; gap: 12px; align-items: center; }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; font-weight: 500; }
  .leg-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  canvas#timelineCanvas {
    width: 100%;
    height: 82px;
    display: block;
    cursor: crosshair;
    border-radius: 8px;
    background: var(--surface);
    border: 1px solid var(--border);
  }

  /* Pin buttons & chips */
  .pin-btn-foul {
    background: rgba(244, 63, 94, 0.14);
    color: #FECDD3;
    border: 1px solid rgba(244, 63, 94, 0.45);
    padding: 6px 10px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .pin-btn-foul:hover { background: rgba(244, 63, 94, 0.28); color: #FFF; }
  .pin-btn-nofoul {
    background: rgba(34, 197, 94, 0.14);
    color: #BBF7D0;
    border: 1px solid rgba(34, 197, 94, 0.45);
    padding: 6px 10px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .pin-btn-nofoul:hover { background: rgba(34, 197, 94, 0.26); color: #FFF; }
  .pin-chips-wrap { display: flex; flex-wrap: wrap; gap: 6px; }
  .pin-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-family: var(--mono);
    font-weight: 600;
  }
  .pin-chip-foul { background: rgba(244, 63, 94, 0.15); border: 1px solid rgba(244, 63, 94, 0.4); color: #FDA4AF; }
  .pin-chip-nofoul { background: rgba(34, 197, 94, 0.15); border: 1px solid rgba(34, 197, 94, 0.4); color: #86EFAC; }
  .pin-act {
    background: transparent;
    border: none;
    color: inherit;
    cursor: pointer;
    font-weight: 700;
    padding: 0 2px;
  }

  /* Bottom Quiet Technical Drawer */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }
  @media (max-width: 700px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi-tile {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .kpi-lbl { font-size: 11px; color: var(--muted); font-weight: 500; }
  .kpi-val { font-family: var(--mono); font-size: 15px; font-weight: 700; color: #F8FAFC; margin-top: 2px; }
  .kpi-sub { font-size: 10.5px; color: var(--dim); }
  pre.code-box {
    background: var(--surface);
    padding: 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    overflow: auto;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--text-sec);
    max-height: 220px;
    margin: 8px 0 0 0;
  }

  /* ================= TAB 2: FINE-TUNE MODEL ================= */
  .stat-boxes {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 10px;
  }
  .stat-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 11px;
  }
  .stat-k { font-size: 11px; color: var(--muted); font-weight: 500; }
  .stat-v { font-family: var(--mono); font-size: 19px; font-weight: 700; margin-top: 2px; }
  .dist-bar {
    display: flex;
    height: 7px;
    border-radius: 999px;
    overflow: hidden;
    background: var(--surface);
    margin: 9px 0;
  }
  .val-metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 12px;
  }
  @media (max-width: 720px) { .val-metrics-grid { grid-template-columns: repeat(2, 1fr); } }
  .charts-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 12px;
  }
  @media (max-width: 820px) { .charts-row { grid-template-columns: 1fr; } }
  .chart-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px;
  }
  .chart-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 6px;
  }
  canvas.train-canvas {
    width: 100%;
    height: 160px;
    display: block;
  }
  .cm-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 4px;
    margin-top: 6px;
    font-size: 12px;
  }
  .cm-table th { color: var(--muted); font-size: 11px; font-weight: 600; padding: 4px; text-align: center; }
  .cm-cell {
    border-radius: 7px;
    padding: 8px 6px;
    text-align: center;
    font-family: var(--mono);
    font-weight: 700;
  }
  .ckpt-list { display: grid; gap: 6px; margin-top: 6px; }
  .ckpt-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 8px;
    background: var(--panel);
    border: 1px solid var(--border);
    font-size: 12px;
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-mark">VAR</div>
      <h1 class="brand-title">NBA VAR Co-Pilot</h1>
    </div>

    <nav class="nav-tabs">
      <button class="tab-btn active" id="tabBtnReview" onclick="switchTab('review')">Play Review</button>
      <button class="tab-btn" id="tabBtnTune" onclick="switchTab('tune')">Fine-Tune Model</button>
    </nav>

    <div class="status-strip">
      <div class="status-chip"><span class="led-dot" id="accelLed"></span><span id="accelPill">Ready</span></div>
      <div class="status-chip"><span class="led-dot cyan" id="modelLed"></span><span id="statusPill">Loading...</span></div>
      <div class="status-chip"><span class="led-dot cyan" id="corpusLed"></span><span id="corpusPill">--</span></div>
      <div class="status-chip" id="latencyChipWrap" style="display:none;"><span class="led-dot" id="latencyLed"></span><span id="latencyPill"></span></div>
    </div>
  </div>
</header>

<main class="wrap">
  <!-- ================= TAB 1: PLAY REVIEW ================= -->
  <section id="tab-review" class="tab-pane active">
    <div class="studio-grid">
      <!-- LEFT SIDEBAR -->
      <div>
        <form id="refForm">
          <!-- 1. Recommended Clips & Upload -->
          <div class="card">
            <div class="card-hdr">
              <h2 class="sec-title">Clips</h2>
              <span class="badge-mini" id="clipDurBadge" style="display:none;"></span>
            </div>

            <div class="upload-row">
              <div class="dropzone" id="dropZone">
                <input type="file" id="videoFile" accept="video/*" />
                <div class="dz-title">Upload Video</div>
              </div>
              <button type="button" class="mini-btn" onclick="fetchNbaDemoClip()" id="fetchDemoBtn">+ Fetch Clip</button>
            </div>

            <div class="active-clip-bar" id="activeClipBar">
              <span class="clip-name-trunc" id="activeClipName">clip.mp4</span>
              <span id="activeClipMeta" class="tabular" style="font-size:11px;white-space:nowrap;"></span>
            </div>

            <div class="filter-pills" id="clipFilterBar">
              <button type="button" class="flt-btn active" data-filter="all" onclick="setClipFilter('all', this)">All</button>
              <button type="button" class="flt-btn" data-filter="0" onclick="setClipFilter('0', this)">No Foul</button>
              <button type="button" class="flt-btn" data-filter="1" onclick="setClipFilter('1', this)">Def Foul</button>
              <button type="button" class="flt-btn" data-filter="2" onclick="setClipFilter('2', this)">Off Foul</button>
            </div>

            <div class="sample-list" id="sampleChips">
              <span style="font-size:12px;color:var(--muted);padding:6px;">Loading clips...</span>
            </div>

            <div style="margin-top:12px;">
              <button type="submit" class="btn-primary" id="submitBtn">
                <span>Analyze Play</span>
              </button>
            </div>
          </div>

          <!-- 2. Simple Sensitivity Card -->
          <div class="card">
            <div class="card-hdr" style="margin-bottom:4px;">
              <h2 class="sec-title">Whistle Sensitivity</h2>
              <div style="display:flex;align-items:center;gap:8px;">
                <span class="val-pill" id="sVal">0.65</span>
                <button type="button" class="mini-btn" style="padding:2px 7px;font-size:11px;" onclick="resetCalibration()">Reset</button>
              </div>
            </div>
            <input type="range" id="sensitivity" min="0.05" max="0.95" step="0.01" value="0.65" oninput="onLiveCalibrationInput()" />
            <div class="range-ends"><span>Strict</span><span>Sensitive</span></div>

            <button type="button" class="btn-secondary btn-rerender" id="rerenderBtn" onclick="triggerEvaluation(true)">
              Re-render Video
            </button>
          </div>

          <!-- 3. Progressive Disclosure: Advanced Controls (Closed by default) -->
          <details class="drawer-card">
            <summary>Advanced Controls</summary>
            <div class="drawer-body">
              <label>Charge &harr; Block <span class="val-pill" id="bVal">0.00</span></label>
              <input type="range" id="cbBias" min="-0.50" max="0.50" step="0.01" value="0.00" oninput="onLiveCalibrationInput()" />

              <label>Temperature <span class="val-pill" id="tVal">0.00</span></label>
              <input type="range" id="tempOvr" min="0.00" max="2.50" step="0.05" value="0.00" oninput="onLiveCalibrationInput()" />

              <div class="row2" style="margin-top:6px;">
                <div>
                  <label>Trim Start (s)</label>
                  <input type="number" id="startSec" value="0" min="0" step="0.25" />
                </div>
                <div>
                  <label>Trim End (s)</label>
                  <input type="number" id="endSec" value="0" min="0" step="0.25" />
                </div>
              </div>
              <div class="trim-helpers">
                <button type="button" class="mini-btn" onclick="setTrimFromPlayer('start')">Set Start</button>
                <button type="button" class="mini-btn" onclick="setTrimFromPlayer('end')">Set End</button>
                <button type="button" class="mini-btn" onclick="resetTrim()">Full</button>
              </div>

              <label>Model</label>
              <select id="ckptSelect"><option value="auto">Auto (Best)</option></select>

              <div class="row2">
                <div>
                  <label>Profile</label>
                  <select id="profile">
                    <option value="auto" selected>Auto</option>
                    <option value="local-lite">Fast (112px)</option>
                    <option value="colab-t4">High-Res (224px)</option>
                  </select>
                </div>
                <div>
                  <label>Detector</label>
                  <select id="detector">
                    <option value="basketball_yolo11s" selected>Basketball YOLO</option>
                    <option value="yolo11n">YOLO Lite</option>
                  </select>
                </div>
              </div>

              <div class="row2">
                <div>
                  <label>Box Scale <span class="val-pill" id="bbVal">1.00x</span></label>
                  <input type="range" id="ballBoxScale" min="0.70" max="1.40" step="0.05" value="1.00"
                         oninput="document.getElementById('bbVal').innerText=Number(this.value).toFixed(2)+'x'" />
                </div>
                <div>
                  <label>Video Speed</label>
                  <select id="playSpeed">
                    <option value="1.0" selected>1.0x Normal</option>
                    <option value="0.5">0.5x Slow-Mo</option>
                  </select>
                </div>
              </div>

              <div class="toggle-pills">
                <label class="tpill"><input type="checkbox" id="ballBoxOn" checked /> Ball Box</label>
                <label class="tpill"><input type="checkbox" id="spotOn" checked /> Spotlight</label>
                <label class="tpill"><input type="checkbox" id="hudOn" checked /> Scoreboard</label>
              </div>
            </div>
          </details>
        </form>

        <!-- 4. Compact Correct Call & Save -->
        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">Correct Call</h2>
          </div>
          <div class="row2" style="margin-bottom:8px;">
            <button type="button" class="pin-btn-foul" onclick="pinFoulAtPlayhead()">Mark Foul [F]</button>
            <button type="button" class="pin-btn-nofoul" onclick="pinNoFoulAtPlayhead()">Mark Clean [C]</button>
          </div>
          <div class="pin-chips-wrap" id="pinChipsCard" style="margin-bottom:8px;display:none;"></div>
          <label class="tpill" id="autoNegWhistleRow" style="display:none;margin-bottom:8px;font-size:11.5px;border-color:rgba(245,158,11,0.45);color:#FDE68A;">
            <input type="checkbox" id="autoNegWhistleCb" checked />
            <span id="autoNegWhistleLbl">Mark old whistle as Clean</span>
          </label>
          <div class="row2">
            <select id="trueLabel" onchange="renderPinChips()">
              <option value="0">No Foul</option>
              <option value="1" selected>Defensive Foul</option>
              <option value="2">Offensive Foul</option>
            </select>
            <button type="button" class="btn-secondary" onclick="addClipToTuning()">Save to Dataset</button>
          </div>
          <div id="teachMsg" style="font-size:11.5px;color:var(--cyan);margin-top:6px;"></div>
        </div>
      </div>

      <!-- MAIN STAGE (RIGHT) -->
      <div>
        <!-- Compact Progress Stepper -->
        <div class="progress-card" id="progressCard">
          <div class="prog-top">
            <span id="progMsg">Analyzing play...</span>
            <span id="progElapsed" class="tabular" style="color:var(--cyan);">0.0s</span>
          </div>
          <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
          <div class="prog-steps">
            <div class="pstep" id="pstep1">Track</div>
            <div class="pstep" id="pstep2">Pose</div>
            <div class="pstep" id="pstep3">Model</div>
            <div class="pstep" id="pstep4">Video</div>
          </div>
        </div>

        <!-- Clean Verdict Card -->
        <div class="ruling-hero" id="rulingHero">
          <div class="hero-top-row">
            <div class="hero-title-group">
              <div class="hero-call" id="heroCall" style="color:#93C5FD;">Select a clip to analyze</div>
              <span class="grade-badge" id="reviewGradeBadge"></span>
              <span class="live-cal-tag" id="liveCalTag">Adjusted</span>
            </div>
            <div class="hero-summary-right">
              <span id="primaryProbLabel" style="display:none;"></span>
              <span class="hero-conf" id="heroConf"></span>
              <span id="primaryProbBanner" class="tabular" style="color:var(--muted);font-size:12.5px;"></span>
            </div>
          </div>

          <div class="prob-bars">
            <div class="pbar-row" id="pbarRow0">
              <div class="pbar-top"><span class="pbar-lbl">No Foul</span><span class="pbar-pct" id="pctNo">0%</span></div>
              <div class="pbar-track"><div class="pbar-fill" id="barNo" style="width:0%;background:var(--green);"></div></div>
            </div>
            <div class="pbar-row" id="pbarRow1">
              <div class="pbar-top"><span class="pbar-lbl">Defensive</span><span class="pbar-pct" id="pctDef">0%</span></div>
              <div class="pbar-track"><div class="pbar-fill" id="barDef" style="width:0%;background:var(--crimson);"></div></div>
            </div>
            <div class="pbar-row" id="pbarRow2">
              <div class="pbar-top"><span class="pbar-lbl">Offensive</span><span class="pbar-pct" id="pctOff">0%</span></div>
              <div class="pbar-track"><div class="pbar-fill" id="barOff" style="width:0%;background:var(--amber);"></div></div>
            </div>
          </div>

          <!-- Hidden legacy metadata targets preserved for backward compatibility -->
          <div style="display:none;">
            <span id="heroMeta"></span>
            <span id="winClassConf"></span>
            <div id="heroFooter"></div>
          </div>
        </div>

        <!-- Video Player + Simple Transport + Timeline -->
        <div class="player-card">
          <div class="player-hdr">
            <div class="player-time-info">
              <span id="bezelSeconds">0.00s</span>
              <span style="color:var(--dim);">&middot;</span>
              <span id="bezelFrameReadout">Frame 0</span>
              <span id="bezelTimecode" style="display:none;"></span>
              <span id="bezelFpsBadge" style="display:none;"></span>
              <span id="bezelTallyLed" style="display:none;"></span>
              <span id="bezelFeedTag" style="display:none;"></span>
            </div>

            <div class="player-hdr-right">
              <div class="view-modes">
                <button type="button" class="vm-btn active" id="vmHud" onclick="setViewMode('hud')">VAR Video</button>
                <button type="button" class="vm-btn" id="vmDual" onclick="setViewMode('dual')">Side-by-Side</button>
                <button type="button" class="vm-btn" id="vmSrc" onclick="setViewMode('src')">Original</button>
              </div>
              <a id="downloadLink" href="#" download style="display:none;text-decoration:none;" class="t-btn">Download</a>
            </div>
          </div>

          <div class="video-grid" id="videoGrid">
            <div class="vid-box" id="hudVidBox">
              <span class="vid-tag" id="hudVidTag" style="display:none;">VAR Overlay</span>
              <div class="empty-stage" id="emptyStage">
                Pick a recommended clip on the left, then click <b>Analyze Play</b> (or double-click any clip).
              </div>
              <video id="outVideo" controls playsinline preload="metadata" style="display:none;"></video>
            </div>
            <div class="vid-box" id="srcVidBox" style="display:none;">
              <span class="vid-tag">Original</span>
              <video id="srcVideo" controls playsinline preload="metadata" muted></video>
            </div>
          </div>

          <div class="transport-bar" id="transportBar">
            <div class="t-group">
              <button type="button" class="t-btn" onclick="stepFrames(-5)">-5f</button>
              <button type="button" class="t-btn" onclick="stepFrames(-1)">-1f</button>
              <button type="button" class="t-btn play-toggle" onclick="togglePlayPause()" id="playPauseBtn">&#9654; Play</button>
              <button type="button" class="t-btn" onclick="stepFrames(1)">+1f</button>
              <button type="button" class="t-btn" onclick="stepFrames(5)">+5f</button>
            </div>

            <div class="t-group">
              <button type="button" class="t-btn rate-btn" onclick="setPlaybackRate(0.25, this)">0.25x</button>
              <button type="button" class="t-btn rate-btn" onclick="setPlaybackRate(0.5, this)">0.5x</button>
              <button type="button" class="t-btn rate-btn active" onclick="setPlaybackRate(1.0, this)">1x</button>
            </div>

            <div class="t-group">
              <span id="timeReadout" style="display:none;"></span>
              <button type="button" class="t-btn whistle-btn" id="jumpWhistleBtn" onclick="jumpToWhistle()">
                Jump to Whistle
              </button>
              <div class="keys-help">
                <span class="keys-badge">? Keys</span>
                <div class="keys-popover">
                  Space: Play &middot; &larr;/&rarr;: &plusmn;1f &middot; Shift+&larr;/&rarr;: &plusmn;5f &middot; W: Whistle &middot; F/C: Mark
                </div>
              </div>
            </div>
          </div>

          <!-- Compact Camera Angle Pills -->
          <div class="cam-pills-row" id="camMatrixWrap">
            <span class="cam-row-lbl">Camera Angles</span>
            <div class="cam-matrix-grid" id="camMatrixGrid"></div>
          </div>

          <!-- Hidden middle HTML slider preserved in DOM for JS state sync -->
          <div id="frameScrubberBar">
            <span id="frameSliderReadout"></span>
            <input type="range" id="frameSlider" min="0" max="150" step="1" value="0" oninput="onFrameSliderScrub(this.value)" />
            <div id="pinChipsStage"></div>
          </div>

          <!-- Single Clean Canvas Timeline -->
          <div class="timeline-wrap" id="timelineWrap">
            <div class="tl-hdr">
              <span style="font-weight:600;color:var(--text-sec);">Contact &amp; Whistle Timeline</span>
              <div class="tl-legend">
                <span class="leg-item"><span class="leg-dot" style="background:#F59E0B;"></span>Contact</span>
                <span class="leg-item"><span class="leg-dot" style="background:#F43F5E;"></span>Whistle</span>
                <span class="leg-item"><span class="leg-dot" style="background:#38BDF8;"></span>Speed</span>
              </div>
            </div>
            <canvas id="timelineCanvas" width="920" height="82"></canvas>
          </div>
        </div>

        <!-- Quiet Collapsed Bottom Drawer: Session History & Technical JSON -->
        <details class="drawer-card" style="margin-top:12px;">
          <summary>Session History &amp; Technical JSON</summary>
          <div class="drawer-body">
            <div id="historyCard" style="display:none;margin-bottom:12px;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <span style="font-size:12px;font-weight:600;color:var(--text-sec);">Recent Plays</span>
                <span class="badge-mini" id="historyCount">0</span>
              </div>
              <div class="pin-chips-wrap" id="historyChips"></div>
            </div>

            <div class="kpi-grid">
              <div class="kpi-tile">
                <div class="kpi-lbl">Whistle</div>
                <div class="kpi-val" id="kpiWhistle">--</div>
                <div class="kpi-sub" id="kpiWhistleSub">Frame --</div>
              </div>
              <div class="kpi-tile">
                <div class="kpi-lbl">Contact</div>
                <div class="kpi-val" id="kpiContact">--</div>
                <div class="kpi-sub" id="kpiBodies">--</div>
              </div>
              <div class="kpi-tile">
                <div class="kpi-lbl">Ball Lock</div>
                <div class="kpi-val" id="kpiLock">--</div>
                <div class="kpi-sub" id="kpiBoxSide">--</div>
              </div>
              <div class="kpi-tile">
                <div class="kpi-lbl">Latency</div>
                <div class="kpi-val" id="kpiLatency">--</div>
                <div class="kpi-sub" id="kpiWindows">--</div>
              </div>
            </div>

            <div id="telemDrawer" style="display:none;">
              <pre class="code-box" id="jsonOut"></pre>
            </div>
          </div>
        </details>
      </div>
    </div>
  </section>

  <!-- ================= TAB 2: FINE-TUNE MODEL ================= -->
  <section id="tab-tune" class="tab-pane">
    <div class="studio-grid">
      <div>
        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">Dataset</h2>
            <button type="button" class="mini-btn" style="padding:3px 9px;" onclick="refreshStatus()">Refresh</button>
          </div>

          <div class="stat-boxes">
            <div class="stat-box">
              <div class="stat-k">Base Clips</div>
              <div class="stat-v" id="cntRealBase" style="color:var(--cyan);">0</div>
            </div>
            <div class="stat-box">
              <div class="stat-k">Saved Overrides</div>
              <div class="stat-v" id="cntUserTubes" style="color:var(--amber);">0</div>
            </div>
          </div>

          <div class="row3" style="text-align:center;">
            <div class="stat-box" style="padding:7px;">
              <div class="stat-k">No Foul</div>
              <div id="cntNo" class="tabular" style="font-size:16px;font-weight:700;color:var(--green);">0</div>
            </div>
            <div class="stat-box" style="padding:7px;">
              <div class="stat-k">Defensive</div>
              <div id="cntDef" class="tabular" style="font-size:16px;font-weight:700;color:var(--crimson);">0</div>
            </div>
            <div class="stat-box" style="padding:7px;">
              <div class="stat-k">Offensive</div>
              <div id="cntOff" class="tabular" style="font-size:16px;font-weight:700;color:var(--amber);">0</div>
            </div>
          </div>

          <div class="dist-bar">
            <div id="distNo" style="width:33.3%;background:var(--green);"></div>
            <div id="distDef" style="width:33.3%;background:var(--crimson);"></div>
            <div id="distOff" style="width:33.4%;background:var(--amber);"></div>
          </div>

          <div style="font-size:12px;color:var(--muted);margin-bottom:10px;">
            Total: <b id="cntTotal" style="color:#FFF;">0</b> tubes (<span id="cntUniquePlays">0</span> plays)
          </div>

          <div class="pin-chips-wrap" id="pinChipsTuneLab" style="margin-bottom:10px;display:none;"></div>

          <div class="row2" style="align-items:center;">
            <select id="baseTargetClips">
              <option value="240">240 NBA Clips</option>
              <option value="360" selected>360 NBA Clips</option>
              <option value="600">600 NBA Clips</option>
            </select>
            <button type="button" class="btn-secondary" id="buildBaseBtn" onclick="buildBaseDataset()">Expand Dataset</button>
          </div>
          <div id="baseBuildStatus" style="display:none;font-size:11.5px;color:var(--cyan);margin-top:6px;"></div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">Train Model</h2>
          </div>

          <div class="row2">
            <div><label>Epochs</label><input type="number" id="tuneEpochs" value="14" min="1" max="50" /></div>
            <div><label>Save Name</label><input type="text" id="tuneSaveName" value="tuned_ai_ref.pt" /></div>
          </div>

          <div style="margin-top:12px;">
            <button type="button" class="btn-primary" id="tuneBtn" onclick="startModelTuning()">
              <span>Train Model</span>
            </button>
          </div>

          <details class="drawer-card" style="margin-top:12px;padding:9px 12px;background:var(--surface);">
            <summary style="font-size:12px;">Advanced Training Options</summary>
            <div class="drawer-body">
              <label>Initialization</label>
              <select id="tuneInit">
                <option value="warm" selected>Warm-Start from Current Model</option>
                <option value="fresh">Fresh Pretrained Backbone</option>
              </select>

              <div class="row2">
                <div>
                  <label>Backbone</label>
                  <select id="tuneArch">
                    <option value="swin3d_s" selected>Swin3D-S</option>
                    <option value="r2plus1d_18">R(2+1)D-18</option>
                  </select>
                </div>
                <div>
                  <label>Mode</label>
                  <select id="tuneMode">
                    <option value="frozen_cached" selected>Fast Head (~5s)</option>
                    <option value="partial_finetune">Partial 3D</option>
                    <option value="full_finetune">Full 3D</option>
                  </select>
                </div>
              </div>

              <div class="row3">
                <div><label>LR</label><input type="number" id="tuneLr" value="0.00028" step="0.00002" /></div>
                <div><label>Gamma</label><input type="number" id="tuneGamma" value="1.35" min="0.5" max="3.5" step="0.05" /></div>
                <div><label>Dropout</label><input type="number" id="tuneDropout" value="0.40" min="0.05" max="0.65" step="0.05" /></div>
              </div>

              <button type="button" class="mini-btn" style="width:100%;margin-top:10px;" onclick="seedDemoTubes()">Seed 24 Synthetic Tubes</button>
            </div>
          </details>
        </div>
      </div>

      <!-- RIGHT TRAINING RESULTS -->
      <div>
        <div class="card">
          <div class="card-hdr">
            <h2 class="sec-title">Training Progress</h2>
            <span class="badge-mini" id="tuneEpochBadge">Idle</span>
          </div>
          <div id="tuneStatus" style="font-size:12.5px;color:var(--text-sec);padding:9px 12px;border-radius:8px;background:var(--surface);border:1px solid var(--border);">
            Ready to train. Saved models load automatically into Play Review.
          </div>
          <div class="prog-track" style="margin-top:9px;"><div class="prog-fill" id="tuneProgFill" style="width:0%;"></div></div>

          <div class="val-metrics-grid">
            <div class="kpi-tile">
              <div class="kpi-lbl">Accuracy</div>
              <div class="kpi-val" id="tuneMetricAcc" style="color:var(--green);">--</div>
            </div>
            <div class="kpi-tile">
              <div class="kpi-lbl">Macro F1</div>
              <div class="kpi-val" id="tuneMetricF1" style="color:var(--cyan);">--</div>
            </div>
            <div class="kpi-tile">
              <div class="kpi-lbl">Balanced Acc</div>
              <div class="kpi-val" id="tuneMetricBal" style="color:#C084FC;">--</div>
            </div>
            <div class="kpi-tile">
              <div class="kpi-lbl">Temp T*</div>
              <div class="kpi-val" id="tuneMetricTemp" style="color:var(--amber);">1.00</div>
            </div>
          </div>

          <div class="charts-row">
            <div class="chart-box">
              <div class="chart-title">Loss</div>
              <canvas id="lossCanvas" class="train-canvas" width="440" height="160"></canvas>
            </div>
            <div class="chart-box">
              <div class="chart-title">Validation F1 &amp; Accuracy</div>
              <canvas id="f1Canvas" class="train-canvas" width="440" height="160"></canvas>
            </div>
          </div>

          <div class="row2" style="margin-top:12px;align-items:start;">
            <div class="chart-box">
              <div class="chart-title">Confusion Matrix</div>
              <div id="cmContainer" style="font-size:12px;color:var(--muted);padding:14px 4px;text-align:center;">
                Appears after epoch 1
              </div>
            </div>
            <div class="chart-box">
              <div class="chart-title">Saved Models</div>
              <div class="ckpt-list" id="ckptTable"></div>
            </div>
          </div>

          <details class="drawer-card" id="tuneJsonDrawer" style="display:none;margin-top:12px;background:var(--surface);">
            <summary style="font-size:12px;">Raw Training JSON</summary>
            <pre class="code-box" id="tuneJson"></pre>
          </details>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const CLASS_COLORS = { 0: '#22C55E', 1: '#F43F5E', 2: '#F59E0B' };
const CLASS_CALLS = {
  0: 'No Foul',
  1: 'Defensive Foul',
  2: 'Offensive Foul'
};
const CLASS_SHORT_CALLS = {
  0: 'No Foul',
  1: 'Defensive Foul',
  2: 'Offensive Foul'
};

let currentSource = { mode: null, file: null, clipId: null, sampleKey: null, label: '', localObjectUrl: null };
let allSamplesCache = [];
let activeClipFilter = 'all';
let currentRuling = null;
let currentCameraViews = [];
let renderedSettingsSig = '';
let currentViewMode = 'hud';
let sessionHistory = [];
let syncingVideos = false;
let pinnedFoulFrame = null;
let pinnedNoFoulFrame = null;
let isSliderScrubbing = false;
let playbackRafId = null;

function padDigits(num, width) {
  const n = Math.max(0, Math.round(Number(num) || 0));
  return String(n).padStart(width, '0');
}

function formatSmpteTimecode(srcFrame, fps) {
  const effFps = Math.max(1.0, Number(fps) || 30.0);
  const fpsInt = Math.max(1, Math.round(effFps));
  const safeFrame = Math.max(0, Math.round(Number(srcFrame) || 0));
  const totalSec = safeFrame / effFps;
  const wholeSec = Math.floor(totalSec + 1e-6);
  const hrs = Math.floor(wholeSec / 3600);
  const mins = Math.floor((wholeSec % 3600) / 60);
  const secs = wholeSec % 60;
  const subFrame = Math.min(fpsInt - 1, Math.floor(Math.max(0, totalSec - wholeSec) * effFps + 1e-4));
  return {
    tc: `TC ${padDigits(hrs, 2)}:${padDigits(mins, 2)}:${padDigits(secs, 2)}:${padDigits(subFrame, 2)}`,
    secStr: `${totalSec.toFixed(2)}s`
  };
}

function switchTab(name) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  document.getElementById(name === 'review' ? 'tabBtnReview' : 'tabBtnTune').classList.add('active');
  if (name === 'tune') {
    renderPinChips();
    refreshStatus();
  } else {
    setTimeout(drawTimeline, 30);
  }
}

function updateActiveClipBar(label, metaText) {
  const bar = document.getElementById('activeClipBar');
  document.getElementById('activeClipName').innerText = label;
  document.getElementById('activeClipMeta').innerText = metaText || '';
  bar.classList.add('show');
}

function resetPinnedFrames() {
  pinnedFoulFrame = null;
  pinnedNoFoulFrame = null;
  renderPinChips();
}

function previewSourceUrl(url) {
  const srcVid = document.getElementById('srcVideo');
  srcVid.src = url;
  srcVid.onloadedmetadata = () => {
    const durBadge = document.getElementById('clipDurBadge');
    if (isFinite(srcVid.duration) && srcVid.duration > 0) {
      durBadge.innerText = `${srcVid.duration.toFixed(1)}s`;
      durBadge.style.display = 'inline-block';
    }
    syncFrameSliderBounds();
    updateTransportReadout();
    drawTimeline();
  };
  if (!currentRuling) {
    setViewMode('src');
    document.getElementById('jumpWhistleBtn').innerText = 'Jump to Whistle';
    renderCameraMatrix();
    drawTimeline();
  }
}

/* Drag & drop + File input */
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('videoFile');
['dragenter', 'dragover'].forEach(ev => dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.add('dragover'); }));
['dragleave', 'drop'].forEach(ev => dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.remove('dragover'); }));
dropZone.addEventListener('drop', e => {
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    onFileSelected(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) onFileSelected(fileInput.files[0]);
});

function onFileSelected(file) {
  if (currentSource.localObjectUrl) URL.revokeObjectURL(currentSource.localObjectUrl);
  const objUrl = URL.createObjectURL(file);
  currentRuling = null;
  currentCameraViews = [];
  resetPinnedFrames();
  currentSource = {
    mode: 'upload',
    file: file,
    clipId: null,
    sampleKey: null,
    label: file.name,
    localObjectUrl: objUrl
  };
  document.querySelectorAll('#sampleChips .clip-card').forEach(c => c.classList.remove('selected'));
  const mb = (file.size / (1024 * 1024)).toFixed(1) + ' MB';
  updateActiveClipBar(file.name, mb);
  previewSourceUrl(objUrl);
}

function selectSampleClip(sample, chipEl) {
  fileInput.value = '';
  currentRuling = null;
  currentCameraViews = [];
  resetPinnedFrames();
  const displayTitle = sample.title || sample.label || sample.filename;
  currentSource = {
    mode: 'sample',
    file: null,
    clipId: null,
    sampleKey: sample.key,
    label: displayTitle,
    localObjectUrl: null
  };
  document.querySelectorAll('#sampleChips .clip-card').forEach(c => c.classList.remove('selected'));
  if (chipEl) chipEl.classList.add('selected');
  document.getElementById('activeClipBar').classList.remove('show');
  previewSourceUrl(sample.url);
}

function setClipFilter(filterVal, btnEl) {
  activeClipFilter = String(filterVal);
  document.querySelectorAll('#clipFilterBar .flt-btn').forEach(b => b.classList.remove('active'));
  if (btnEl) btnEl.classList.add('active');
  renderSampleClipsList();
}

function renderSampleClipsList() {
  const sampleWrap = document.getElementById('sampleChips');
  if (!sampleWrap) return;

  const counts = { all: allSamplesCache.length, '0': 0, '1': 0, '2': 0 };
  allSamplesCache.forEach(sp => {
    if (sp.class_id === 0 || sp.class_id === 1 || sp.class_id === 2) {
      counts[String(sp.class_id)] += 1;
    }
  });
  const fltLabels = { all: 'All', '0': 'No Foul', '1': 'Def Foul', '2': 'Off Foul' };
  document.querySelectorAll('#clipFilterBar .flt-btn').forEach(b => {
    const f = b.dataset.filter || 'all';
    const c = counts[f] ?? 0;
    b.innerText = c > 0 ? `${fltLabels[f]} (${c})` : fltLabels[f];
  });

  const filtered = activeClipFilter === 'all'
    ? allSamplesCache
    : allSamplesCache.filter(sp => String(sp.class_id) === activeClipFilter);

  if (!filtered.length) {
    sampleWrap.innerHTML = '<span style="font-size:12px;color:var(--muted);padding:6px;">No clips in this filter.</span>';
    return;
  }

  sampleWrap.innerHTML = '';
  filtered.forEach(sp => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'clip-card' + (currentSource.sampleKey === sp.key ? ' selected' : '');
    btn.dataset.sampleKey = sp.key;
    const title = sp.title || sp.label || sp.filename;
    const cTag = sp.class_tag || 'Demo';
    const cCls = (sp.class_id === 0 || sp.class_id === 1 || sp.class_id === 2) ? `ctag-${sp.class_id}` : 'ctag-demo';
    const sTag = (sp.source_tag && sp.source_tag !== 'Demo') ? `<span class="stag">${sp.source_tag}</span>` : '';
    btn.innerHTML =
      `<span class="clip-card-title">${title}</span>` +
      `<span class="clip-card-tags">${sTag}<span class="ctag ${cCls}">${cTag}</span></span>`;
    const resTag = (sp.resolution && sp.resolution !== 'unknown') ? `${sp.resolution} · ` : '';
    btn.title = `${title} (${resTag}${sp.filename}) — Click to preview, double-click to analyze`;
    btn.onclick = () => selectSampleClip(sp, btn);
    btn.ondblclick = () => {
      selectSampleClip(sp, btn);
      triggerEvaluation(false);
    };
    sampleWrap.appendChild(btn);
  });
}

async function fetchNbaDemoClip() {
  const btn = document.getElementById('fetchDemoBtn');
  btn.disabled = true; btn.innerText = 'Fetching...';
  try {
    const r = await fetch('/api/fetch_demo_clip', { method: 'POST' });
    const d = await r.json();
    await refreshStatus();
    if (d.sample) {
      const chip = document.querySelector(`[data-sample-key="${d.sample.key}"]`);
      selectSampleClip(d.sample, chip);
    }
  } catch (e) {}
  btn.disabled = false; btn.innerText = '+ Fetch Clip';
}

function getActivePlayer() {
  const outVid = document.getElementById('outVideo');
  const srcVid = document.getElementById('srcVideo');
  return (currentViewMode === 'src' || outVid.style.display === 'none') ? srcVid : outVid;
}

function getClipFrameContext() {
  const outVid = document.getElementById('outVideo');
  const srcVid = document.getElementById('srcVideo');
  if (currentRuling) {
    const fps = Math.max(1.0, Number(currentRuling.fps || 30.0));
    const tl = currentRuling.timeline || {};
    const startFrame = (typeof tl.start_source_frame === 'number')
      ? tl.start_source_frame
      : Math.max(0, Math.round(Number(document.getElementById('startSec').value || 0) * fps));
    const totalF = Math.max(startFrame + 1, Number(currentRuling.total_frames || Math.round((srcVid.duration || 5.0) * fps)));
    const endFrame = (typeof tl.end_source_frame === 'number') ? Math.max(startFrame + 1, tl.end_source_frame) : totalF;
    const isHud = (getActivePlayer() === outVid);
    const spd = isHud ? Number(tl.playback_speed || 1.0) : 1.0;
    return { fps, startFrame, endFrame, totalFrames: totalF, playbackSpeed: spd, isHudActive: isHud };
  }
  const fps = 30.0;
  const dur = (isFinite(srcVid.duration) && srcVid.duration > 0) ? srcVid.duration : 0.0;
  const totalF = Math.max(1, Math.round(Math.max(0.04, dur) * fps));
  return { fps, startFrame: 0, endFrame: totalF, totalFrames: totalF, playbackSpeed: 1.0, isHudActive: false };
}

function getCurrentSourceFrame() {
  const v = getActivePlayer();
  const ctx = getClipFrameContext();
  if (!v || !isFinite(v.currentTime)) return ctx.startFrame;
  if (ctx.isHudActive) {
    const f = Math.round(ctx.startFrame + v.currentTime * ctx.fps * ctx.playbackSpeed);
    return Math.max(ctx.startFrame, Math.min(ctx.endFrame - 1, f));
  }
  const f = Math.round(v.currentTime * ctx.fps);
  return Math.max(0, Math.min(ctx.totalFrames - 1, f));
}

function sourceFrameToRenderedTime(srcFrame) {
  const ctx = getClipFrameContext();
  if (ctx.isHudActive) {
    return Math.max(0, (srcFrame - ctx.startFrame) / (ctx.fps * ctx.playbackSpeed));
  }
  return Math.max(0, srcFrame / ctx.fps);
}

function sourceFrameToHudTimelineSec(srcFrame) {
  if (!currentRuling) return 0;
  const fps = Math.max(1.0, Number(currentRuling.fps || 30.0));
  const tl = currentRuling.timeline || {};
  const startF = (typeof tl.start_source_frame === 'number') ? tl.start_source_frame : 0;
  const spd = Math.max(0.1, Number(tl.playback_speed || 1.0));
  return Math.max(0, (srcFrame - startF) / (fps * spd));
}

function updateBezelTelemetry() {
  const ctx = getClipFrameContext();
  const hasMedia = Boolean(currentSource.mode || currentRuling);
  const curF = hasMedia ? getCurrentSourceFrame() : 0;
  const maxF = hasMedia ? Math.max(0, (ctx.isHudActive ? ctx.endFrame : ctx.totalFrames) - 1) : 0;
  const smpte = formatSmpteTimecode(curF, ctx.fps);

  document.getElementById('bezelTimecode').innerText = smpte.tc;
  document.getElementById('bezelSeconds').innerText = smpte.secStr;
  document.getElementById('bezelFrameReadout').innerText = `Frame ${curF}`;
  document.getElementById('bezelFpsBadge').innerText = `${ctx.fps.toFixed(1)} fps`;

  if (currentCameraViews.length) {
    let bestIdx = -1;
    let bestDist = Infinity;
    currentCameraViews.forEach((cv, idx) => {
      const d = Math.abs(cv.center_frame - curF);
      if (d <= 12 && d < bestDist) {
        bestDist = d;
        bestIdx = idx;
      }
    });
    document.querySelectorAll('#camMatrixGrid .cam-pill').forEach((el, idx) => {
      el.classList.toggle('active-cue', idx === bestIdx);
    });
  }
}

function syncFrameSliderBounds() {
  const slider = document.getElementById('frameSlider');
  if (!slider) return;
  const ctx = getClipFrameContext();
  const lo = ctx.isHudActive ? ctx.startFrame : 0;
  const hi = Math.max(lo, (ctx.isHudActive ? ctx.endFrame : ctx.totalFrames) - 1);
  slider.min = String(lo);
  slider.max = String(hi);
  const curF = getCurrentSourceFrame();
  if (!isSliderScrubbing) slider.value = String(Math.max(lo, Math.min(hi, curF)));
  document.getElementById('frameSliderReadout').innerText =
    `FRM ${padDigits(curF, 4)} / ${padDigits(hi, 4)} (${(curF / ctx.fps).toFixed(2)}s)`;
  if (currentSource.mode || currentRuling) {
    document.getElementById('frameScrubberBar').style.display = 'block';
  }
  updateBezelTelemetry();
}

function seekToSourceFrame(srcFrame) {
  const v = getActivePlayer();
  if (!v || (!currentSource.mode && !currentRuling)) return;
  v.pause();
  const ctx = getClipFrameContext();
  const clamped = Math.max(0, Math.min(ctx.totalFrames - 1, Math.round(Number(srcFrame))));
  const targetT = sourceFrameToRenderedTime(clamped);
  try {
    v.currentTime = Math.max(0, Math.min(isFinite(v.duration) ? v.duration : 9999, targetT));
  } catch (e) {}
  if (currentViewMode === 'src' && currentRuling) {
    const hudT = sourceFrameToHudTimelineSec(clamped);
    try {
      outVidEl.currentTime = Math.max(0, Math.min(isFinite(outVidEl.duration) ? outVidEl.duration : 9999, hudT));
    } catch (e) {}
  } else {
    syncCompanionTime(0.01);
  }
  updateTransportReadout();
  drawTimeline();
}

function onFrameSliderScrub(val) {
  isSliderScrubbing = true;
  seekToSourceFrame(Number(val));
  isSliderScrubbing = false;
  syncFrameSliderBounds();
}

function pinFoulAtPlayhead() {
  if (!currentSource.mode && !currentRuling) return;
  pinnedFoulFrame = getCurrentSourceFrame();
  const lblSel = document.getElementById('trueLabel');
  if (lblSel && lblSel.value === '0') {
    const sug = (currentRuling && (currentRuling.predicted_class_id === 1 || currentRuling.predicted_class_id === 2))
      ? String(currentRuling.predicted_class_id)
      : '1';
    lblSel.value = sug;
  }
  renderPinChips();
  drawTimeline();
}

function pinNoFoulAtPlayhead() {
  if (!currentSource.mode && !currentRuling) return;
  pinnedNoFoulFrame = getCurrentSourceFrame();
  renderPinChips();
  drawTimeline();
}

function clearPinnedFrame(kind) {
  if (kind === 'foul') pinnedFoulFrame = null;
  if (kind === 'nofoul') pinnedNoFoulFrame = null;
  renderPinChips();
  drawTimeline();
}

function renderPinChips() {
  const ctx = getClipFrameContext();
  const chips = [];
  if (pinnedFoulFrame !== null) {
    const sec = (pinnedFoulFrame / ctx.fps).toFixed(2);
    chips.push(
      `<span class="pin-chip pin-chip-foul">Foul @ ${sec}s (f${pinnedFoulFrame})` +
      `<button type="button" class="pin-act" title="Jump" onclick="seekToSourceFrame(${pinnedFoulFrame})">&#8617;</button>` +
      `<button type="button" class="pin-act" title="Clear" onclick="clearPinnedFrame('foul')">&times;</button></span>`
    );
  }
  if (pinnedNoFoulFrame !== null) {
    const sec = (pinnedNoFoulFrame / ctx.fps).toFixed(2);
    chips.push(
      `<span class="pin-chip pin-chip-nofoul">Clean @ ${sec}s (f${pinnedNoFoulFrame})` +
      `<button type="button" class="pin-act" title="Jump" onclick="seekToSourceFrame(${pinnedNoFoulFrame})">&#8617;</button>` +
      `<button type="button" class="pin-act" title="Clear" onclick="clearPinnedFrame('nofoul')">&times;</button></span>`
    );
  }
  const htmlStage = chips.join('');
  const cardEl = document.getElementById('pinChipsCard');
  const stageEl = document.getElementById('pinChipsStage');
  const tuneEl = document.getElementById('pinChipsTuneLab');
  if (cardEl) {
    cardEl.innerHTML = htmlStage;
    cardEl.style.display = chips.length ? 'flex' : 'none';
  }
  if (stageEl) stageEl.innerHTML = htmlStage;
  if (tuneEl) {
    tuneEl.innerHTML = htmlStage;
    tuneEl.style.display = chips.length ? 'flex' : 'none';
  }

  const autoRow = document.getElementById('autoNegWhistleRow');
  const clsVal = Number((document.getElementById('trueLabel') || {}).value || 1);
  if (
    autoRow &&
    (clsVal === 1 || clsVal === 2) &&
    pinnedFoulFrame !== null &&
    pinnedNoFoulFrame === null &&
    currentRuling &&
    typeof currentRuling.whistle_frame_idx === 'number' &&
    Math.abs(pinnedFoulFrame - currentRuling.whistle_frame_idx) >= 10
  ) {
    const oldF = currentRuling.whistle_frame_idx;
    const oldS = (oldF / ctx.fps).toFixed(2);
    document.getElementById('autoNegWhistleLbl').innerText = `Also mark ${oldS}s as Clean`;
    autoRow.style.display = 'flex';
  } else if (autoRow) {
    autoRow.style.display = 'none';
  }
}

function setTrimFromPlayer(which) {
  const v = getActivePlayer();
  if (!v || !isFinite(v.currentTime)) return;
  const ctx = getClipFrameContext();
  const srcT = Math.max(0, Number((getCurrentSourceFrame() / ctx.fps).toFixed(2)));
  document.getElementById(which === 'start' ? 'startSec' : 'endSec').value = srcT;
}
function resetTrim() {
  document.getElementById('startSec').value = 0;
  document.getElementById('endSec').value = 0;
}

function setViewMode(mode) {
  currentViewMode = mode;
  ['Hud', 'Dual', 'Src'].forEach(m => document.getElementById('vm' + m).classList.remove('active'));
  const grid = document.getElementById('videoGrid');
  const hudBox = document.getElementById('hudVidBox');
  const srcBox = document.getElementById('srcVidBox');
  grid.classList.remove('dual');

  if (mode === 'hud') {
    document.getElementById('vmHud').classList.add('active');
    hudBox.style.display = 'flex'; srcBox.style.display = 'none';
    srcVidEl.pause();
  } else if (mode === 'dual') {
    document.getElementById('vmDual').classList.add('active');
    grid.classList.add('dual');
    hudBox.style.display = 'flex'; srcBox.style.display = 'flex';
    syncCompanionTime(0.03);
    if (!outVidEl.paused) srcVidEl.play().catch(() => {});
  } else {
    document.getElementById('vmSrc').classList.add('active');
    hudBox.style.display = 'none'; srcBox.style.display = 'flex';
    outVidEl.pause();
    syncSourceFromHud();
  }
  syncFrameSliderBounds();
  updatePlayPauseButtonState();
  drawTimeline();
}

/* Synchronize play/pause/seek + 60fps broadcast timecode loop */
const outVidEl = document.getElementById('outVideo');
const srcVidEl = document.getElementById('srcVideo');

function getRenderedTrimOffsetSec() {
  if (currentRuling && currentRuling.timeline && typeof currentRuling.timeline.start_source_frame === 'number') {
    const fps = Math.max(1.0, Number(currentRuling.fps || 30.0));
    return currentRuling.timeline.start_source_frame / fps;
  }
  return Number(document.getElementById('startSec').value || 0);
}

function syncSourceFromHud() {
  if (syncingVideos || !currentRuling || !isFinite(outVidEl.currentTime)) return;
  syncingVideos = true;
  const startOff = getRenderedTrimOffsetSec();
  const spd = (currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0;
  const targetSrcT = Math.max(0, startOff + outVidEl.currentTime * spd);
  if (Math.abs((srcVidEl.currentTime || 0) - targetSrcT) > 0.03) {
    try { srcVidEl.currentTime = targetSrcT; } catch (e) {}
  }
  syncingVideos = false;
}

function syncCompanionTime(tolSec) {
  if (currentViewMode !== 'dual' || syncingVideos || !currentRuling) return;
  const tol = (typeof tolSec === 'number') ? tolSec : 0.06;
  syncingVideos = true;
  const startOff = getRenderedTrimOffsetSec();
  const spd = (currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0;
  const targetSrcT = Math.max(0, startOff + outVidEl.currentTime * spd);
  if (Math.abs((srcVidEl.currentTime || 0) - targetSrcT) > tol) {
    try { srcVidEl.currentTime = targetSrcT; } catch (e) {}
  }
  syncingVideos = false;
}

function updatePlayPauseButtonState() {
  const v = getActivePlayer();
  const btn = document.getElementById('playPauseBtn');
  if (!btn) return;
  const playing = Boolean(v && !v.paused && !v.ended && v.readyState >= 2);
  btn.classList.toggle('playing', playing);
  btn.innerHTML = playing ? '&#10074;&#10074; Pause' : '&#9654; Play';
}

function startPlaybackTelemetryLoop() {
  if (playbackRafId !== null) return;
  const tick = () => {
    const v = getActivePlayer();
    updateTransportReadout();
    drawTimeline();
    updatePlayPauseButtonState();
    if (v && !v.paused && !v.ended) {
      playbackRafId = requestAnimationFrame(tick);
    } else {
      playbackRafId = null;
    }
  };
  playbackRafId = requestAnimationFrame(tick);
}

outVidEl.addEventListener('play', () => {
  if (currentViewMode === 'dual') { syncCompanionTime(0.04); srcVidEl.play().catch(() => {}); }
  updatePlayPauseButtonState();
  startPlaybackTelemetryLoop();
});
outVidEl.addEventListener('pause', () => {
  if (currentViewMode === 'dual') srcVidEl.pause();
  updatePlayPauseButtonState();
  updateTransportReadout();
  drawTimeline();
});
outVidEl.addEventListener('ended', () => updatePlayPauseButtonState());
outVidEl.addEventListener('seeking', () => { syncCompanionTime(0.02); updateTransportReadout(); drawTimeline(); });
outVidEl.addEventListener('timeupdate', () => {
  if (currentViewMode === 'dual' && !outVidEl.paused) syncCompanionTime(0.14);
  updateTransportReadout();
  drawTimeline();
});

srcVidEl.addEventListener('play', () => {
  updatePlayPauseButtonState();
  if (getActivePlayer() === srcVidEl) startPlaybackTelemetryLoop();
});
srcVidEl.addEventListener('pause', () => {
  updatePlayPauseButtonState();
  if (getActivePlayer() === srcVidEl) { updateTransportReadout(); drawTimeline(); }
});
srcVidEl.addEventListener('ended', () => updatePlayPauseButtonState());
srcVidEl.addEventListener('seeking', () => {
  if (currentViewMode === 'src' && !syncingVideos && currentRuling && isFinite(srcVidEl.currentTime)) {
    syncingVideos = true;
    const startOff = getRenderedTrimOffsetSec();
    const spd = Math.max(0.1, (currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0);
    const targetHudT = Math.max(0, (srcVidEl.currentTime - startOff) / spd);
    try { outVidEl.currentTime = Math.min(isFinite(outVidEl.duration) ? outVidEl.duration : 9999, targetHudT); } catch (e) {}
    syncingVideos = false;
  }
  if (getActivePlayer() === srcVidEl) { updateTransportReadout(); drawTimeline(); }
});
srcVidEl.addEventListener('timeupdate', () => {
  if (getActivePlayer() === srcVidEl) {
    updateTransportReadout();
    drawTimeline();
  }
});

function updateTransportReadout() {
  const v = getActivePlayer();
  syncFrameSliderBounds();
  if (!v || !isFinite(v.duration)) return;
  const approxFrame = getCurrentSourceFrame();
  const tr = document.getElementById('timeReadout');
  if (tr) tr.innerText = `${v.currentTime.toFixed(2)}s / ${v.duration.toFixed(2)}s (f=${approxFrame})`;
}

function togglePlayPause() {
  const v = getActivePlayer();
  if (!v || (!currentSource.mode && !currentRuling)) return;
  if (v.paused) v.play().catch(() => {});
  else v.pause();
}

function stepFrames(deltaFrames) {
  if (!currentSource.mode && !currentRuling) return;
  const curF = getCurrentSourceFrame();
  seekToSourceFrame(curF + deltaFrames);
}

function setPlaybackRate(rate, btnEl) {
  outVidEl.playbackRate = rate;
  const spd = (currentRuling && currentRuling.timeline && currentRuling.timeline.playback_speed) || 1.0;
  srcVidEl.playbackRate = rate * spd;
  document.querySelectorAll('.rate-btn').forEach(b => b.classList.remove('active'));
  if (btnEl) btnEl.classList.add('active');
}

function jumpToWhistle() {
  if (!currentRuling) return;
  if (typeof currentRuling.whistle_frame_idx === 'number') {
    if (currentViewMode === 'src' && outVidEl.src) setViewMode('hud');
    seekToSourceFrame(currentRuling.whistle_frame_idx);
    return;
  }
  if (currentViewMode === 'src') setViewMode('hud');
  const tl = currentRuling.timeline || {};
  const targetT = (typeof tl.rendered_whistle_sec === 'number')
    ? tl.rendered_whistle_sec
    : currentRuling.whistle_timestamp_sec;
  outVidEl.pause();
  outVidEl.currentTime = Math.max(0, targetT);
  syncCompanionTime(0.01);
  updateTransportReadout();
  drawTimeline();
}

/* Secaucus Broadcast Jog/Shuttle Keyboard Shortcuts */
window.addEventListener('keydown', (e) => {
  const target = e.target;
  const tag = (target && target.tagName) ? target.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (target && target.isContentEditable)) {
    return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const reviewPane = document.getElementById('tab-review');
  if (reviewPane && !reviewPane.classList.contains('active')) return;

  if (e.code === 'Space') {
    e.preventDefault();
    if (tag === 'BUTTON') target.blur();
    togglePlayPause();
  } else if (e.code === 'ArrowLeft') {
    e.preventDefault();
    stepFrames(e.shiftKey ? -5 : -1);
  } else if (e.code === 'ArrowRight') {
    e.preventDefault();
    stepFrames(e.shiftKey ? 5 : 1);
  } else if (e.code === 'KeyW') {
    e.preventDefault();
    jumpToWhistle();
  } else if (e.code === 'KeyF') {
    e.preventDefault();
    pinFoulAtPlayhead();
  } else if (e.code === 'KeyC') {
    e.preventDefault();
    pinNoFoulAtPlayhead();
  }
});

/* ================= MULTI-ANGLE VARS CAMERA MATRIX (CAM 01 .. CAM 05) ================= */
function lookupTimelineTelemetryAtFrame(r, targetFrame, smoothWhistleArr) {
  const tl = (r && r.timeline) || {};
  const frames = tl.frames || [];
  const contact = tl.contact || [];
  if (!frames.length) {
    return { contact: Number(r.peak_contact_score || 0.35), whistle: 0.4 };
  }
  let bestIdx = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < frames.length; i++) {
    const d = Math.abs(frames[i] - targetFrame);
    if (d < bestDiff) { bestDiff = d; bestIdx = i; }
  }
  return {
    contact: Number(contact[bestIdx] || 0),
    whistle: Number((smoothWhistleArr && smoothWhistleArr[bestIdx]) || (tl.whistle_signal && tl.whistle_signal[bestIdx]) || 0)
  };
}

function buildCameraViewsModel(r) {
  if (!r) return [];
  const fps = Math.max(1.0, Number(r.fps || 30.0));
  const tl = r.timeline || {};
  const startF = (typeof tl.start_source_frame === 'number') ? tl.start_source_frame : 0;
  const totalF = Math.max(startF + 1, Number(r.total_frames || 150));
  const endF = (typeof tl.end_source_frame === 'number') ? Math.max(startF + 1, tl.end_source_frame) : totalF;
  const wFrame = (typeof r.whistle_frame_idx === 'number') ? r.whistle_frame_idx : Math.round((startF + endF) / 2);
  const smoothW = prepareSmoothWhistleCurve(tl.whistle_signal || [], tl.contact || [], tl.frames || [], wFrame);

  let rawList = [];
  if (Array.isArray(r.camera_views) && r.camera_views.length > 0) {
    rawList = r.camera_views.map(cv => {
      const cf = Math.max(0, Math.min(totalF - 1, Math.round(Number(cv.center_frame ?? cv.frame_idx ?? cv.frame ?? 0))));
      const lk = lookupTimelineTelemetryAtFrame(r, cf, smoothW);
      return {
        center_frame: cf,
        timestamp_sec: Number(cv.timestamp_sec ?? cv.time_sec ?? (cf / fps)),
        attention_weight: Math.max(0, Number(cv.attention_weight ?? cv.attention ?? cv.weight ?? 0)),
        contact_score: Math.max(0, Number(cv.contact_score ?? cv.contact ?? lk.contact)),
        whistle_score: Math.max(0, Number(cv.whistle_score ?? cv.whistle ?? lk.whistle)),
        explicit_primary: Boolean(cv.is_primary || cv.is_primary_whistle)
      };
    });
  } else {
    const attnWeights = Array.isArray(r.view_attention_weights) ? r.view_attention_weights.map(Number) : [];
    const explicitCenters = Array.isArray(r.window_center_frames) && r.window_center_frames.length
      ? r.window_center_frames.map(f => Math.round(Number(f)))
      : null;

    if (explicitCenters) {
      rawList = explicitCenters.map((cf, i) => {
        const clampedF = Math.max(0, Math.min(totalF - 1, cf));
        const lk = lookupTimelineTelemetryAtFrame(r, clampedF, smoothW);
        return {
          center_frame: clampedF,
          timestamp_sec: clampedF / fps,
          attention_weight: Math.max(0, Number(attnWeights[i] ?? (1 / explicitCenters.length))),
          contact_score: lk.contact,
          whistle_score: lk.whistle,
          explicit_primary: false
        };
      });
    } else {
      // Synthesize 5 distinct action camera angles anchored around whistle_frame_idx + local contact peaks
      const kTarget = Math.max(5, attnWeights.length || 5);
      const span = Math.max(1, endF - startF);
      const minGap = Math.max(4, Math.floor(span / 8));
      const candidateFrames = [Math.max(startF, Math.min(endF - 1, wFrame))];

      const framesArr = tl.frames || [];
      const contactArr = tl.contact || [];
      if (framesArr.length > 2) {
        const scored = framesArr.map((fVal, idx) => ({
          f: fVal,
          s: (Number(contactArr[idx] || 0) * 0.7) + (Number(smoothW[idx] || 0) * 0.3)
        })).sort((a, b) => b.s - a.s);
        for (const cand of scored) {
          if (candidateFrames.length >= 5) break;
          if (candidateFrames.every(existing => Math.abs(existing - cand.f) >= minGap)) {
            candidateFrames.push(cand.f);
          }
        }
      }
      for (let slot = 0; candidateFrames.length < Math.min(5, kTarget) && slot < 9; slot++) {
        const frac = (slot + 1) / 10;
        const fCand = Math.max(startF, Math.min(endF - 1, Math.round(startF + frac * (span - 1))));
        if (candidateFrames.every(existing => Math.abs(existing - fCand) >= Math.max(2, Math.floor(minGap * 0.6)))) {
          candidateFrames.push(fCand);
        }
      }
      while (candidateFrames.length < 5) {
        const fCand = Math.max(startF, Math.min(endF - 1, startF + Math.round((candidateFrames.length / 4) * Math.max(0, span - 1))));
        candidateFrames.push(fCand);
      }

      // Assign attention weights (highest weight aligned to whistle anchor if weights exist)
      const sortedAttn = attnWeights.length
        ? [...attnWeights].sort((a, b) => b - a)
        : [0.36, 0.24, 0.17, 0.13, 0.10];
      rawList = candidateFrames.slice(0, 5).map((cf, idx) => {
        const lk = lookupTimelineTelemetryAtFrame(r, cf, smoothW);
        return {
          center_frame: cf,
          timestamp_sec: cf / fps,
          attention_weight: Math.max(0, Number(sortedAttn[idx] ?? 0.08)),
          contact_score: lk.contact,
          whistle_score: lk.whistle,
          explicit_primary: idx === 0
        };
      });
    }
  }

  // Ensure exactly 5 CAM tiles (CAM 01 .. CAM 05) for the broadcast matrix bank
  if (rawList.length < 5) {
    const span = Math.max(1, endF - startF);
    const minGap = Math.max(2, Math.floor(span / 9));
    const anchors = [0.14, 0.32, 0.50, 0.68, 0.86];
    for (const a of anchors) {
      if (rawList.length >= 5) break;
      const cf = Math.max(startF, Math.min(endF - 1, Math.round(startF + a * (span - 1))));
      if (rawList.every(item => Math.abs(item.center_frame - cf) >= minGap)) {
        const lk = lookupTimelineTelemetryAtFrame(r, cf, smoothW);
        rawList.push({
          center_frame: cf,
          timestamp_sec: cf / fps,
          attention_weight: 0.0,
          contact_score: lk.contact,
          whistle_score: lk.whistle,
          explicit_primary: false,
          is_aux: true
        });
      }
    }
    while (rawList.length < 5) {
      const cf = Math.max(startF, Math.min(endF - 1, startF + rawList.length));
      const lk = lookupTimelineTelemetryAtFrame(r, cf, smoothW);
      rawList.push({
        center_frame: cf,
        timestamp_sec: cf / fps,
        attention_weight: 0.0,
        contact_score: lk.contact,
        whistle_score: lk.whistle,
        explicit_primary: false,
        is_aux: true
      });
    }
  } else if (rawList.length > 5) {
    // Preserve whistle-closest view + top-4 highest attention views
    let primaryCand = 0;
    let minD = Infinity;
    rawList.forEach((v, i) => {
      const d = Math.abs(v.center_frame - wFrame);
      if (d < minD) { minD = d; primaryCand = i; }
    });
    const keep = [rawList[primaryCand]];
    rawList
      .filter((_, i) => i !== primaryCand)
      .sort((a, b) => b.attention_weight - a.attention_weight)
      .slice(0, 4)
      .forEach(v => keep.push(v));
    rawList = keep;
  }

  // Normalize attention weights if non-zero sum
  const sumW = rawList.reduce((acc, v) => acc + v.attention_weight, 0);
  if (sumW > 1e-5) {
    rawList.forEach(v => { v.attention_weight = v.attention_weight / sumW; });
  }

  // Sort chronologically left-to-right (CAM 01 .. CAM 05)
  rawList.sort((a, b) => a.center_frame - b.center_frame);

  // Identify Primary Impact Angle (explicit or closest to whistle_frame_idx)
  let primaryIdx = rawList.findIndex(v => v.explicit_primary);
  if (primaryIdx < 0) {
    let bestScore = -Infinity;
    rawList.forEach((v, idx) => {
      const distPenalty = Math.abs(v.center_frame - wFrame) / Math.max(8, fps * 0.45);
      const score = -distPenalty + 0.45 * v.attention_weight + 0.35 * v.whistle_score;
      if (score > bestScore) { bestScore = score; primaryIdx = idx; }
    });
  }

  return rawList.map((v, idx) => ({
    ...v,
    cam_id: idx + 1,
    cam_label: `CAM 0${idx + 1}`,
    is_primary: idx === primaryIdx
  }));
}

function renderCameraMatrix() {
  const wrap = document.getElementById('camMatrixWrap');
  const grid = document.getElementById('camMatrixGrid');
  if (!grid || !wrap) return;
  if (!currentRuling) {
    currentCameraViews = [];
    wrap.classList.remove('show');
    grid.innerHTML = '';
    return;
  }

  currentCameraViews = buildCameraViewsModel(currentRuling);
  wrap.classList.add('show');

  grid.innerHTML = currentCameraViews.map(cam => {
    const attnPct = Math.round(cam.attention_weight * 100);
    const star = cam.is_primary ? ' &#9733;' : '';
    const weightTxt = attnPct > 0 ? ` &middot; ${attnPct}%` : '';
    return `<button type="button" class="cam-pill${cam.is_primary ? ' primary-impact' : ''}"
      onclick="seekToSourceFrame(${cam.center_frame})"
      title="Jump to Frame ${cam.center_frame} (${cam.timestamp_sec.toFixed(2)}s)">Angle ${cam.cam_id}${star} &middot; ${cam.timestamp_sec.toFixed(1)}s${weightTxt}</button>`;
  }).join('');
  updateBezelTelemetry();
}

/* ================= SHARED CLIENT-SIDE RULE 12B CALIBRATION (<0.5ms!) ================= */
function softmax3(logits, temp) {
  const t = Math.max(0.25, Math.min(5.0, temp));
  const s = logits.map(v => v / t);
  const m = Math.max(...s);
  const exps = s.map(v => Math.exp(v - m));
  const sum = exps[0] + exps[1] + exps[2];
  return [exps[0] / sum, exps[1] / sum, exps[2] / sum];
}

function computeRecalibratedDecision(ruling, sens, bias, tempOvr) {
  const hasTempOverride = Number(tempOvr) > 0.05;
  const effTemp = hasTempOverride ? Number(tempOvr) : (ruling.calibrated_temperature || 1.0);
  let probs;
  const bp = ruling.base_probabilities;
  const rawViews = ruling.raw_view_logits || [];

  if (!hasTempOverride && bp && typeof bp.no_foul === 'number') {
    probs = [
      Math.max(1e-6, Number(bp.no_foul || 0)),
      Math.max(1e-6, Number(bp.defensive_foul || 0)),
      Math.max(1e-6, Number(bp.offensive_foul || 0))
    ];
  } else if (rawViews.length > 0 && ruling.checkpoint_loaded) {
    if (rawViews.length === 2) {
      const v0 = softmax3(rawViews[0], effTemp);
      const v1 = softmax3(rawViews[1], effTemp);
      probs = [0.54 * v0[0] + 0.46 * v1[0], 0.54 * v0[1] + 0.46 * v1[1], 0.54 * v0[2] + 0.46 * v1[2]];
    } else if (rawViews.length === 1) {
      probs = softmax3(rawViews[0], effTemp);
    } else {
      const perView = rawViews.map(l => softmax3(l, effTemp));
      const vw = ruling.view_attention_weights || [];
      probs = [0, 0, 0];
      if (vw.length === perView.length) {
        const wSum = Math.max(1e-6, vw.reduce((a, b) => a + b, 0));
        perView.forEach((p, idx) => {
          const w = vw[idx] / wSum;
          probs[0] += p[0] * w; probs[1] += p[1] * w; probs[2] += p[2] * w;
        });
      } else {
        perView.forEach(p => {
          probs[0] += p[0] / perView.length;
          probs[1] += p[1] / perView.length;
          probs[2] += p[2] / perView.length;
        });
      }
    }
  } else {
    const srcP = bp || ruling.probabilities || {};
    const baseT = ruling.calibrated_temperature || 1.0;
    const ratio = hasTempOverride ? (baseT / Math.max(0.25, Number(tempOvr))) : 1.0;
    probs = [
      Math.pow(Math.max(1e-6, Number(srcP.no_foul || 0.34)), ratio),
      Math.pow(Math.max(1e-6, Number(srcP.defensive_foul || 0.33)), ratio),
      Math.pow(Math.max(1e-6, Number(srcP.offensive_foul || 0.33)), ratio)
    ];
  }

  let p0 = Math.max(1e-6, probs[0]);
  let p1 = Math.max(1e-6, probs[1]);
  let p2 = Math.max(1e-6, probs[2]);
  let pSum = p0 + p1 + p2;
  p0 /= pSum; p1 /= pSum; p2 /= pSum;

  // 1) Charge/Block bias b in [-0.5, 0.5]: scale p1 *= exp(-1.35 * b), p2 *= exp(+1.35 * b) preserving p1 + p2
  const b = Math.max(-0.5, Math.min(0.5, Number(bias) || 0.0));
  if (Math.abs(b) > 1e-6) {
    const foulMassBefore = p1 + p2;
    if (foulMassBefore > 1e-6) {
      const q1 = p1 * Math.exp(-1.35 * b);
      const q2 = p2 * Math.exp(1.35 * b);
      const qTot = Math.max(1e-9, q1 + q2);
      p1 = foulMassBefore * (q1 / qTot);
      p2 = foulMassBefore * (q2 / qTot);
    }
  }

  // 2) u = (s - 0.65) / 0.35 for s in [0.05, 0.95]; foulGain = exp(1.45 * u + 0.32); normalize [p0, p1, p2]
  const s = Math.max(0.05, Math.min(0.95, isFinite(Number(sens)) ? Number(sens) : 0.65));
  const u = (s - 0.65) / 0.35;
  const foulGain = Math.exp(1.45 * u + 0.32);
  p1 *= foulGain;
  p2 *= foulGain;
  p0 = Math.max(1e-6, p0);
  p1 = Math.max(1e-6, p1);
  p2 = Math.max(1e-6, p2);
  pSum = p0 + p1 + p2;
  p0 /= pSum; p1 /= pSum; p2 /= pSum;

  // 3) foulTotal = p1 + p2, foulThresh = clamp(0.53 - 0.15 * u, 0.30, 0.74)
  //    Decision is 0 (No Foul) if p0 > max(p1, p2) AND foulTotal < foulThresh; else winning foul class (1 if p1 >= p2 else 2)
  const foulTotal = p1 + p2;
  const foulThresh = Math.max(0.30, Math.min(0.74, 0.53 - 0.15 * u));
  let predId;
  if (p0 > Math.max(p1, p2) && foulTotal < foulThresh) {
    predId = 0;
  } else {
    predId = (p1 >= p2) ? 1 : 2;
  }

  // Guarantee coherent bar lengths on split-foul calls: winning foul bar is never shorter than No-Foul bar
  if (predId !== 0) {
    const pWin = (predId === 1) ? p1 : p2;
    if (p0 >= pWin) {
      const delta = Math.min(p0 - 1e-4, 0.5 * (p0 - pWin) + 0.012);
      p0 -= delta;
      if (predId === 1) p1 += delta;
      else p2 += delta;
    }
  }

  const outProbs = [p0, p1, p2];
  const adjFoulTotal = p1 + p2;
  const classConf = outProbs[predId];
  const primaryConf = (predId === 0) ? p0 : adjFoulTotal;
  return {
    predId,
    probs: outProbs,
    confidence: classConf,
    primaryConfidence: primaryConf,
    foulTotal: adjFoulTotal,
    foulThresh
  };
}

function getCalibrationSignature() {
  return [
    Number(document.getElementById('sensitivity').value).toFixed(2),
    Number(document.getElementById('cbBias').value).toFixed(2),
    Number(document.getElementById('tempOvr').value).toFixed(2)
  ].join('|');
}

function onLiveCalibrationInput() {
  const sens = Number(document.getElementById('sensitivity').value);
  const bias = Number(document.getElementById('cbBias').value);
  const temp = Number(document.getElementById('tempOvr').value);
  document.getElementById('sVal').innerText = sens.toFixed(2);
  document.getElementById('bVal').innerText = (bias > 0 ? '+' : '') + bias.toFixed(2);
  document.getElementById('tVal').innerText = temp.toFixed(2);

  if (!currentRuling) return;
  const recal = computeRecalibratedDecision(currentRuling, sens, bias, temp);
  renderHeroCard(currentRuling, recal);
  const dirty = getCalibrationSignature() !== renderedSettingsSig;
  document.getElementById('liveCalTag').classList.toggle('show', dirty);
  document.getElementById('rerenderBtn').classList.toggle('show', dirty);
}

function resetCalibration() {
  document.getElementById('sensitivity').value = '0.65';
  document.getElementById('cbBias').value = '0.00';
  document.getElementById('tempOvr').value = '0.00';
  onLiveCalibrationInput();
}

function renderHeroCard(r, recalObj) {
  const predId = recalObj.predId;
  const probsArr = recalObj.probs;
  const foulTotal = recalObj.foulTotal;
  const primaryConf = recalObj.primaryConfidence;

  const col = CLASS_COLORS[predId] || '#22C55E';
  const hero = document.getElementById('rulingHero');
  hero.style.borderLeftColor = col;

  const gradeEl = document.getElementById('reviewGradeBadge');
  gradeEl.classList.remove('confirmed', 'stands', 'marginal');
  gradeEl.classList.add('show');
  if (primaryConf >= 0.58) {
    gradeEl.innerText = 'Confirmed';
    gradeEl.classList.add('confirmed');
  } else if (primaryConf >= 0.46) {
    gradeEl.innerText = 'Call Stands';
    gradeEl.classList.add('stands');
  } else {
    gradeEl.innerText = 'Close Call';
    gradeEl.classList.add('marginal');
  }

  const callEl = document.getElementById('heroCall');
  callEl.innerText = CLASS_CALLS[predId];
  callEl.style.color = col;

  const confEl = document.getElementById('heroConf');
  const primaryBanner = document.getElementById('primaryProbBanner');
  if (predId === 0) {
    confEl.innerText = `${Math.round(probsArr[0] * 100)}% Clean`;
  } else {
    confEl.innerText = `${Math.round(foulTotal * 100)}% Foul Prob`;
  }
  confEl.style.color = col;
  primaryBanner.innerText = `Whistle @ ${r.whistle_timestamp_sec.toFixed(2)}s`;

  const [pNo, pDef, pOff] = probsArr.map(v => v * 100);
  document.getElementById('barNo').style.width = `${pNo.toFixed(1)}%`;
  document.getElementById('barDef').style.width = `${pDef.toFixed(1)}%`;
  document.getElementById('barOff').style.width = `${pOff.toFixed(1)}%`;
  document.getElementById('pctNo').innerText = `${Math.round(pNo)}%`;
  document.getElementById('pctDef').innerText = `${Math.round(pDef)}%`;
  document.getElementById('pctOff').innerText = `${Math.round(pOff)}%`;
  [0, 1, 2].forEach(idx => {
    const row = document.getElementById('pbarRow' + idx);
    if (row) row.classList.toggle('winning', idx === predId);
  });
}

/* ================= CONTACT & WHISTLE TIMELINE CANVAS ================= */
const tlCanvas = document.getElementById('timelineCanvas');
let isScrubbingTl = false;

function prepareSmoothWhistleCurve(rawSignal, contactArr, framesArr, whistleFrame) {
  const n = contactArr.length;
  if (!n) return [];
  let arr;
  if (Array.isArray(rawSignal) && rawSignal.length === n) {
    arr = rawSignal.map(v => Math.max(0, Math.min(1, Number(v) || 0)));
  } else {
    arr = new Array(n).fill(0);
  }

  // Detect sparse zero gaps (e.g. older JSONs where only 16 sparse window samples were written)
  const nz = [];
  for (let i = 0; i < n; i++) {
    if (arr[i] > 0.005) nz.push(i);
  }

  let neededGapBridge = false;
  if (nz.length >= 2) {
    for (let k = 0; k < nz.length - 1; k++) {
      const i0 = nz[k];
      const i1 = nz[k + 1];
      const gap = i1 - i0;
      if (gap > 1 && gap <= 22) {
        let interiorZeros = true;
        for (let m = i0 + 1; m < i1; m++) {
          if (arr[m] > 0.005) { interiorZeros = false; break; }
        }
        if (interiorZeros) {
          neededGapBridge = true;
          for (let m = i0 + 1; m < i1; m++) {
            const t = (m - i0) / gap;
            arr[m] = arr[i0] * (1 - t) + arr[i1] * t;
          }
        }
      }
    }
    // Soften outer shoulders of sparse clusters
    const firstNz = nz[0], lastNz = nz[nz.length - 1];
    for (let d = 1; d <= 3; d++) {
      if (firstNz - d >= 0 && arr[firstNz - d] === 0) arr[firstNz - d] = arr[firstNz] * Math.pow(0.48, d);
      if (lastNz + d < n && arr[lastNz + d] === 0) arr[lastNz + d] = arr[lastNz] * Math.pow(0.48, d);
    }
  } else if (nz.length <= 1) {
    // Fallback continuous impact envelope around whistleFrame modulated by contact proximity
    neededGapBridge = true;
    const sigma = Math.max(2.5, n * 0.055);
    let wIdx = Math.round(n * 0.5);
    if (framesArr && framesArr.length === n && typeof whistleFrame === 'number') {
      let bestD = Infinity;
      framesArr.forEach((f, idx) => {
        const d = Math.abs(f - whistleFrame);
        if (d < bestD) { bestD = d; wIdx = idx; }
      });
    }
    for (let i = 0; i < n; i++) {
      const g = Math.exp(-0.5 * Math.pow((i - wIdx) / sigma, 2));
      const c = Math.max(0.15, Number(contactArr[i] || 0));
      arr[i] = Math.max(arr[i], Math.min(1.0, 0.12 * c + 0.85 * g * Math.max(0.45, c)));
    }
  }

  const rawPeak = Math.max(...arr, 0);
  // Apply 3-tap [0.25, 0.50, 0.25] broadcast smoothing pass (2 passes if sparse gaps were bridged)
  const passes = neededGapBridge ? 2 : 1;
  let cur = arr;
  for (let p = 0; p < passes; p++) {
    const next = new Array(n);
    for (let i = 0; i < n; i++) {
      const prevV = cur[Math.max(0, i - 1)];
      const midV = cur[i];
      const nextV = cur[Math.min(n - 1, i + 1)];
      next[i] = 0.25 * prevV + 0.50 * midV + 0.25 * nextV;
    }
    cur = next;
  }
  const smoothPeak = Math.max(...cur, 1e-6);
  if (rawPeak > 0.02 && smoothPeak < rawPeak) {
    const gain = Math.min(1.35, rawPeak / smoothPeak);
    cur = cur.map(v => Math.min(1.0, v * gain));
  }
  return cur;
}

function getTimelineDurationSec() {
  if (currentRuling && currentRuling.timeline) {
    const tl = currentRuling.timeline;
    if (isFinite(outVidEl.duration) && outVidEl.duration > 0) return outVidEl.duration;
    if (typeof tl.rendered_duration_sec === 'number' && tl.rendered_duration_sec > 0) return tl.rendered_duration_sec;
  }
  const v = getActivePlayer();
  return (v && isFinite(v.duration) && v.duration > 0) ? v.duration : 1.0;
}

function getTimelineCurrentSec() {
  if (currentRuling) {
    if (currentViewMode !== 'src' && isFinite(outVidEl.currentTime)) {
      return outVidEl.currentTime;
    }
    return sourceFrameToHudTimelineSec(getCurrentSourceFrame());
  }
  const v = getActivePlayer();
  return (v && isFinite(v.currentTime)) ? v.currentTime : 0;
}

function scrubTimelineFromClientX(clientX) {
  const rect = tlCanvas.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
  if (currentRuling) {
    const ctx = getClipFrameContext();
    const targetFrame = Math.round(ctx.startFrame + frac * Math.max(1, ctx.endFrame - 1 - ctx.startFrame));
    seekToSourceFrame(targetFrame);
  } else if (currentSource.mode && isFinite(srcVidEl.duration) && srcVidEl.duration > 0) {
    srcVidEl.pause();
    srcVidEl.currentTime = frac * srcVidEl.duration;
    updateTransportReadout();
    drawTimeline();
  }
}

tlCanvas.addEventListener('mousedown', e => { isScrubbingTl = true; scrubTimelineFromClientX(e.clientX); });
window.addEventListener('mousemove', e => { if (isScrubbingTl) scrubTimelineFromClientX(e.clientX); });
window.addEventListener('mouseup', () => { isScrubbingTl = false; });
tlCanvas.addEventListener('touchstart', e => {
  if (e.touches && e.touches.length) { isScrubbingTl = true; scrubTimelineFromClientX(e.touches[0].clientX); }
}, { passive: true });
tlCanvas.addEventListener('touchmove', e => {
  if (isScrubbingTl && e.touches && e.touches.length) scrubTimelineFromClientX(e.touches[0].clientX);
}, { passive: true });
window.addEventListener('touchend', () => { isScrubbingTl = false; });

function drawTimeline() {
  if (!tlCanvas) return;
  const dpr = window.devicePixelRatio || 1;
  const cssW = tlCanvas.clientWidth || 900;
  const cssH = tlCanvas.clientHeight || 112;
  if (tlCanvas.width !== Math.round(cssW * dpr) || tlCanvas.height !== Math.round(cssH * dpr)) {
    tlCanvas.width = Math.round(cssW * dpr);
    tlCanvas.height = Math.round(cssH * dpr);
  }
  const ctx = tlCanvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const padT = 12, padB = 17;
  const plotH = cssH - padT - padB;

  // Broadcast Oscilloscope Graticule Grid
  ctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
  ctx.lineWidth = 1;
  [0.0, 0.25, 0.5, 0.75, 1.0].forEach(g => {
    const y = padT + plotH * (1 - g);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cssW, y); ctx.stroke();
  });
  for (let vx = 1; vx < 12; vx++) {
    const x = (vx / 12) * cssW;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
  }

  if (!currentRuling || !currentRuling.timeline || !(currentRuling.timeline.contact || []).length) {
    ctx.fillStyle = '#64748B';
    ctx.font = '500 11.5px Inter, -apple-system, sans-serif';
    ctx.fillText('Click Analyze Play to view contact & whistle timeline', 14, padT + plotH / 2 + 4);
    if (currentSource.mode && isFinite(srcVidEl.duration) && srcVidEl.duration > 0) {
      const px = Math.max(1, Math.min(cssW - 1, ((srcVidEl.currentTime || 0) / srcVidEl.duration) * cssW));
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, cssH - padB); ctx.stroke();
    }
    ctx.restore();
    return;
  }

  const tl = currentRuling.timeline;
  const contact = tl.contact || [];
  const dur = Math.max(0.05, getTimelineDurationSec());
  const times = tl.rendered_times || [];
  const sampleX = (i, len) => {
    const tVal = (times[i] !== undefined) ? times[i] : ((i / Math.max(1, len - 1)) * dur);
    return Math.max(0, Math.min(cssW, (tVal / dur) * cssW));
  };

  // 1) Camera Cut Markers (from shot_cut_frames AND/OR shot_cut_timestamps)
  const cutSecs = [];
  const cutFramesSrc = Array.isArray(currentRuling.shot_cut_frames)
    ? currentRuling.shot_cut_frames
    : (Array.isArray(tl.shot_cut_frames) ? tl.shot_cut_frames : []);
  cutFramesSrc.forEach(fIdx => {
    const s = sourceFrameToHudTimelineSec(Number(fIdx));
    if (s > 0.04 && s < dur - 0.04) cutSecs.push(s);
  });
  if (Array.isArray(currentRuling.shot_cut_timestamps)) {
    currentRuling.shot_cut_timestamps.forEach(sVal => {
      const s = Number(sVal);
      if (s > 0.04 && s < dur - 0.04 && cutSecs.every(existing => Math.abs(existing - s) > 0.09)) {
        cutSecs.push(s);
      }
    });
  }
  cutSecs.forEach(scT => {
    const x = (scT / dur) * cssW;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH - padB); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#94A3B8';
    ctx.font = '800 9px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText('CUT', Math.min(cssW - 24, x + 3), 10);
  });

  // 2) Player Closing / Speed Energy Trace (Cyan #06B6D4)
  const offSpd = tl.offense_speed || tl.off_speed || [];
  const defSpd = tl.defense_speed || tl.def_speed || [];
  if (offSpd.length === contact.length || defSpd.length === contact.length) {
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.78)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < contact.length; i++) {
      const oV = Number(offSpd[i] || 0);
      const dV = Number(defSpd[i] || 0);
      const energy = (offSpd.length && defSpd.length) ? (0.62 * oV + 0.38 * dV) : (oV || dV);
      const x = sampleX(i, contact.length);
      const y = padT + plotH * (1 - Math.min(1.0, energy / 1.35));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // 3) Contact Proximity Index (Amber #F59E0B filled area + crisp line)
  const ambGrad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  ambGrad.addColorStop(0, 'rgba(245, 158, 11, 0.34)');
  ambGrad.addColorStop(1, 'rgba(245, 158, 11, 0.02)');
  ctx.beginPath();
  contact.forEach((c, i) => {
    const x = sampleX(i, contact.length);
    const y = padT + plotH * (1 - Math.min(1.0, Math.max(0, c)));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#F59E0B';
  ctx.lineWidth = 1.9;
  ctx.stroke();
  ctx.lineTo(sampleX(contact.length - 1, contact.length), padT + plotH);
  ctx.lineTo(sampleX(0, contact.length), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = ambGrad;
  ctx.fill();

  // 4) Whistle Impact Signal (Crimson/Magenta #F43F5E continuous smoothed curve)
  const smoothWhistle = prepareSmoothWhistleCurve(
    tl.whistle_signal || [],
    contact,
    tl.frames || [],
    currentRuling.whistle_frame_idx
  );
  if (smoothWhistle.length === contact.length) {
    ctx.save();
    ctx.shadowColor = 'rgba(244, 63, 94, 0.45)';
    ctx.shadowBlur = 6;
    ctx.strokeStyle = '#F43F5E';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    smoothWhistle.forEach((v, i) => {
      const x = sampleX(i, smoothWhistle.length);
      const y = padT + plotH * (1 - Math.min(1.0, Math.max(0, v)));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  }

  // 5) Glowing Whistle Impact Beacon
  const wSec = (typeof tl.rendered_whistle_sec === 'number')
    ? tl.rendered_whistle_sec
    : sourceFrameToHudTimelineSec(currentRuling.whistle_frame_idx || 0);
  const wx = Math.max(2, Math.min(cssW - 2, (wSec / dur) * cssW));
  ctx.save();
  ctx.shadowColor = '#F43F5E';
  ctx.shadowBlur = 10;
  ctx.strokeStyle = '#F43F5E';
  ctx.lineWidth = 2.2;
  ctx.beginPath(); ctx.moveTo(wx, 0); ctx.lineTo(wx, cssH - padB); ctx.stroke();
  ctx.restore();

  ctx.fillStyle = '#F43F5E';
  ctx.font = '800 9.5px "JetBrains Mono", ui-monospace, monospace';
  const wLabel = `WHISTLE ${currentRuling.whistle_timestamp_sec.toFixed(2)}s`;
  ctx.fillText(wLabel, Math.min(cssW - 88, wx + 5), 11);

  // 6) Official Pinned Foul & Clean Flags
  if (pinnedFoulFrame !== null) {
    const pfSec = sourceFrameToHudTimelineSec(pinnedFoulFrame);
    const pfx = Math.max(2, Math.min(cssW - 2, (pfSec / dur) * cssW));
    ctx.strokeStyle = '#FDA4AF';
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(pfx, 0); ctx.lineTo(pfx, cssH - padB); ctx.stroke();
    ctx.fillStyle = '#FDA4AF';
    ctx.font = '800 9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(`FOUL F${padDigits(pinnedFoulFrame, 4)}`, Math.min(cssW - 76, pfx + 4), 22);
  }
  if (pinnedNoFoulFrame !== null) {
    const nfSec = sourceFrameToHudTimelineSec(pinnedNoFoulFrame);
    const nfx = Math.max(2, Math.min(cssW - 2, (nfSec / dur) * cssW));
    ctx.strokeStyle = '#22C55E';
    ctx.lineWidth = 2.1;
    ctx.setLineDash([3, 2]);
    ctx.beginPath(); ctx.moveTo(nfx, 0); ctx.lineTo(nfx, cssH - padB); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#22C55E';
    ctx.font = '800 9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(`CLEAN F${padDigits(pinnedNoFoulFrame, 4)}`, Math.min(cssW - 82, nfx + 4), 33);
  }

  // 7) Live Broadcast Playhead Cursor
  const curT = getTimelineCurrentSec();
  const px = Math.max(1, Math.min(cssW - 1, (curT / dur) * cssW));
  ctx.strokeStyle = '#FFFFFF';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, cssH - padB); ctx.stroke();
  ctx.fillStyle = '#FFFFFF';
  ctx.beginPath();
  ctx.moveTo(px - 4, 0); ctx.lineTo(px + 4, 0); ctx.lineTo(px, 6);
  ctx.closePath(); ctx.fill();
  ctx.beginPath(); ctx.arc(px, padT + plotH, 3.5, 0, Math.PI * 2); ctx.fill();

  // 8) Tabular Timecode Axis Ticks
  ctx.fillStyle = '#64748B';
  ctx.font = '700 9.5px "JetBrains Mono", ui-monospace, monospace';
  const nTicks = 6;
  for (let i = 0; i <= nTicks; i++) {
    const f = i / nTicks;
    const tx = f * (cssW - 30);
    ctx.fillText(`${(f * dur).toFixed(1)}s`, tx, cssH - 3);
  }
  ctx.restore();
}

/* ================= STATUS, LED TELEMETRY & CHECKPOINTS LOADER ================= */
function formatAcceleratorBadge(deviceLabel) {
  const raw = String(deviceLabel || 'CPU');
  const up = raw.toUpperCase();
  if (up.includes('MPS')) return { text: 'MPS Ready', cls: 'led-dot' };
  if (up.includes('CUDA')) return { text: 'GPU Ready', cls: 'led-dot' };
  return { text: 'CPU', cls: 'led-dot amber' };
}

async function refreshStatus(selectCkpt) {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();

    const acc = formatAcceleratorBadge(s.device_label);
    const accelEl = document.getElementById('accelPill');
    const accelLed = document.getElementById('accelLed');
    if (accelEl) accelEl.innerText = acc.text;
    if (accelLed) accelLed.className = acc.cls;

    document.getElementById('statusPill').innerText =
      s.checkpoint_loaded ? s.checkpoint_name : 'Baseline';
    const modelLed = document.getElementById('modelLed');
    if (modelLed) modelLed.className = s.checkpoint_loaded ? 'led-dot cyan' : 'led-dot amber';

    if (s.tubes_stats) {
      const totTubes = s.tubes_stats.total_tubes || 0;
      const cpEl = document.getElementById('corpusPill');
      if (cpEl) cpEl.innerText = `${totTubes} tubes`;
    }

    const sel = document.getElementById('ckptSelect');
    const prev = selectCkpt || sel.value;
    sel.innerHTML = '';
    (s.checkpoints || ['auto']).forEach(c => {
      const opt = document.createElement('option');
      opt.value = c;
      opt.innerText = c === 'auto' ? 'Auto (Best)' : c;
      if (c === prev) opt.selected = true;
      sel.appendChild(opt);
    });

    // Render Filtered Recommended Clips List
    allSamplesCache = s.samples || [];
    renderSampleClipsList();

    // Dataset stats in Tab 2
    if (s.tubes_stats) {
      const bc = s.tubes_stats.by_class || {};
      const n0 = bc.no_foul || 0, n1 = bc.defensive_foul || 0, n2 = bc.offensive_foul || 0;
      const tot = Math.max(1, n0 + n1 + n2);
      document.getElementById('cntNo').innerText = n0;
      document.getElementById('cntDef').innerText = n1;
      document.getElementById('cntOff').innerText = n2;
      document.getElementById('cntTotal').innerText = s.tubes_stats.total_tubes || 0;
      const upEl = document.getElementById('cntUniquePlays');
      const rbEl = document.getElementById('cntRealBase');
      const utEl = document.getElementById('cntUserTubes');
      if (upEl) upEl.innerText = s.tubes_stats.unique_plays ?? s.tubes_stats.total_tubes ?? 0;
      if (rbEl) rbEl.innerText = s.tubes_stats.real_base_tubes ?? 0;
      if (utEl) utEl.innerText = s.tubes_stats.user_tubes ?? 0;
      document.getElementById('distNo').style.width = `${(n0 / tot) * 100}%`;
      document.getElementById('distDef').style.width = `${(n1 / tot) * 100}%`;
      document.getElementById('distOff').style.width = `${(n2 / tot) * 100}%`;
    }

    // Checkpoint table & validation summary cards in Tab 2
    const ckptTbl = document.getElementById('ckptTable');
    const details = s.checkpoint_details || [];
    if (details.length) {
      const activeCk = details.find(d => d.name === s.checkpoint_name) || details[0];
      if (activeCk && !tunePollTimer) {
        if (activeCk.val_acc !== null) {
          document.getElementById('tuneMetricAcc').innerText = `${(activeCk.val_acc * 100).toFixed(1)}%`;
          document.getElementById('tuneMetricBal').innerText = `${(activeCk.val_acc * 100).toFixed(1)}%`;
        }
        if (activeCk.val_macro_f1 !== null) {
          document.getElementById('tuneMetricF1').innerText = activeCk.val_macro_f1.toFixed(3);
        }
        if (activeCk.temperature) {
          document.getElementById('tuneMetricTemp').innerText = Number(activeCk.temperature).toFixed(2);
        }
      }
      ckptTbl.innerHTML = details.map(ck => {
        const metricsTxt = ck.val_macro_f1 !== null
          ? `F1 ${ck.val_macro_f1.toFixed(2)} &middot; ${(ck.val_acc * 100).toFixed(0)}%`
          : `T*=${ck.temperature}`;
        return `<div class="ckpt-item">
          <div>
            <div style="font-weight:600;color:#F8FAFC;">${ck.name}</div>
            <div style="font-size:11px;color:var(--muted);">${ck.size_mb} MB &middot; ${metricsTxt}</div>
          </div>
          <button type="button" class="mini-btn" onclick="activateCheckpoint('${ck.name}')">Use</button>
        </div>`;
      }).join('');
    } else {
      ckptTbl.innerHTML = '<div style="font-size:12px;color:var(--muted);">No saved models yet.</div>';
    }
  } catch (e) {}
}

function activateCheckpoint(name) {
  const sel = document.getElementById('ckptSelect');
  sel.value = name;
  switchTab('review');
}

/* ================= EVALUATION SUBMISSION & PROGRESS POLLING ================= */
function updateProgressUI(frac, msg, elapsedSec) {
  document.getElementById('progFill').style.width = `${Math.max(6, Math.round(frac * 100))}%`;
  document.getElementById('progMsg').innerText = msg || 'Analyzing...';
  if (typeof elapsedSec === 'number') {
    document.getElementById('progElapsed').innerText = `${elapsedSec.toFixed(1)}s`;
  }
  const thresholds = [0.10, 0.40, 0.62, 0.75];
  thresholds.forEach((th, idx) => {
    const el = document.getElementById('pstep' + (idx + 1));
    el.classList.remove('active', 'done');
    const nextTh = thresholds[idx + 1] || 0.99;
    if (frac >= nextTh) el.classList.add('done');
    else if (frac >= th) el.classList.add('active');
  });
}

document.getElementById('refForm').addEventListener('submit', e => {
  e.preventDefault();
  triggerEvaluation(false);
});

async function triggerEvaluation(reuseCachedOnly) {
  if (!currentSource.mode) {
    document.getElementById('heroCall').innerText = 'Choose a clip on the left first';
    return;
  }
  const btn = document.getElementById('submitBtn');
  const progCard = document.getElementById('progressCard');
  const jobId = 'job_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7);

  btn.disabled = true;
  document.getElementById('rerenderBtn').classList.remove('show');
  progCard.classList.add('show');
  updateProgressUI(0.08, reuseCachedOnly ? 'Re-rendering video...' : 'Analyzing play...', 0.0);

  const fd = new FormData();
  fd.append('job_id', jobId);
  if (currentSource.clipId) {
    fd.append('clip_id', currentSource.clipId);
  } else if (currentSource.mode === 'sample' && currentSource.sampleKey) {
    fd.append('sample_key', currentSource.sampleKey);
  } else if (currentSource.file) {
    fd.append('video', currentSource.file);
  }
  fd.append('checkpoint', document.getElementById('ckptSelect').value);
  fd.append('profile', document.getElementById('profile').value);
  fd.append('detector', document.getElementById('detector').value);
  fd.append('start_sec', document.getElementById('startSec').value);
  fd.append('end_sec', document.getElementById('endSec').value);
  fd.append('sensitivity', document.getElementById('sensitivity').value);
  fd.append('charge_block_bias', document.getElementById('cbBias').value);
  fd.append('temperature', document.getElementById('tempOvr').value);
  fd.append('ball_box_scale', document.getElementById('ballBoxScale').value);
  fd.append('ball_box_on', document.getElementById('ballBoxOn').checked ? '1' : '0');
  fd.append('spot_on', document.getElementById('spotOn').checked ? '1' : '0');
  fd.append('hud_on', document.getElementById('hudOn').checked ? '1' : '0');
  fd.append('playback_speed', document.getElementById('playSpeed').value);

  const pollId = setInterval(async () => {
    try {
      const pr = await fetch('/api/eval_progress?job_id=' + encodeURIComponent(jobId));
      const pd = await pr.json();
      if (pd && pd.message) updateProgressUI(pd.progress || 0.1, pd.message, pd.elapsed_sec);
    } catch (e) {}
  }, 300);

  try {
    const resp = await fetch('/api/evaluate', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      document.getElementById('heroCall').innerText = 'Error: ' + (data.error || resp.statusText);
      document.getElementById('heroCall').style.color = '#F43F5E';
    } else {
      if (data.clip_id) currentSource.clipId = data.clip_id;
      applyEvaluationResult(data, currentSource.label || data.clip_label || 'Clip');
    }
  } catch (err) {
    document.getElementById('heroCall').innerText = 'Request failed: ' + err;
  } finally {
    clearInterval(pollId);
    progCard.classList.remove('show');
    btn.disabled = false;
  }
}

function applyEvaluationResult(data, clipLabel, skipHistory) {
  const r = data.ruling;
  currentRuling = r;
  renderedSettingsSig = getCalibrationSignature();
  document.getElementById('liveCalTag').classList.remove('show');
  document.getElementById('rerenderBtn').classList.remove('show');

  // Coherent shared Rule 12B calibration render
  const sens = Number(document.getElementById('sensitivity').value);
  const bias = Number(document.getElementById('cbBias').value);
  const temp = Number(document.getElementById('tempOvr').value);
  const recal = computeRecalibratedDecision(r, sens, bias, temp);
  renderHeroCard(r, recal);

  const decSec = (typeof r.decision_latency_sec === 'number' && r.decision_latency_sec > 0)
    ? r.decision_latency_sec
    : r.latency_sec;
  const latPill = document.getElementById('latencyPill');
  const latLed = document.getElementById('latencyLed');
  const latWrap = document.getElementById('latencyChipWrap');
  if (latPill) latPill.innerText = `${decSec.toFixed(1)}s`;
  if (latLed) latLed.className = (decSec < 15.0) ? 'led-dot' : 'led-dot amber';
  if (latWrap) latWrap.style.display = 'inline-flex';

  // Load Annotated Video
  document.getElementById('emptyStage').style.display = 'none';
  document.getElementById('hudVidTag').style.display = 'block';
  const vUrl = data.video_url + '?t=' + Date.now();
  outVidEl.src = vUrl;
  outVidEl.style.display = 'block';
  outVidEl.load();
  if (data.source_url && !currentSource.localObjectUrl) {
    srcVidEl.src = data.source_url;
  }
  if (currentViewMode === 'src') setViewMode('hud');

  const dl = document.getElementById('downloadLink');
  dl.href = data.video_url;
  dl.style.display = 'inline-block';

  document.getElementById('transportBar').style.display = 'flex';
  document.getElementById('jumpWhistleBtn').innerText = `Whistle @ ${r.whistle_timestamp_sec.toFixed(1)}s`;

  renderCameraMatrix();
  syncFrameSliderBounds();
  renderPinChips();

  // KPIs inside bottom drawer
  document.getElementById('kpiWhistle').innerText = `${r.whistle_timestamp_sec.toFixed(2)}s`;
  document.getElementById('kpiWhistleSub').innerText = `Frame ${r.whistle_frame_idx}`;
  document.getElementById('kpiContact').innerText = r.peak_contact_score.toFixed(2);
  document.getElementById('kpiBodies').innerText = `${r.bodies_in_ball_box} players`;
  document.getElementById('kpiLock').innerText = `${Math.round(r.ball_detection_rate * 100)}%`;
  document.getElementById('kpiBoxSide').innerText = `${r.ball_box_side}px box`;
  document.getElementById('kpiLatency').innerText = `${decSec.toFixed(1)}s`;
  document.getElementById('kpiWindows').innerText = `${r.inference_windows_evaluated} angles`;

  // Multi-track Hawk-Eye Timeline & Raw JSON
  document.getElementById('timelineWrap').style.display = 'block';
  setTimeout(drawTimeline, 50);
  document.getElementById('jsonOut').innerText = JSON.stringify(r, null, 2);
  document.getElementById('telemDrawer').style.display = 'block';

  if (!skipHistory) {
    sessionHistory.unshift({ label: clipLabel, data: data });
    if (sessionHistory.length > 8) sessionHistory.pop();
    renderHistoryStrip();
  }
}

function renderHistoryStrip() {
  const card = document.getElementById('historyCard');
  const wrap = document.getElementById('historyChips');
  if (!sessionHistory.length) { card.style.display = 'none'; return; }
  card.style.display = 'block';
  document.getElementById('historyCount').innerText = `${sessionHistory.length}`;
  wrap.innerHTML = '';
  sessionHistory.forEach((item) => {
    const r = item.data.ruling;
    const recal = computeRecalibratedDecision(r, 0.65, 0.0, 0.0);
    const col = CLASS_COLORS[recal.predId] || '#38BDF8';
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'mini-btn';
    b.style.borderLeft = `3px solid ${col}`;
    b.innerText = `${item.label} · ${Math.round(recal.primaryConfidence * 100)}%`;
    b.onclick = () => applyEvaluationResult(item.data, item.label, true);
    wrap.appendChild(b);
  });
}

async function addClipToTuning() {
  const msg = document.getElementById('teachMsg');
  if (!currentSource.mode) { msg.innerText = 'Select a clip first.'; return; }
  msg.innerText = 'Saving...';
  const fd = new FormData();
  if (currentSource.clipId) fd.append('clip_id', currentSource.clipId);
  else if (currentSource.mode === 'sample' && currentSource.sampleKey) fd.append('sample_key', currentSource.sampleKey);
  else if (currentSource.file) fd.append('video', currentSource.file);

  const clsVal = Number(document.getElementById('trueLabel').value);
  fd.append('class_id', String(clsVal));
  fd.append('start_sec', document.getElementById('startSec').value);
  fd.append('end_sec', document.getElementById('endSec').value);
  fd.append('ball_box_scale', document.getElementById('ballBoxScale').value);

  let effFoulF = pinnedFoulFrame;
  let effNoFoulF = pinnedNoFoulFrame;
  const autoRow = document.getElementById('autoNegWhistleRow');
  const autoCb = document.getElementById('autoNegWhistleCb');
  if (
    (clsVal === 1 || clsVal === 2) &&
    effFoulF !== null &&
    effNoFoulF === null &&
    autoRow &&
    autoRow.style.display !== 'none' &&
    autoCb &&
    autoCb.checked &&
    currentRuling &&
    typeof currentRuling.whistle_frame_idx === 'number'
  ) {
    effNoFoulF = currentRuling.whistle_frame_idx;
  }

  if (effFoulF !== null) fd.append('foul_frame_idx', String(effFoulF));
  if (effNoFoulF !== null) fd.append('no_foul_frame_idx', String(effNoFoulF));

  try {
    const r = await fetch('/api/add_sample', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.error) {
      msg.innerText = 'ERROR: ' + d.error;
    } else {
      const nSaved = (typeof d.saved_tubes === 'number') ? d.saved_tubes : ((d.saved_tubes || []).length || 1);
      msg.innerText = `Saved (+${nSaved} tube${nSaved > 1 ? 's' : ''}) · Dataset: ${d.stats.total_tubes} tubes`;
    }
    refreshStatus();
  } catch (err) {
    msg.innerText = 'Failed: ' + err;
  }
}

/* ================= TAB 2: OFFICIAL FINE-TUNE & CALIBRATION LAB ================= */
let baseDataPollTimer = null;
async function buildBaseDataset() {
  const btn = document.getElementById('buildBaseBtn');
  const stEl = document.getElementById('baseBuildStatus');
  const targetClips = Number(document.getElementById('baseTargetClips').value || 360);
  btn.disabled = true;
  stEl.style.display = 'block';
  stEl.innerText = `INITIALIZING ${targetClips} BALANCED NBA BASE CLIPS...`;

  try {
    const r = await fetch('/api/build_base_dataset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_clips: targetClips, replay_quality: 'hd' })
    });
    const d = await r.json();
    if (d.error) {
      stEl.innerText = 'ERROR: ' + d.error;
      btn.disabled = false;
      return;
    }
  } catch (err) {
    stEl.innerText = 'FAILED: ' + err;
    btn.disabled = false;
    return;
  }

  if (baseDataPollTimer) clearInterval(baseDataPollTimer);
  baseDataPollTimer = setInterval(async () => {
    try {
      const sr = await fetch('/api/base_dataset_status');
      const st = await sr.json();
      const pct = Math.round((st.progress || 0) * 100);
      stEl.innerText = `${st.message} (${pct}%)`;
      await refreshStatus();
      if (!st.running) {
        clearInterval(baseDataPollTimer);
        btn.disabled = false;
      }
    } catch (e) {}
  }, 850);
}

async function seedDemoTubes() {
  document.getElementById('tuneStatus').innerText = 'Generating 24 synthetic tubes...';
  await fetch('/api/seed_demo', { method: 'POST' });
  await refreshStatus();
  document.getElementById('tuneStatus').innerText = 'Ready — click Train Model.';
}

function drawLineChart(canvasId, seriesList, yMinFixed, yMaxFixed) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 440, h = cv.clientHeight || 168;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  const ctx = cv.getContext('2d');
  ctx.save(); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padL = 40, padR = 14, padT = 24, padB = 22;
  const pw = w - padL - padR, ph = h - padT - padB;

  ctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
  [0, 0.5, 1].forEach(f => {
    const y = padT + ph * (1 - f);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
  });

  const ptsCount = Math.max(...seriesList.map(s => s.values.length), 0);
  if (ptsCount === 0) {
    ctx.fillStyle = '#64748B';
    ctx.font = '500 11.5px Inter, -apple-system, sans-serif';
    ctx.fillText('Curves appear during training', 18, h / 2 + 4);
    ctx.restore();
    return;
  }

  const allVals = seriesList.flatMap(s => s.values);
  const yMin = (yMinFixed !== null) ? yMinFixed : Math.min(...allVals) * 0.92;
  const yMax = (yMaxFixed !== null) ? yMaxFixed : Math.max(yMin + 0.05, Math.max(...allVals) * 1.08);

  [0, 0.5, 1].forEach(f => {
    const y = padT + ph * (1 - f);
    ctx.fillStyle = '#64748B';
    ctx.font = '700 9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText((yMin + f * (yMax - yMin)).toFixed(2), 4, y + 3);
  });

  let lx = padL;
  seriesList.forEach(s => {
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, 7, 10, 3);
    ctx.fillStyle = '#CBD5E1';
    ctx.font = '700 10px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(s.label, lx + 14, 12);
    lx += ctx.measureText(s.label).width + 26;
  });

  seriesList.forEach(s => {
    if (!s.values.length) return;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    s.values.forEach((v, i) => {
      const x = padL + (ptsCount === 1 ? pw / 2 : (i / (ptsCount - 1)) * pw);
      const y = padT + ph * (1 - (v - yMin) / Math.max(1e-6, yMax - yMin));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    s.values.forEach((v, i) => {
      const x = padL + (ptsCount === 1 ? pw / 2 : (i / (ptsCount - 1)) * pw);
      const y = padT + ph * (1 - (v - yMin) / Math.max(1e-6, yMax - yMin));
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(x, y, 2.8, 0, Math.PI * 2); ctx.fill();
    });
  });
  ctx.restore();
}

function renderConfusionMatrix(cm) {
  if (!Array.isArray(cm) || cm.length !== 3) return;
  const names = ['NO FOUL', 'DEF FOUL', 'OFF CHARGE'];
  const maxVal = Math.max(1, ...cm.flat());
  let html = '<table class="cm-table"><thead><tr><th>TRUE \\ PRED</th>' +
    names.map(n => `<th>${n}</th>`).join('') + '</tr></thead><tbody>';
  for (let r = 0; r < 3; r++) {
    const rowSum = Math.max(1, cm[r].reduce((a, b) => a + b, 0));
    html += `<tr><th>${names[r]}</th>`;
    for (let c = 0; c < 3; c++) {
      const val = cm[r][c];
      const pct = Math.round((val / rowSum) * 100);
      const alpha = 0.12 + 0.58 * (val / maxVal);
      const bg = r === c
        ? `rgba(16, 185, 129, ${alpha.toFixed(2)})`
        : `rgba(244, 63, 94, ${(alpha * 0.72).toFixed(2)})`;
      html += `<td class="cm-cell" style="background:${bg};">${val}<div style="font-size:9.5px;color:#CBD5E1;font-weight:700;">${pct}%</div></td>`;
    }
    html += '</tr>';
  }
  html += '</tbody></table>';
  document.getElementById('cmContainer').innerHTML = html;
}

let tunePollTimer = null;
async function startModelTuning() {
  const btn = document.getElementById('tuneBtn');
  btn.disabled = true;
  document.getElementById('tuneProgFill').style.width = '4%';
  const payload = {
    init_mode: document.getElementById('tuneInit').value,
    backbone_arch: document.getElementById('tuneArch').value,
    backbone_mode: document.getElementById('tuneMode').value,
    epochs: Number(document.getElementById('tuneEpochs').value),
    lr: Number(document.getElementById('tuneLr').value),
    focal_gamma: Number(document.getElementById('tuneGamma').value),
    dropout: Number(document.getElementById('tuneDropout').value),
    save_name: document.getElementById('tuneSaveName').value
  };
  const r = await fetch('/api/tune', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
  });
  const d = await r.json();
  if (d.error) {
    document.getElementById('tuneStatus').innerText = 'ERROR: ' + d.error;
    btn.disabled = false; return;
  }

  tunePollTimer = setInterval(async () => {
    try {
      const sr = await fetch('/api/tune_status');
      const st = await sr.json();
      document.getElementById('tuneStatus').innerText = st.message;
      const totEp = Math.max(1, st.total_epochs || payload.epochs);
      const curEp = st.current_epoch || 0;
      document.getElementById('tuneEpochBadge').innerText = st.running ? `Epoch ${curEp}/${totEp}` : 'Done';
      document.getElementById('tuneProgFill').style.width = `${Math.round((curEp / totEp) * 100)}%`;

      const hist = st.history || [];
      if (hist.length) {
        drawLineChart('lossCanvas', [
          { label: 'TRAIN', color: '#38BDF8', values: hist.map(h => h.train_loss) },
          { label: 'VAL', color: '#F59E0B', values: hist.map(h => h.val_loss) }
        ], 0.0, null);
        drawLineChart('f1Canvas', [
          { label: 'MACRO-F1', color: '#06B6D4', values: hist.map(h => h.val_macro_f1) },
          { label: 'BAL-ACC', color: '#C084FC', values: hist.map(h => h.val_balanced_acc ?? h.val_acc) },
          { label: 'VAL-ACC', color: '#22C55E', values: hist.map(h => h.val_acc) }
        ], 0.0, 1.02);

        const latest = (st.last_result && st.last_result.best_metrics) ? st.last_result.best_metrics : hist[hist.length - 1];
        if (latest) {
          if (typeof latest.val_acc === 'number') {
            document.getElementById('tuneMetricAcc').innerText = `${(latest.val_acc * 100).toFixed(1)}%`;
          }
          if (typeof latest.val_macro_f1 === 'number') {
            document.getElementById('tuneMetricF1').innerText = latest.val_macro_f1.toFixed(3);
          }
          const bal = latest.val_balanced_acc ?? latest.val_acc;
          if (typeof bal === 'number') {
            document.getElementById('tuneMetricBal').innerText = `${(bal * 100).toFixed(1)}%`;
          }
          if (st.last_result && typeof st.last_result.calibrated_temperature === 'number') {
            document.getElementById('tuneMetricTemp').innerText = st.last_result.calibrated_temperature.toFixed(3);
          }
          if (latest.confusion_matrix) renderConfusionMatrix(latest.confusion_matrix);
        }
      }

      if (st.last_result) {
        document.getElementById('tuneJson').innerText = JSON.stringify(st.last_result, null, 2);
        document.getElementById('tuneJsonDrawer').style.display = 'block';
      }
      if (!st.running) {
        clearInterval(tunePollTimer);
        tunePollTimer = null;
        btn.disabled = false;
        document.getElementById('tuneProgFill').style.width = st.error ? '0%' : '100%';
        if (st.saved_name) refreshStatus(st.saved_name);
      }
    } catch (e) {}
  }, 600);
}

window.addEventListener('resize', () => {
  drawTimeline();
});
renderCameraMatrix();
drawTimeline();
drawLineChart('lossCanvas', [], 0, 1);
drawLineChart('f1Canvas', [], 0, 1);
updateBezelTelemetry();
refreshStatus();
</script>
</body>
</html>
"""


def _build_tornado_studio_application(default_checkpoint: Optional[str] = None) -> Any:
    import tornado.web

    ensure_data_directories()
    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    prof_preview = get_hardware_profile("auto")

    def _resolve_clip_from_request(handler: Any) -> Tuple[Path, Optional[str], str, str]:
        """Resolve `(video_path, clip_id, clip_label, source_url)` from multipart upload, `clip_id`, or `sample_key`."""
        files = handler.request.files.get("video")
        if files:
            f_info = files[0]
            cid, path, label = _get_or_store_uploaded_clip(f_info["filename"], f_info["body"])
            return path, cid, label, f"/uploads/{path.name}"

        clip_id = handler.get_body_argument("clip_id", "").strip()
        if clip_id:
            found = _resolve_cached_upload(clip_id)
            if found is not None:
                return found[0], clip_id, found[1], f"/uploads/{found[0].name}"

        sample_key = handler.get_body_argument("sample_key", "").strip()
        if sample_key:
            samples = _discover_sample_clips()
            sp = samples.get(sample_key)
            if sp is not None and Path(sp["path"]).exists():
                return Path(sp["path"]), None, str(sp["filename"]), str(sp["url"])

        raise FileNotFoundError("No video file uploaded or valid sample clip selected.")

    class IndexHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.set_header("Cache-Control", "no-store")
            self.write(_LOCAL_STUDIO_HTML)

    class StatusHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            ckpt_p = select_default_checkpoint(
                prof_preview,
                Path(default_checkpoint) if default_checkpoint else None,
            )
            samples_public = [
                {k: v for k, v in item.items() if k != "path"}
                for item in _discover_sample_clips().values()
            ]
            self.write(
                json.dumps(
                    {
                        "status": "ok",
                        "profile": prof_preview.name,
                        "device_label": prof_preview.device_label,
                        "sys_ram_gb": prof_preview.sys_ram_gb,
                        "vram_gb": prof_preview.vram_gb,
                        "checkpoint_loaded": ckpt_p is not None,
                        "checkpoint_name": ckpt_p.name if ckpt_p is not None else "none",
                        "checkpoints": _checkpoint_choices(default_checkpoint),
                        "checkpoint_details": _inspect_checkpoint_summaries(),
                        "tubes_stats": get_tubes_dataset_stats(TUBES_DIR),
                        "samples": samples_public,
                    }
                )
            )

    class SamplesListHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            samples_public = [
                {k: v for k, v in item.items() if k != "path"}
                for item in _discover_sample_clips().values()
            ]
            self.write(json.dumps({"samples": samples_public}))

    class SampleVideoHandler(tornado.web.StaticFileHandler):
        """Byte-range HTTP video streaming for whitelisted sample clips."""

        def initialize(self) -> None:  # type: ignore[override]
            super().initialize(path=str(PROJECT_ROOT))

        @classmethod
        def get_absolute_path(cls, root: str, path: str) -> str:
            key = path.strip("/")
            sp = _discover_sample_clips().get(key)
            if sp is None:
                return str(Path(root) / "__missing_sample__.mp4")
            return str(sp["path"])

        def validate_absolute_path(self, root: str, absolute_path: str) -> Optional[str]:
            target = Path(absolute_path)
            if not target.is_file():
                raise tornado.web.HTTPError(404, "Sample video not found")
            return str(target)

    class FetchDemoClipHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            loop = asyncio.get_running_loop()
            clip_p = await loop.run_in_executor(None, ensure_demo_test_clip)
            if clip_p is None or not clip_p.exists():
                self.set_status(404)
                self.write(json.dumps({"error": "Could not fetch demo clip (offline and no local clips)."}))
                return
            samples = _discover_sample_clips()
            matched = next(
                ({k: v for k, v in s.items() if k != "path"} for s in samples.values() if Path(s["path"]) == clip_p.resolve()),
                None,
            )
            self.write(json.dumps({"ok": True, "sample": matched}))

    class EvalProgressHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            job_id = self.get_query_argument("job_id", "")
            self.write(json.dumps(_get_eval_progress(job_id)))

    class EvaluateHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            job_id = self.get_body_argument("job_id", "").strip()
            try:
                tmp_in, clip_id, clip_label, source_url = _resolve_clip_from_request(self)
            except FileNotFoundError as exc:
                self.set_status(400)
                self.write(json.dumps({"error": str(exc)}))
                return

            ckpt_choice = self.get_body_argument("checkpoint", default_checkpoint or "auto")
            profile_choice = self.get_body_argument("profile", "auto")
            detector_choice = self.get_body_argument("detector", "basketball_yolo11s")
            start_sec = float(self.get_body_argument("start_sec", "0") or 0.0)
            end_sec = float(self.get_body_argument("end_sec", "0") or 0.0)
            sensitivity = float(
                self.get_body_argument("sensitivity", str(DEFAULT_WHISTLE_SENSITIVITY))
                or DEFAULT_WHISTLE_SENSITIVITY
            )
            cb_bias = float(self.get_body_argument("charge_block_bias", "0.0") or 0.0)
            temp_val = float(self.get_body_argument("temperature", "0.0") or 0.0)
            ball_box_scale = float(self.get_body_argument("ball_box_scale", "1.0") or 1.0)
            ball_box_on = self.get_body_argument("ball_box_on", "1") == "1"
            spot_on = self.get_body_argument("spot_on", "1") == "1"
            hud_on = self.get_body_argument("hud_on", "1") == "1"
            play_speed = float(self.get_body_argument("playback_speed", "1.0") or 1.0)

            _set_eval_progress(job_id, 0.06, "Loading AI Referee weights & tracker...", running=True)

            def _run_sync() -> Dict[str, Any]:
                engine = _get_cached_engine(profile_choice, detector_choice, ckpt_choice)
                out_name = f"web_{uuid.uuid4().hex[:8]}_ai_ref.mp4"
                out_path = ANNOTATED_DIR / out_name
                ruling = engine.evaluate_video(
                    video_path=tmp_in,
                    render_annotated=True,
                    output_video_path=out_path,
                    foul_sensitivity=sensitivity,
                    charge_block_bias=cb_bias,
                    temperature_override=(temp_val if temp_val > 0.05 else None),
                    start_sec=start_sec,
                    end_sec=end_sec,
                    ball_box_scale=ball_box_scale,
                    show_ball_box=ball_box_on,
                    show_ball_spotlight=spot_on,
                    show_hud=hud_on,
                    playback_speed=play_speed,
                    progress_callback=(lambda frac, msg: _set_eval_progress(job_id, frac, msg, running=True)),
                )
                return {"out_name": out_name, "ruling": ruling.to_dict()}

            try:
                loop = asyncio.get_running_loop()
                out = await loop.run_in_executor(None, _run_sync)
                _set_eval_progress(job_id, 1.0, "Complete", running=False)
                r_dict = out["ruling"]
                self.write(
                    json.dumps(
                        {
                            "banner_html": _format_ruling_markdown(r_dict),
                            "video_url": f"/annotated/{out['out_name']}",
                            "source_url": source_url,
                            "clip_id": clip_id,
                            "clip_label": clip_label,
                            "ruling": r_dict,
                        }
                    )
                )
            except Exception as exc:
                _set_eval_progress(job_id, 1.0, f"Error: {exc}", running=False)
                logger.exception("Web evaluation failed")
                self.set_status(500)
                self.write(json.dumps({"error": str(exc)}))

    class AddSampleHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            try:
                tmp_in, _, _, _ = _resolve_clip_from_request(self)
            except FileNotFoundError as exc:
                self.set_status(400)
                self.write(json.dumps({"error": str(exc)}))
                return

            cls_id = int(self.get_body_argument("class_id", "1"))
            start_sec = float(self.get_body_argument("start_sec", "0") or 0.0)
            end_sec = float(self.get_body_argument("end_sec", "0") or 0.0)
            ball_box_scale = float(self.get_body_argument("ball_box_scale", "1.0") or 1.0)
            foul_f_raw = self.get_body_argument("foul_frame_idx", "").strip()
            nofoul_f_raw = self.get_body_argument("no_foul_frame_idx", "").strip()
            foul_frame_idx = (
                int(float(foul_f_raw))
                if foul_f_raw not in ("", "null", "none", "undefined") and int(float(foul_f_raw)) >= 0
                else None
            )
            no_foul_frame_idx = (
                int(float(nofoul_f_raw))
                if nofoul_f_raw not in ("", "null", "none", "undefined") and int(float(nofoul_f_raw)) >= 0
                else None
            )

            def _add_sync() -> Dict[str, Any]:
                engine = _get_cached_engine("auto", "basketball_yolo11s", default_checkpoint)
                cached_tr = engine.get_cached_tracking(tmp_in, start_sec, end_sec, ball_box_scale)
                cached_tt = engine.get_cached_track_and_peak_tube(tmp_in, start_sec, end_sec, ball_box_scale)
                return add_labeled_clip_for_tuning(
                    video_path=tmp_in,
                    class_id=cls_id,
                    profile=engine.profile,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    ball_box_scale=ball_box_scale,
                    foul_frame_idx=foul_frame_idx,
                    no_foul_frame_idx=no_foul_frame_idx,
                    shared_tracker=engine.tracker,
                    cached_tracking=cached_tr,
                    cached_track_and_tube=cached_tt,
                )

            try:
                loop = asyncio.get_running_loop()
                res = await loop.run_in_executor(None, _add_sync)
                self.write(json.dumps(res))
            except Exception as exc:
                self.set_status(500)
                self.write(json.dumps({"error": str(exc)}))

    class BuildBaseDatasetHandler(tornado.web.RequestHandler):
        def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            with _BASE_DATA_LOCK:
                if _BASE_DATA_STATE["running"]:
                    self.set_status(409)
                    self.write(json.dumps({"error": "Base dataset build is already running."}))
                    return
                body_params = json.loads(self.request.body.decode("utf-8") or "{}")
                target_clips = int(body_params.get("target_clips") or 360)
                replay_quality = str(body_params.get("replay_quality") or "hd")
                _BASE_DATA_STATE["running"] = True
                _BASE_DATA_STATE["progress"] = 0.03
                _BASE_DATA_STATE["error"] = None
                _BASE_DATA_STATE["message"] = f"Initializing balanced real NBA base dataset ({target_clips} clips)..."

            def _bg_build() -> None:
                try:
                    prof = get_hardware_profile("auto")
                    configure_runtime_environment(prof)

                    def _on_prog(frac: float, msg: str) -> None:
                        _BASE_DATA_STATE["progress"] = round(float(frac), 3)
                        _BASE_DATA_STATE["message"] = msg

                    res = prepare_base_tuning_dataset(
                        profile=prof,
                        target_clips=target_clips,
                        replay_quality=replay_quality,
                        tubes_dir=TUBES_DIR,
                        raw_dir=RAW_DIR,
                        progress_callback=_on_prog,
                    )
                    _BASE_DATA_STATE["last_result"] = res
                    _BASE_DATA_STATE["progress"] = 1.0
                    st = res["stats"]
                    _BASE_DATA_STATE["message"] = (
                        f"Base NBA dataset ready! {st['total_tubes']} active tubes "
                        f"({st['real_base_tubes']} real NBA base + {st['user_tubes']} user-taught)."
                    )
                except Exception as exc:
                    logger.exception("Base dataset build failed")
                    _BASE_DATA_STATE["error"] = str(exc)
                    _BASE_DATA_STATE["message"] = f"Base dataset error: {exc}"
                finally:
                    with _BASE_DATA_LOCK:
                        _BASE_DATA_STATE["running"] = False

            threading.Thread(target=_bg_build, daemon=True).start()
            self.write(json.dumps({"started": True}))

    class BaseDatasetStatusHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            self.write(json.dumps(_BASE_DATA_STATE))

    class SeedDemoHandler(tornado.web.RequestHandler):
        async def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            loop = asyncio.get_running_loop()
            cnt = await loop.run_in_executor(
                None,
                lambda: generate_synthetic_demo_tubes(num_samples_per_class=8, output_dir=TUBES_DIR),
            )
            self.write(json.dumps({"created": cnt, "stats": get_tubes_dataset_stats(TUBES_DIR)}))

    class TuneHandler(tornado.web.RequestHandler):
        def post(self) -> None:
            self.set_header("Content-Type", "application/json")
            with _TUNE_LOCK:
                if _TUNE_STATE["running"]:
                    self.set_status(409)
                    self.write(json.dumps({"error": "A tuning run is already in progress."}))
                    return
                params = json.loads(self.request.body.decode("utf-8") or "{}")
                epochs_req = int(params.get("epochs") or 8)
                _TUNE_STATE["running"] = True
                _TUNE_STATE["error"] = None
                _TUNE_STATE["current_epoch"] = 0
                _TUNE_STATE["total_epochs"] = epochs_req
                _TUNE_STATE["history"] = []
                _TUNE_STATE["last_result"] = None
                _TUNE_STATE["saved_name"] = None
                _TUNE_STATE["elapsed_sec"] = 0.0
                _TUNE_STATE["message"] = "Initializing model & action-tube dataset..."

            def _bg_train() -> None:
                t_start = time.perf_counter()
                try:
                    arch = str(params.get("backbone_arch") or "swin3d_s")
                    bmode = str(params.get("backbone_mode") or "frozen_cached")
                    epochs = int(params.get("epochs") or 14)
                    lr = float(params.get("lr") or 2.8e-4)
                    gamma = float(params.get("focal_gamma") or 1.35)
                    drop = float(params.get("dropout") or 0.40)
                    max_samples = int(params.get("max_samples") or 0)
                    raw_name = Path(str(params.get("save_name") or "tuned_ai_ref.pt").strip()).name
                    if not raw_name.endswith(".pt"):
                        raw_name += ".pt"

                    prof = get_hardware_profile("auto", backbone_arch=arch)
                    configure_runtime_environment(prof)

                    stats = get_tubes_dataset_stats(TUBES_DIR)
                    if max_samples == 0 and stats.get("real_base_tubes", 0) < 60 and RAW_DIR.exists():
                        local_mp4s = list(RAW_DIR.rglob("*.mp4"))
                        if len(local_mp4s) >= 12:
                            _TUNE_STATE["message"] = "Expanding real NBA base dataset from local data/raw/ clips..."
                            prepare_base_tuning_dataset(
                                profile=prof,
                                target_clips=180,
                                replay_quality="hd",
                                tubes_dir=TUBES_DIR,
                                raw_dir=RAW_DIR,
                                download_missing=False,
                                progress_callback=lambda _f, m: _TUNE_STATE.update({"message": m}),
                            )
                            stats = get_tubes_dataset_stats(TUBES_DIR)

                    if stats["total_tubes"] < 3:
                        _TUNE_STATE["message"] = "No tubes found — generating synthetic 3-class tubes first..."
                        generate_synthetic_demo_tubes(num_samples_per_class=8, output_dir=TUBES_DIR)

                    init_ckpt = select_default_checkpoint(prof) if params.get("init_mode") == "warm" else None

                    def _on_epoch(rec: Dict[str, Any]) -> None:
                        _TUNE_STATE["current_epoch"] = int(rec["epoch"])
                        _TUNE_STATE["total_epochs"] = int(rec["total_epochs"])
                        _TUNE_STATE["history"] = [*_TUNE_STATE["history"], rec]
                        _TUNE_STATE["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
                        _TUNE_STATE["message"] = (
                            f"Epoch {rec['epoch']}/{rec['total_epochs']} | "
                            f"Train Loss: {rec['train_loss']:.4f} | Val Acc: {rec['val_acc'] * 100:.1f}% | "
                            f"Val Macro-F1: {rec['val_macro_f1']:.3f}"
                        )
                        _TUNE_STATE["last_result"] = rec

                    out = train_ai_referee(
                        profile=prof,
                        tubes_dir=TUBES_DIR,
                        checkpoint_path=WEIGHTS_DIR / raw_name,
                        local_lite_path=None,
                        init_from_checkpoint=init_ckpt,
                        epochs=epochs,
                        learning_rate=lr,
                        backbone_arch=arch,
                        backbone_mode=bmode,
                        focal_gamma=gamma,
                        dropout=drop,
                        max_samples=max_samples,
                        progress_callback=_on_epoch,
                    )
                    _invalidate_engine_cache()
                    bm = out["best_metrics"]
                    _TUNE_STATE["last_result"] = out
                    _TUNE_STATE["history"] = out.get("history", _TUNE_STATE["history"])
                    _TUNE_STATE["saved_name"] = raw_name
                    _TUNE_STATE["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
                    _TUNE_STATE["message"] = (
                        f"Completed in {_TUNE_STATE['elapsed_sec']:.1f}s! Saved weights/{raw_name} "
                        f"(Best Acc: {bm.get('val_acc', 0) * 100:.1f}%, Macro-F1: {bm.get('val_macro_f1', 0):.3f}) — active in Tab 1!"
                    )
                except Exception as exc:
                    logger.exception("Background tuning failed")
                    _TUNE_STATE["error"] = str(exc)
                    _TUNE_STATE["message"] = f"Tuning error: {exc}"
                finally:
                    with _TUNE_LOCK:
                        _TUNE_STATE["running"] = False

            threading.Thread(target=_bg_train, daemon=True).start()
            self.write(json.dumps({"started": True}))

    class TuneStatusHandler(tornado.web.RequestHandler):
        def get(self) -> None:
            self.set_header("Content-Type", "application/json")
            self.write(json.dumps(_TUNE_STATE))

    return tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/status", StatusHandler),
            (r"/api/samples", SamplesListHandler),
            (r"/api/fetch_demo_clip", FetchDemoClipHandler),
            (r"/api/eval_progress", EvalProgressHandler),
            (r"/api/evaluate", EvaluateHandler),
            (r"/api/add_sample", AddSampleHandler),
            (r"/api/build_base_dataset", BuildBaseDatasetHandler),
            (r"/api/base_dataset_status", BaseDatasetStatusHandler),
            (r"/api/seed_demo", SeedDemoHandler),
            (r"/api/tune", TuneHandler),
            (r"/api/tune_status", TuneStatusHandler),
            (r"/samples/(.*)", SampleVideoHandler),
            (r"/uploads/(.*)", tornado.web.StaticFileHandler, {"path": str(_UPLOAD_DIR)}),
            (r"/annotated/(.*)", tornado.web.StaticFileHandler, {"path": str(ANNOTATED_DIR)}),
        ]
    )


def _launch_studio_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    default_checkpoint: Optional[str] = None,
    open_browser: bool = True,
    non_blocking: bool = False,
) -> str:
    """Launch the AI Referee Studio Tornado server (blocking on CLI, background daemon in Colab/Jupyter)."""
    global _BG_SERVER_INFO
    import tornado.httpserver

    app = _build_tornado_studio_application(default_checkpoint=default_checkpoint)
    prof_preview = get_hardware_profile("auto")
    ckpt_p = select_default_checkpoint(prof_preview)
    ckpt_msg = ckpt_p.name if ckpt_p is not None else "Pretrained Baseline"

    if non_blocking:
        with _BG_SERVER_LOCK:
            if _BG_SERVER_INFO is not None:
                url = str(_BG_SERVER_INFO["url"])
                actual_port = int(_BG_SERVER_INFO["port"])
            else:
                actual_port = _find_available_port(host, port)
                url_host = "127.0.0.1" if host == "0.0.0.0" else host
                url = f"http://{url_host}:{actual_port}"
                ready_evt = threading.Event()

                def _bg_loop() -> None:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    server = tornado.httpserver.HTTPServer(app, max_buffer_size=512 * 1024 * 1024)
                    server.listen(actual_port, address=host)
                    ready_evt.set()
                    loop.run_forever()

                t = threading.Thread(target=_bg_loop, daemon=True, name="ai-ref-studio-server")
                t.start()
                ready_evt.wait(timeout=5.0)
                _BG_SERVER_INFO = {"port": actual_port, "url": url, "thread": t}

        logger.info("AI Referee Studio running in background at %s | Model: %s | Device: %s", url, ckpt_msg, prof_preview.device_label)
        if is_running_in_colab():
            try:
                from google.colab import output as colab_output  # type: ignore[import-not-found]
                from IPython.display import HTML, display

                proxy_url = colab_output.eval_js(f"google.colab.kernel.proxyPort({actual_port})")
                display(
                    HTML(
                        f"<div style='margin:8px 0 12px 0;padding:12px 16px;border-radius:10px;"
                        f"background:#101829;border:1px solid #2b4470;color:#e2e8f0;font-family:system-ui,sans-serif;'>"
                        f"<b>AI Referee Studio Live on Colab:</b> "
                        f"<a href='{proxy_url}' target='_blank' style='color:#38bdf8;font-weight:700;'>"
                        f"Open Full-Screen Studio in New Tab &rarr;</a></div>"
                    )
                )
                colab_output.serve_kernel_port_as_iframe(actual_port, height=860)
                return str(proxy_url)
            except Exception as exc:
                logger.debug("Colab iframe proxy fallback (%s)", exc)
        return url

    actual_port = _find_available_port(host, port)
    url_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{url_host}:{actual_port}"

    async def _serve_forever() -> None:
        server = tornado.httpserver.HTTPServer(app, max_buffer_size=512 * 1024 * 1024)
        server.listen(actual_port, address=host)
        logger.info("AI Referee Studio live at %s | Model: %s | Device: %s", url, ckpt_msg, prof_preview.device_label)
        if open_browser and not is_running_in_colab():
            try:
                webbrowser.open(url)
            except Exception:
                pass
        await asyncio.Event().wait()

    try:
        asyncio.run(_serve_forever())
    except KeyboardInterrupt:
        logger.info("Shutting down AI Referee Studio.")
    return url


def launch_web_app(
    host: str = "127.0.0.1",
    port: int = 7860,
    share: Optional[bool] = None,
    checkpoint_path: Optional[str] = None,
    open_browser: bool = True,
    non_blocking: Optional[bool] = None,
    prefer_gradio: bool = False,
) -> str:
    """
    Launch the AI Referee Studio Web Interface:
      - Uses the unified Broadcast VAR Studio server by default (instant startup, zero Gradio/HF version conflicts,
        full interactive contact timeline, side-by-side sync replay, and non-blocking Colab iframe embedding).
      - Uses Gradio only when `prefer_gradio=True` or `share=True` is explicitly requested (with automatic
        fallback to the Studio server if Gradio is unavailable).
    """
    ensure_data_directories()
    in_colab = is_running_in_colab()
    in_notebook = in_colab or ("ipykernel" in sys.modules)
    eff_non_blocking = in_notebook if non_blocking is None else bool(non_blocking)

    if prefer_gradio or (share is True):
        try:
            import gradio as gr

            try:
                gr.close_all()
            except Exception:
                pass
            demo = build_gradio_interface(default_checkpoint=checkpoint_path)
            effective_port = None if in_colab else _find_available_port(host, port)
            _, local_u, share_u = demo.launch(
                server_name=host,
                server_port=effective_port,
                share=bool(share) if share is not None else in_colab,
                inbrowser=(open_browser and not in_notebook),
                prevent_thread_lock=eff_non_blocking,
            )
            return str(share_u or local_u or "")
        except Exception as exc:
            logger.warning("Gradio unavailable (%s); launching built-in AI Referee Studio server instead.", exc)

    return _launch_studio_server(
        host=host,
        port=port,
        default_checkpoint=checkpoint_path,
        open_browser=open_browser,
        non_blocking=eff_non_blocking,
    )
