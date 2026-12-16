"""Connection-pooled HTTP session, BOM-safe JSON decoding, and atomic MP4 downloader."""

from __future__ import annotations

import csv
import json
import logging
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    HAS_REQUESTS = True
except ImportError:
    requests = None  # type: ignore[assignment]
    HAS_REQUESTS = False

logger = logging.getLogger("ai_ref.scrapers.http")
logging.getLogger("urllib3").setLevel(logging.ERROR)
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)

OFFICIAL_NBA_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, application/xhtml+xml, */*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://official.nba.com/",
    "Connection": "keep-alive",
}


class _StdlibResponse:
    """Minimal requests.Response-compatible wrapper around urllib for zero-dep environments."""

    def __init__(self, status_code: int, content: bytes, stream_handle: Any = None) -> None:
        self.status_code = status_code
        self.content = content
        self._stream_handle = stream_handle

    @property
    def text(self) -> str:
        return self.content.decode("utf-8-sig", errors="replace")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise OSError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 65536):
        if self._stream_handle is not None:
            while True:
                chunk = self._stream_handle.read(chunk_size)
                if not chunk:
                    break
                yield chunk
        else:
            for idx in range(0, len(self.content), chunk_size):
                yield self.content[idx : idx + chunk_size]

    def __enter__(self) -> "_StdlibResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._stream_handle is not None:
            try:
                self._stream_handle.close()
            except Exception:
                pass


class _StdlibSession:
    def get(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, Any]] = None,
        timeout: Union[int, float, Tuple[float, float]] = 15,
        stream: bool = False,
    ) -> _StdlibResponse:
        if params:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{urllib.parse.urlencode(params)}"
        clean_headers = dict(headers or {})
        clean_headers.pop("Accept-Encoding", None)
        req = urllib.request.Request(url, headers=clean_headers, method="GET")
        eff_timeout = float(timeout[1] if isinstance(timeout, tuple) else timeout)
        resp = urllib.request.urlopen(req, timeout=eff_timeout)
        status = getattr(resp, "status", 200)
        if stream:
            return _StdlibResponse(status, b"", stream_handle=resp)
        payload = resp.read()
        resp.close()
        return _StdlibResponse(status, payload)


def build_http_session(retries: int = 1, backoff_factor: float = 0.25, pool_maxsize: int = 24) -> Any:
    """Create a retry-enabled keep-alive HTTP session."""
    if not HAS_REQUESTS or requests is None:
        return _StdlibSession()
    session = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def decode_json_bom_safe(raw_bytes: bytes) -> Any:
    """Decode JSON payloads that may begin with an unannounced UTF-8 BOM (`\\xef\\xbb\\xbf`)."""
    return json.loads(raw_bytes.decode("utf-8-sig", errors="replace").strip())


def normalize_game_id(raw_game_id: Any) -> str:
    """Zero-pad numeric NBA game IDs to standard 10-digit strings (e.g. '0022600196')."""
    digits = re.sub(r"\D", "", str(raw_game_id or ""))
    return digits.zfill(10) if digits else "0000000000"


def download_video_file(
    session: Any,
    mp4_url: str,
    dest_path: Path,
    timeout: int = 12,
    min_bytes: int = 10_240,
    max_wall_sec: float = 25.0,
    allow_sd_fallback: bool = False,
) -> bool:
    """Atomically stream-download an MP4 video clip with strict connect/read AND total wall-clock deadlines."""
    if dest_path.exists() and dest_path.stat().st_size >= min_bytes:
        return True
    if not mp4_url:
        return False

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(".mp4.part")
    urls_to_try = [mp4_url]
    if allow_sd_fallback and "_1280x720.mp4" in mp4_url:
        urls_to_try.append(mp4_url.replace("_1280x720.mp4", "_320x180.mp4"))

    req_timeout = (min(5.0, float(timeout)), float(timeout))
    for cand_url in urls_to_try:
        t0 = time.monotonic()
        try:
            with session.get(cand_url, headers=OFFICIAL_NBA_HEADERS, stream=True, timeout=req_timeout) as resp:
                resp.raise_for_status()
                with open(part_path, "wb") as handle:
                    for chunk in resp.iter_content(chunk_size=131072):
                        if (time.monotonic() - t0) > max_wall_sec:
                            raise TimeoutError(f"Exceeded {max_wall_sec:.0f}s wall-clock limit for {cand_url}")
                        if chunk:
                            handle.write(chunk)
            if part_path.exists() and part_path.stat().st_size >= min_bytes:
                part_path.replace(dest_path)
                return True
        except Exception as exc:
            logger.debug("Download failed for %s: %s", cand_url, exc)
        part_path.unlink(missing_ok=True)
    return False


def write_rows_to_csv(csv_path: Path, columns: Iterable[str], rows: List[Dict[str, Any]]) -> None:
    """Write metadata dictionaries cleanly to UTF-8 CSV."""
    col_list = list(columns)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=col_list, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in col_list})
