"""Fast Google Drive `.tar` archive caching for preprocessed `.pt` action tubes on Colab."""

from __future__ import annotations

import logging
import tarfile
from pathlib import Path

from ai_ref.constants import TUBES_DIR, resolve_path

logger = logging.getLogger("ai_ref.data.drive_cache")


def restore_tubes_from_drive_tar(tar_path: str | Path, tubes_dir: Path = TUBES_DIR) -> int:
    """
    Extract preprocessed `.pt` tubes + `tubes_manifest.json` from a Google Drive `.tar` archive
    onto Colab's fast local SSD in ~5 seconds (avoiding slow Google Drive FUSE per-file I/O
    and skipping 15+ minutes of re-scraping/re-preprocessing across sessions).
    """
    src_tar = Path(tar_path)
    dest_dir = resolve_path(tubes_dir)
    if not src_tar.exists() or src_tar.stat().st_size < 1024:
        return 0

    dest_dir.mkdir(parents=True, exist_ok=True)
    restored = 0
    with tarfile.open(src_tar, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            safe_name = Path(member.name).name
            if not (safe_name.endswith(".pt") or safe_name == "tubes_manifest.json"):
                continue
            member.name = safe_name
            tf.extract(member, path=dest_dir)
            if safe_name.endswith(".pt") and "cache" not in safe_name.lower():
                restored += 1

    logger.info("Restored %d preprocessed action tubes from %s -> %s", restored, src_tar, dest_dir)
    return restored


def save_tubes_to_drive_tar(tar_path: str | Path, tubes_dir: Path = TUBES_DIR) -> int:
    """Pack all preprocessed `.pt` tubes + `tubes_manifest.json` into a single `.tar` file on Drive."""
    dest_tar = Path(tar_path)
    src_dir = resolve_path(tubes_dir)
    if not src_dir.exists():
        return 0

    pt_files = [f for f in sorted(src_dir.glob("*.pt")) if "cache" not in f.stem.lower()]
    if not pt_files:
        return 0

    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dest_tar.with_suffix(".tar.part")
    with tarfile.open(tmp_tar, "w") as tf:
        manifest = src_dir / "tubes_manifest.json"
        if manifest.exists():
            tf.add(manifest, arcname="tubes_manifest.json")
        for pt_f in pt_files:
            tf.add(pt_f, arcname=pt_f.name)

    tmp_tar.replace(dest_tar)
    logger.info("Archived %d tubes into Google Drive cache -> %s", len(pt_files), dest_tar)
    return len(pt_files)
