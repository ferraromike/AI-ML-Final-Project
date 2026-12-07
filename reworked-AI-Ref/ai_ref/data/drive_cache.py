"""Fast Google Drive `.tar` archive caching for preprocessed `.pt` action tubes on Colab."""

from __future__ import annotations

import logging
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

from ai_ref.constants import TUBES_DIR, resolve_path

logger = logging.getLogger("ai_ref.data.drive_cache")

_STREAM_COPY_BUF = 16 * 1024 * 1024  # 16 MiB contiguous chunks prevent Google Drive FUSE syscall stalls


def _is_fuse_mount(path: Path) -> bool:
    s = str(path)
    return s.startswith("/content/drive") or "/MyDrive/" in s


def restore_tubes_from_drive_tar(tar_path: str | Path, tubes_dir: Path = TUBES_DIR) -> int:
    """
    Extract preprocessed `.pt` tubes + `tubes_manifest.json` from a Google Drive `.tar` archive
    onto Colab's fast local SSD (staging via `/tmp` in 16 MiB sequential blocks if mounted on Drive FUSE).
    """
    src_tar = Path(tar_path)
    dest_dir = resolve_path(tubes_dir)
    if not src_tar.exists() or src_tar.stat().st_size < 1024:
        return 0

    dest_dir.mkdir(parents=True, exist_ok=True)
    local_tar = src_tar
    staged_tmp: Path | None = None

    try:
        if _is_fuse_mount(src_tar):
            fd, tmp_name = tempfile.mkstemp(prefix="ai_ref_restore_", suffix=".tar")
            os.close(fd)
            staged_tmp = Path(tmp_name)
            with open(src_tar, "rb") as f_in, open(staged_tmp, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=_STREAM_COPY_BUF)
            local_tar = staged_tmp

        restored = 0
        with tarfile.open(local_tar, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                safe_name = Path(member.name).name
                if not (safe_name.endswith(".pt") or safe_name == "tubes_manifest.json"):
                    continue
                member.name = safe_name
                try:
                    tf.extract(member, path=dest_dir, filter="data")
                except TypeError:
                    tf.extract(member, path=dest_dir)
                if safe_name.endswith(".pt") and "cache" not in safe_name.lower():
                    restored += 1
    finally:
        if staged_tmp is not None:
            staged_tmp.unlink(missing_ok=True)

    logger.info("Restored %d preprocessed action tubes from %s -> %s", restored, src_tar, dest_dir)
    return restored


def save_tubes_to_drive_tar(tar_path: str | Path, tubes_dir: Path = TUBES_DIR) -> int:
    """
    Pack all preprocessed `.pt` tubes + `tubes_manifest.json` onto fast local SSD first,
    then stream-copy in 16 MiB contiguous chunks to `tar_path` so Google Drive FUSE never stalls.
    """
    dest_tar = Path(tar_path)
    src_dir = resolve_path(tubes_dir)
    if not src_dir.exists():
        return 0

    pt_files = [f for f in sorted(src_dir.glob("*.pt")) if "cache" not in f.stem.lower() and f.exists()]
    if not pt_files:
        return 0

    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_local_str = tempfile.mkstemp(prefix="ai_ref_pack_", suffix=".tar")
    os.close(fd)
    tmp_local = Path(tmp_local_str)
    tmp_dest = dest_tar.with_suffix(".tar.part")

    try:
        packed = 0
        with tarfile.open(tmp_local, "w") as tf:
            manifest = src_dir / "tubes_manifest.json"
            if manifest.exists():
                tf.add(manifest, arcname="tubes_manifest.json")
            for pt_f in pt_files:
                if pt_f.exists():
                    tf.add(pt_f, arcname=pt_f.name)
                    packed += 1

        if _is_fuse_mount(dest_tar) or tmp_local.stat().st_dev != dest_tar.parent.stat().st_dev:
            with open(tmp_local, "rb") as f_in, open(tmp_dest, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=_STREAM_COPY_BUF)
            tmp_dest.replace(dest_tar)
        else:
            tmp_local.replace(dest_tar)
    finally:
        tmp_local.unlink(missing_ok=True)
        tmp_dest.unlink(missing_ok=True)

    logger.info("Archived %d tubes into cache -> %s", packed, dest_tar)
    return packed
