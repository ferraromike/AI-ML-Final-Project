"""Hardware profile auto-detection tuned for Normal-RAM (~12.7 GB) Colab T4, High-RAM GPUs, and Local-Lite."""

from __future__ import annotations

import gc
import logging
import os
import sys
import urllib.request
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import torch

from ai_ref.constants import (
    BASKETBALL_YOLO_FILENAME,
    BASKETBALL_YOLO_HF_URL,
    COLAB_T4_TUBE_SIZE,
    DEFAULT_TUBE_FRAMES,
    LOCAL_LITE_TUBE_SIZE,
    PROJECT_ROOT,
    WEIGHTS_DIR,
)

logger = logging.getLogger("ai_ref.profiles")

ProfileName = Literal["auto", "colab-t4", "local-lite"]


def detect_system_ram_gb() -> float:
    """Detect total host system RAM in GiB across Linux/Colab (including cgroup limits), macOS, and Windows."""
    # Check Linux cgroup v2 / v1 memory limits first (accurate inside containerized Colab / Docker runtimes)
    for cgroup_path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            p = Path(cgroup_path)
            if p.exists():
                raw = p.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    lim_bytes = int(raw)
                    # Ignore unlimited sentinels (> 1 TiB)
                    if 512 * (1024**2) <= lim_bytes <= 1024 * (1024**3):
                        cgroup_gb = lim_bytes / (1024**3)
                        try:
                            import psutil

                            host_gb = psutil.virtual_memory().total / (1024**3)
                            return round(min(host_gb, cgroup_gb), 1)
                        except Exception:
                            return round(cgroup_gb, 1)
        except Exception:
            pass

    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024**3), 1)
    except Exception:
        pass
    return 12.0


def release_gpu_memory() -> None:
    """Force Python GC and release cached CUDA / MPS allocator blocks between pipeline stages."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass


@dataclass(frozen=True)
class HardwareProfile:
    """Execution configuration budgeted safely for Normal-RAM Colab T4 (~12.7 GB), High-RAM GPUs, or Local-Lite."""

    name: str
    device: str
    device_label: str
    sys_ram_gb: float
    vram_gb: float
    high_ram: bool
    is_colab: bool
    amp_fp16: bool
    amp_dtype_name: str  # 'bfloat16' | 'float16' | 'float32'

    # Basketball Detector + Pose batching & bounded streaming parameters
    detector_mode: str  # 'basketball_yolo11s' | 'yolo11n'
    yolo_model_name: str
    pose_model_name: str
    yolo_imgsz: int
    yolo_batch_size: int         # Per-step GPU YOLO batch (48 on Normal-RAM T4, 96 High-RAM T4, 160 L4/A100)
    pose_batch_size: int         # Per-step GPU Pose batch (64 on Normal-RAM T4, 160 High-RAM T4, 256 L4/A100)
    preprocess_chunk_clips: int  # Bounded clips decoded per chunk (< 1.2 GB RAM on Normal-RAM T4)
    decode_workers: int          # Parallel CPU OpenCV video decoder threads
    scan_fps: float
    max_live_play_sec: float

    # Spatiotemporal Backbone (`swin3d_s` default; `r2plus1d_18` supported)
    backbone_arch: str
    tube_frames: int
    tube_size: int
    inference_windows: int
    max_train_views: int         # Max camera views per play in VARS multi-view bag
    quantize_cpu: bool

    # Training defaults
    backbone_mode: str  # 'partial_finetune' | 'full_finetune' | 'frozen_cached'
    batch_size: int
    accum_steps: int
    learning_rate: float
    backbone_lr_scale: float
    epochs: int
    num_workers: int
    opencv_threads: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def resolve_yolo_weights(self, allow_download: bool = True) -> str:
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

        if self.detector_mode == "basketball_yolo11s":
            bball_dest = WEIGHTS_DIR / BASKETBALL_YOLO_FILENAME
            if bball_dest.exists() and bball_dest.stat().st_size > 1_000_000:
                return str(bball_dest)
            if allow_download:
                part_path = bball_dest.with_suffix(".pt.part")
                try:
                    logger.info("Downloading Basketball-Fine-Tuned YOLO11s -> %s ...", bball_dest)
                    urllib.request.urlretrieve(BASKETBALL_YOLO_HF_URL, str(part_path))
                    if part_path.exists() and part_path.stat().st_size > 1_000_000:
                        part_path.replace(bball_dest)
                        return str(bball_dest)
                except Exception as exc:
                    logger.warning("Could not fetch %s (%s); falling back to local YOLO.", BASKETBALL_YOLO_FILENAME, exc)
                finally:
                    part_path.unlink(missing_ok=True)

        fallback_name = "yolo11n.pt" if self.detector_mode == "basketball_yolo11s" else self.yolo_model_name
        for candidate_dir in (WEIGHTS_DIR, PROJECT_ROOT, PROJECT_ROOT.parent):
            cand = candidate_dir / fallback_name
            if cand.exists() and cand.stat().st_size > 100_000:
                return str(cand)

        return str(WEIGHTS_DIR / fallback_name)

    def resolve_pose_weights(self) -> str:
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        for name in (self.pose_model_name, "yolo11n-pose.pt"):
            for candidate_dir in (WEIGHTS_DIR, PROJECT_ROOT, PROJECT_ROOT.parent):
                cand = candidate_dir / name
                if cand.exists() and cand.stat().st_size > 100_000:
                    return str(cand)
        return str(WEIGHTS_DIR / self.pose_model_name)


def is_running_in_colab() -> bool:
    if "google.colab" in sys.modules:
        return True
    return bool(os.environ.get("COLAB_GPU") or os.environ.get("COLAB_RELEASE_TAG"))


def detect_compute_device(device_override: Optional[str] = None) -> tuple[str, str, float, int]:
    if device_override and device_override != "auto":
        dev = device_override.strip().lower()
        if dev.startswith("cuda") and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 1)
            return dev, f"{props.name} ({vram_gb:.1f} GB CUDA)", vram_gb, int(props.major)
        if dev == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", "Apple Silicon GPU (MPS)", 0.0, 0
        return "cpu", "Local CPU", 0.0, 0

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 1)
        return "cuda", f"{props.name} ({vram_gb:.1f} GB CUDA)", vram_gb, int(props.major)

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "Apple Silicon GPU (MPS)", 0.0, 0

    return "cpu", "Local CPU", 0.0, 0


def get_hardware_profile(
    profile: ProfileName | str = "auto",
    device_override: Optional[str] = None,
    detector_mode: Optional[str] = None,
    backbone_arch: str = "swin3d_s",
) -> HardwareProfile:
    """
    Build `colab-t4` (safely budgeted for Normal-RAM ~12.7 GB T4 VMs while scaling up
    automatically on High-RAM T4 / L4 / A100) or universal `local-lite`.
    """
    norm_profile = (profile or "auto").strip().lower()
    if norm_profile not in ("auto", "colab-t4", "local-lite"):
        raise ValueError(f"Unknown profile '{profile}'. Choose 'auto', 'colab-t4', or 'local-lite'.")

    device_str, device_label, vram_gb, cc_major = detect_compute_device(device_override)
    sys_ram_gb = detect_system_ram_gb()
    is_high_ram = sys_ram_gb >= 20.0
    cpu_cores = max(2, os.cpu_count() or 2)
    in_colab = is_running_in_colab()

    if norm_profile == "auto":
        use_cloud_gpu = device_str.startswith("cuda") and (in_colab or vram_gb >= 10.0)
        resolved_name = "colab-t4" if use_cloud_gpu else "local-lite"
    else:
        resolved_name = norm_profile

    det_mode = (detector_mode or "basketball_yolo11s").strip().lower()
    yolo_fname = BASKETBALL_YOLO_FILENAME if det_mode == "basketball_yolo11s" else "yolo11n.pt"

    if resolved_name == "colab-t4":
        amp_enabled = device_str.startswith("cuda")
        high_vram_gpu = amp_enabled and vram_gb >= 20.0  # L4 (22.5 GB) / A100 (40-80 GB)
        amp_dtype_str = "bfloat16" if (amp_enabled and cc_major >= 8) else ("float16" if amp_enabled else "float32")

        # Memory-safe tiering:
        # - Normal-RAM T4 (~12.7 GB RAM, 15 GB VRAM):
        #     chunk=4 clips @ 832px 10Hz (~1.0 GB buffer), YOLO batch=48, Pose batch=64,
        #     Train batch=4 plays x up to 2 views (accum=4 -> effective batch 16) => < 6.5 GB RAM & < 7.5 GB VRAM!
        # - High-RAM T4 (>=20 GB RAM, 15 GB VRAM):
        #     chunk=12 clips @ 960px, YOLO batch=96, Pose batch=160, Train batch=6 (accum=3)
        # - L4 / A100 (>=20 GB VRAM):
        #     YOLO batch=160, Pose batch=256, Train batch=10 (accum=2), BF16 native
        if high_vram_gpu:
            yolo_imgsz = 960
            yolo_sb = 160 if is_high_ram else 96
            pose_sb = 256 if is_high_ram else 128
            chunk_clips = 16 if is_high_ram else 5
            train_bs = 10 if is_high_ram else 6
            accum = 2
            scan_hz = 10.0
            live_sec = 24.0
        elif amp_enabled:
            yolo_imgsz = 960 if is_high_ram else 832
            yolo_sb = 96 if is_high_ram else 48
            pose_sb = 160 if is_high_ram else 64
            chunk_clips = 12 if is_high_ram else 4
            train_bs = 6 if is_high_ram else 4
            accum = 3 if is_high_ram else 4
            scan_hz = 10.0
            live_sec = 22.0
        else:
            yolo_imgsz = 640
            yolo_sb = 8
            pose_sb = 32
            chunk_clips = 3
            train_bs = 2
            accum = 4
            scan_hz = 8.0
            live_sec = 20.0

        dec_workers = min(6, cpu_cores) if is_high_ram else min(2, cpu_cores)
        if amp_enabled and sys.platform.startswith("linux"):
            dl_workers = min(4, cpu_cores) if is_high_ram else min(2, cpu_cores)
        else:
            dl_workers = 0

        return HardwareProfile(
            name="colab-t4",
            device=device_str,
            device_label=device_label,
            sys_ram_gb=sys_ram_gb,
            vram_gb=vram_gb,
            high_ram=is_high_ram,
            is_colab=in_colab,
            amp_fp16=amp_enabled,
            amp_dtype_name=amp_dtype_str,
            detector_mode=det_mode,
            yolo_model_name=yolo_fname,
            pose_model_name="yolo11s-pose.pt" if amp_enabled else "yolo11n-pose.pt",
            yolo_imgsz=yolo_imgsz,
            yolo_batch_size=yolo_sb,
            pose_batch_size=pose_sb,
            preprocess_chunk_clips=chunk_clips,
            decode_workers=dec_workers,
            scan_fps=scan_hz,
            max_live_play_sec=live_sec,
            backbone_arch=backbone_arch,
            tube_frames=DEFAULT_TUBE_FRAMES,
            tube_size=COLAB_T4_TUBE_SIZE,
            inference_windows=3,
            max_train_views=2,
            quantize_cpu=False,
            backbone_mode="partial_finetune" if amp_enabled else "frozen_cached",
            batch_size=train_bs,
            accum_steps=accum,
            learning_rate=2.0e-4,
            backbone_lr_scale=0.15,
            epochs=16,
            num_workers=dl_workers,
            opencv_threads=1 if not is_high_ram else 2,
        )

    return HardwareProfile(
        name="local-lite",
        device=device_str,
        device_label=device_label,
        sys_ram_gb=sys_ram_gb,
        vram_gb=vram_gb,
        high_ram=is_high_ram,
        is_colab=in_colab,
        amp_fp16=device_str.startswith("cuda"),
        amp_dtype_name="float16" if device_str.startswith("cuda") else "float32",
        detector_mode=det_mode,
        yolo_model_name=yolo_fname,
        pose_model_name="yolo11n-pose.pt",
        yolo_imgsz=640,
        yolo_batch_size=8,
        pose_batch_size=32,
        preprocess_chunk_clips=3,
        decode_workers=min(2, cpu_cores),
        scan_fps=6.0,
        max_live_play_sec=20.0,
        backbone_arch=backbone_arch,
        tube_frames=DEFAULT_TUBE_FRAMES,
        tube_size=LOCAL_LITE_TUBE_SIZE,
        inference_windows=2,
        max_train_views=2,
        quantize_cpu=(device_str == "cpu"),
        backbone_mode="frozen_cached",
        batch_size=4,
        accum_steps=2,
        learning_rate=3.5e-4,
        backbone_lr_scale=0.0,
        epochs=12,
        num_workers=0,
        opencv_threads=2,
    )


def configure_runtime_environment(profile: HardwareProfile, seed: int = 42) -> None:
    warnings.filterwarnings("ignore", message=".*constant padding of more than 3 dimensions.*")
    os.environ.setdefault("OMP_NUM_THREADS", str(profile.opencv_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(profile.opencv_threads))
    if profile.device.startswith("cuda"):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        import cv2

        cv2.setNumThreads(profile.opencv_threads)
    except Exception:
        pass

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = profile.name == "colab-t4"
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True

    logger.info(
        "Profile '%s' on %s (RAM=%.1f GB, VRAM=%.1f GB, high_ram=%s) | YOLO_batch=%d Pose_batch=%d Chunk=%d clips (%d workers) | Train_bs=%dx%d | AMP=%s",
        profile.name,
        profile.device_label,
        profile.sys_ram_gb,
        profile.vram_gb,
        profile.high_ram,
        profile.yolo_batch_size,
        profile.pose_batch_size,
        profile.preprocess_chunk_clips,
        profile.decode_workers,
        profile.batch_size,
        profile.accum_steps,
        profile.amp_dtype_name,
    )
