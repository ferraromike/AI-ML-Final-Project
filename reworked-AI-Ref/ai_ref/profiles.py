"""Hardware profile auto-detection and scaling (`colab-t4` vs `local-lite`)."""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import torch

from ai_ref.constants import (
    COLAB_T4_TUBE_SIZE,
    DEFAULT_TUBE_FRAMES,
    LOCAL_LITE_TUBE_SIZE,
    PROJECT_ROOT,
    WEIGHTS_DIR,
)

logger = logging.getLogger("ai_ref.profiles")

ProfileName = Literal["auto", "colab-t4", "local-lite"]


@dataclass(frozen=True)
class HardwareProfile:
    """Complete execution configuration adapted to either Colab T4 GPU or Local-Lite hardware."""

    name: str
    device: str
    device_label: str
    is_colab: bool
    amp_fp16: bool

    # YOLO Ball & Player Tracker parameters
    yolo_model_name: str
    yolo_imgsz: int
    yolo_batch_size: int
    scan_fps: float
    max_live_play_sec: float

    # R(2+1)D-18 Action Tube & Inference parameters
    tube_frames: int
    tube_size: int
    inference_windows: int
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

    def resolve_yolo_weights(self) -> str:
        """
        Return a local path in `weights/` if cached, or fall back gracefully to `yolo11n.pt`
        if offline and `yolo11s.pt` has not been downloaded yet.
        """
        preferred = WEIGHTS_DIR / self.yolo_model_name
        if preferred.exists() and preferred.stat().st_size > 100_000:
            return str(preferred)

        # Check workspace root fallback if user already has yolo11n.pt nearby
        for candidate_dir in (WEIGHTS_DIR, PROJECT_ROOT, PROJECT_ROOT.parent):
            cand = candidate_dir / self.yolo_model_name
            if cand.exists() and cand.stat().st_size > 100_000:
                return str(cand)

        # Return model name inside weights/ so Ultralytics downloads directly into weights/
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        return str(WEIGHTS_DIR / self.yolo_model_name)


def is_running_in_colab() -> bool:
    """Detect whether Python is executing inside a Google Colab runtime."""
    if "google.colab" in sys.modules:
        return True
    return bool(os.environ.get("COLAB_GPU") or os.environ.get("COLAB_RELEASE_TAG"))


def detect_compute_device(device_override: Optional[str] = None) -> tuple[str, str, float]:
    """
    Detect best PyTorch device and return `(device_str, human_label, vram_gb)`.
    """
    if device_override and device_override != "auto":
        dev = device_override.strip().lower()
        if dev.startswith("cuda") and torch.cuda.is_available():
            idx = 0
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / (1024**3)
            return dev, f"{props.name} ({vram_gb:.1f} GB CUDA)", vram_gb
        if dev == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", "Apple Silicon GPU (MPS)", 0.0
        return "cpu", "Local CPU", 0.0

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        return "cuda", f"{props.name} ({vram_gb:.1f} GB CUDA)", vram_gb

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "Apple Silicon GPU (MPS)", 0.0

    return "cpu", "Local CPU", 0.0


def get_hardware_profile(
    profile: ProfileName | str = "auto",
    device_override: Optional[str] = None,
) -> HardwareProfile:
    """
    Build either the high-accuracy `colab-t4` profile or the universal `local-lite` profile.

    Why `local-lite` remains 100% checkpoint-compatible with `colab-t4`:
      `R(2+1)D-18` terminates in `AdaptiveAvgPool3d((1, 1, 1))`, allowing weights fine-tuned on
      Colab T4 at `(3, 16, 224, 224)` in FP16 to run directly on any local CPU/MPS/GPU at native
      Kinetics `(3, 16, 112, 112)` (~4x fewer FLOPs & RAM) + sparse 5 Hz Kalman-smoothed YOLO!
    """
    norm_profile = (profile or "auto").strip().lower()
    if norm_profile not in ("auto", "colab-t4", "local-lite"):
        raise ValueError(f"Unknown profile '{profile}'. Choose 'auto', 'colab-t4', or 'local-lite'.")

    device_str, device_label, vram_gb = detect_compute_device(device_override)
    in_colab = is_running_in_colab()

    if norm_profile == "auto":
        # Auto-select colab-t4 when running on CUDA with >= 10 GB VRAM (e.g. 15-16 GB Tesla T4)
        # or on any CUDA runtime inside Google Colab.
        use_t4_tier = device_str.startswith("cuda") and (in_colab or vram_gb >= 10.0)
        resolved_name = "colab-t4" if use_t4_tier else "local-lite"
    else:
        resolved_name = norm_profile

    if resolved_name == "colab-t4":
        amp_enabled = device_str.startswith("cuda")
        return HardwareProfile(
            name="colab-t4",
            device=device_str,
            device_label=device_label,
            is_colab=in_colab,
            amp_fp16=amp_enabled,
            yolo_model_name="yolo11s.pt",
            yolo_imgsz=960,
            yolo_batch_size=16 if amp_enabled else 4,
            scan_fps=12.0,
            max_live_play_sec=22.0,
            tube_frames=DEFAULT_TUBE_FRAMES,
            tube_size=COLAB_T4_TUBE_SIZE,
            inference_windows=3,
            quantize_cpu=False,
            backbone_mode="partial_finetune" if amp_enabled else "frozen_cached",
            batch_size=8 if amp_enabled else 2,
            accum_steps=2,
            learning_rate=3e-4,
            backbone_lr_scale=0.15,
            epochs=16,
            num_workers=2 if (amp_enabled and sys.platform.startswith("linux")) else 0,
            opencv_threads=4,
        )

    # Universal `local-lite` profile: runs smoothly on any laptop (CPU, Apple Silicon MPS, or small GPU)
    return HardwareProfile(
        name="local-lite",
        device=device_str,
        device_label=device_label,
        is_colab=in_colab,
        amp_fp16=device_str.startswith("cuda"),
        yolo_model_name="yolo11n.pt",
        yolo_imgsz=640,
        yolo_batch_size=4,
        scan_fps=5.0,
        max_live_play_sec=16.0,
        tube_frames=DEFAULT_TUBE_FRAMES,
        tube_size=LOCAL_LITE_TUBE_SIZE,
        inference_windows=1,
        quantize_cpu=(device_str == "cpu"),
        backbone_mode="frozen_cached",
        batch_size=2,
        accum_steps=4,
        learning_rate=6e-4,
        backbone_lr_scale=0.0,
        epochs=10,
        num_workers=0,
        opencv_threads=2,
    )


def configure_runtime_environment(profile: HardwareProfile, seed: int = 42) -> None:
    """Apply thread caps, cuDNN acceleration flags, and random seeds for the active profile."""
    os.environ.setdefault("OMP_NUM_THREADS", str(profile.opencv_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(profile.opencv_threads))
    try:
        import cv2

        cv2.setNumThreads(profile.opencv_threads)
    except Exception:
        pass

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = profile.name == "colab-t4"

    logger.info(
        "Activated profile '%s' on %s | tube=(3,%d,%d,%d) | YOLO=%s@%dpx (%.1f Hz) | AMP=%s",
        profile.name,
        profile.device_label,
        profile.tube_frames,
        profile.tube_size,
        profile.tube_size,
        profile.yolo_model_name,
        profile.yolo_imgsz,
        profile.scan_fps,
        profile.amp_fp16,
    )
