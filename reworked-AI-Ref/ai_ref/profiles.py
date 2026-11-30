"""Hardware profile auto-detection and GPU-tier scaling (`colab-t4` / L4 / A100 vs `local-lite`)."""

from __future__ import annotations

import logging
import os
import sys
import urllib.request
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


@dataclass(frozen=True)
class HardwareProfile:
    """Execution configuration adapted to Colab GPUs (T4/L4/A100) or Local-Lite devices."""

    name: str
    device: str
    device_label: str
    is_colab: bool
    amp_fp16: bool
    amp_dtype_name: str  # 'bfloat16' | 'float16' | 'float32'

    # Basketball Detector + Pose Tracker parameters
    detector_mode: str  # 'basketball_yolo11s' | 'yolo11n'
    yolo_model_name: str
    pose_model_name: str
    yolo_imgsz: int
    yolo_batch_size: int
    scan_fps: float
    max_live_play_sec: float

    # Spatiotemporal Backbone (`swin3d_s` default; `r2plus1d_18` supported)
    backbone_arch: str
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

    def resolve_yolo_weights(self, allow_download: bool = True) -> str:
        """
        Resolve the primary detector `.pt` path. When `detector_mode == 'basketball_yolo11s'`,
        automatically downloads the 19.2 MB basketball-fine-tuned `YOLO11s` checkpoint into
        `weights/basketball_yolo11s.pt` on first run, falling back cleanly to `yolo11n.pt` if offline.
        """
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

        # Fallback / explicit `yolo11n.pt` discovery
        fallback_name = "yolo11n.pt" if self.detector_mode == "basketball_yolo11s" else self.yolo_model_name
        for candidate_dir in (WEIGHTS_DIR, PROJECT_ROOT, PROJECT_ROOT.parent):
            cand = candidate_dir / fallback_name
            if cand.exists() and cand.stat().st_size > 100_000:
                return str(cand)

        return str(WEIGHTS_DIR / fallback_name)

    def resolve_pose_weights(self) -> str:
        """Resolve `yolo11s-pose.pt` / `yolo11n-pose.pt` for 2-player contact kinematics."""
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        for name in (self.pose_model_name, "yolo11n-pose.pt"):
            for candidate_dir in (WEIGHTS_DIR, PROJECT_ROOT, PROJECT_ROOT.parent):
                cand = candidate_dir / name
                if cand.exists() and cand.stat().st_size > 100_000:
                    return str(cand)
        return str(WEIGHTS_DIR / self.pose_model_name)


def is_running_in_colab() -> bool:
    """Detect whether Python is executing inside a Google Colab runtime."""
    if "google.colab" in sys.modules:
        return True
    return bool(os.environ.get("COLAB_GPU") or os.environ.get("COLAB_RELEASE_TAG"))


def detect_compute_device(device_override: Optional[str] = None) -> tuple[str, str, float, int]:
    """
    Detect best PyTorch device and return `(device_str, human_label, vram_gb, cuda_major_cc)`.
    """
    if device_override and device_override != "auto":
        dev = device_override.strip().lower()
        if dev.startswith("cuda") and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            return dev, f"{props.name} ({vram_gb:.1f} GB CUDA)", vram_gb, int(props.major)
        if dev == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", "Apple Silicon GPU (MPS)", 0.0, 0
        return "cpu", "Local CPU", 0.0, 0

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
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
    Build either the high-throughput `colab-t4` profile (auto-boosting batch size & BF16 if Colab
    allocates an L4/A100!) or the universal `local-lite` profile (`112x112` on any local device).
    """
    norm_profile = (profile or "auto").strip().lower()
    if norm_profile not in ("auto", "colab-t4", "local-lite"):
        raise ValueError(f"Unknown profile '{profile}'. Choose 'auto', 'colab-t4', or 'local-lite'.")

    device_str, device_label, vram_gb, cc_major = detect_compute_device(device_override)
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
        # Ampere/Ada GPUs (L4 24GB, A100 40/80GB: cc >= 8) support native BF16 & double batch sizes!
        high_vram_gpu = amp_enabled and vram_gb >= 20.0
        amp_dtype_str = "bfloat16" if (amp_enabled and cc_major >= 8) else ("float16" if amp_enabled else "float32")
        return HardwareProfile(
            name="colab-t4",
            device=device_str,
            device_label=device_label,
            is_colab=in_colab,
            amp_fp16=amp_enabled,
            amp_dtype_name=amp_dtype_str,
            detector_mode=det_mode,
            yolo_model_name=yolo_fname,
            pose_model_name="yolo11s-pose.pt",
            yolo_imgsz=960,
            yolo_batch_size=32 if high_vram_gpu else (16 if amp_enabled else 4),
            scan_fps=12.0,
            max_live_play_sec=26.0,
            backbone_arch=backbone_arch,
            tube_frames=DEFAULT_TUBE_FRAMES,
            tube_size=COLAB_T4_TUBE_SIZE,
            inference_windows=3,
            quantize_cpu=False,
            backbone_mode="partial_finetune" if amp_enabled else "frozen_cached",
            batch_size=16 if high_vram_gpu else (8 if amp_enabled else 2),
            accum_steps=1 if high_vram_gpu else 2,
            learning_rate=2.5e-4,
            backbone_lr_scale=0.15,
            epochs=18,
            num_workers=4 if high_vram_gpu else (2 if (amp_enabled and sys.platform.startswith("linux")) else 0),
            opencv_threads=4,
        )

    return HardwareProfile(
        name="local-lite",
        device=device_str,
        device_label=device_label,
        is_colab=in_colab,
        amp_fp16=device_str.startswith("cuda"),
        amp_dtype_name="float16" if device_str.startswith("cuda") else "float32",
        detector_mode=det_mode,
        yolo_model_name=yolo_fname,
        pose_model_name="yolo11n-pose.pt",
        yolo_imgsz=640,
        yolo_batch_size=6,
        scan_fps=6.0,
        max_live_play_sec=20.0,
        backbone_arch=backbone_arch,
        tube_frames=DEFAULT_TUBE_FRAMES,
        tube_size=LOCAL_LITE_TUBE_SIZE,
        inference_windows=1,
        quantize_cpu=(device_str == "cpu"),
        backbone_mode="frozen_cached",
        batch_size=2,
        accum_steps=4,
        learning_rate=4e-4,
        backbone_lr_scale=0.0,
        epochs=10,
        num_workers=0,
        opencv_threads=2,
    )


def configure_runtime_environment(profile: HardwareProfile, seed: int = 42) -> None:
    """Apply thread caps, TF32/cuDNN acceleration flags, and random seeds for the active profile."""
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
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True

    logger.info(
        "Profile '%s' on %s | backbone=%s | detector=%s@%dpx (%.1f Hz) | tube=(3,%d,%d,%d) | AMP=%s",
        profile.name,
        profile.device_label,
        profile.backbone_arch,
        profile.yolo_model_name,
        profile.yolo_imgsz,
        profile.scan_fps,
        profile.tube_frames,
        profile.tube_size,
        profile.tube_size,
        profile.amp_dtype_name,
    )
