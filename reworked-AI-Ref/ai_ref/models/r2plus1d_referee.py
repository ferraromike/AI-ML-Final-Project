"""Pretrained Kinetics-400 R(2+1)D-18 Spatiotemporal Model for 3-Class On-Ball Refereeing."""

from __future__ import annotations

import logging
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from ai_ref.constants import CLASS_NAMES, NUM_CLASSES, VIDEO_EMBEDDING_DIM

logger = logging.getLogger("ai_ref.models.r2plus1d")


class RefereeDecisionHead(nn.Module):
    """Calibrated 3-class MLP classification head over 512-D R(2+1)D-18 spatiotemporal features."""

    def __init__(
        self,
        in_features: int = VIDEO_EMBEDDING_DIM,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(p=max(0.10, dropout * 0.65)),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class BallCentricR2Plus1DReferee(nn.Module):
    """
    Ball-Centric Pretrained `R(2+1)D-18` Referee Model.

    Key cross-device property:
      Because `r2plus1d_18` ends in `AdaptiveAvgPool3d((1, 1, 1))`, checkpoints fine-tuned on
      Google Colab T4 at `(B, 3, 16, 224, 224)` execute identically at `(B, 3, 16, 112, 112)`
      under `local-lite` on any laptop CPU/MPS/GPU with ~4x lower compute and memory.
    """

    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        hidden_dim: int = 256,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.pretrained_loaded = False
        backbone = None

        if pretrained:
            try:
                backbone = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
                self.pretrained_loaded = True
                logger.info("Loaded Kinetics-400 pretrained R(2+1)D-18 weights.")
            except Exception as exc:
                logger.warning(
                    "Could not download Kinetics-400 weights (%s); initializing R(2+1)D-18 architecture offline.",
                    exc,
                )

        if backbone is None:
            backbone = r2plus1d_18(weights=None)

        in_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = RefereeDecisionHead(
            in_features=in_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def configure_trainable_layers(self, backbone_mode: str = "partial_finetune") -> Tuple[int, int]:
        """
        Configure layer freezing according to hardware profile:
          - `'full_finetune'`:    all backbone layers + decision head trainable
          - `'partial_finetune'`: `layer2`, `layer3`, `layer4` + decision head trainable (Colab T4 default)
          - `'frozen_cached'` / `'frozen'`: only decision head trainable (Local-Lite default)
        Returns `(trainable_params, total_params)`.
        """
        mode = backbone_mode.strip().lower()
        for param in self.backbone.parameters():
            param.requires_grad = False

        if mode == "full_finetune":
            for param in self.backbone.parameters():
                param.requires_grad = True
        elif mode == "partial_finetune":
            for layer_name in ("layer2", "layer3", "layer4"):
                submodule = getattr(self.backbone, layer_name, None)
                if submodule is not None:
                    for param in submodule.parameters():
                        param.requires_grad = True
        elif mode in ("frozen", "frozen_cached"):
            pass
        else:
            raise ValueError(f"Unsupported backbone_mode: {backbone_mode}")

        for param in self.head.parameters():
            param.requires_grad = True

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total

    def get_parameter_groups(self, lr: float, backbone_lr_scale: float = 0.20) -> List[Dict[str, Any]]:
        """Build differential learning-rate parameter groups for AdamW."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        groups: List[Dict[str, Any]] = []
        if backbone_params and backbone_lr_scale > 0.0:
            groups.append({"params": backbone_params, "lr": lr * backbone_lr_scale})
        if head_params:
            groups.append({"params": head_params, "lr": lr})
        return groups

    def extract_features(self, video_tube: torch.Tensor) -> torch.Tensor:
        """Extract `512-D` spatiotemporal visual embeddings from `[B, 3, T, H, W]`."""
        return self.backbone(video_tube)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Accept either `[B, 3, T, H, W]` video tubes OR `[B, 512]` cached backbone embeddings,
        returning raw unscaled `[B, 3]` logits.
        """
        if x.ndim == 5:
            feats = self.backbone(x)
        elif x.ndim == 2 and x.shape[-1] == VIDEO_EMBEDDING_DIM:
            feats = x
        else:
            raise ValueError(f"Expected 5D video tube (B,3,T,H,W) or 2D embedding (B,512); got {tuple(x.shape)}")
        return self.head(feats)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute temperature-calibrated softmax class probabilities `[B, 3]`."""
        logits = self.forward(x)
        temp = torch.clamp(self.temperature, min=0.25, max=5.0)
        return torch.softmax(logits / temp, dim=-1)


def save_referee_checkpoint(
    model: BallCentricR2Plus1DReferee,
    dest_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
    fp16_storage: bool = False,
) -> Path:
    """Save full or FP16-compact portable checkpoint to `dest_path`."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    raw_state = model.state_dict()
    if fp16_storage:
        stored_state = {
            k: (v.detach().cpu().half() if v.is_floating_point() and k != "temperature" else v.detach().cpu())
            for k, v in raw_state.items()
        }
    else:
        stored_state = {k: v.detach().cpu() for k, v in raw_state.items()}

    payload = {
        "arch": "BallCentricR2Plus1DReferee",
        "class_names": list(CLASS_NAMES),
        "num_classes": NUM_CLASSES,
        "fp16_storage": fp16_storage,
        "temperature": float(model.temperature.item()),
        "state_dict": stored_state,
        "metadata": metadata or {},
    }
    torch.save(payload, dest_path)
    return dest_path


def apply_safe_cpu_dynamic_quantization(model: nn.Module) -> nn.Module:
    """Optionally apply dynamic INT8 quantization on Linear layers for faster local CPU execution."""
    import warnings

    try:
        arch = platform.machine().lower()
        if "arm" in arch or "aarch64" in arch:
            if "qnnpack" in torch.backends.quantized.supported_engines:
                torch.backends.quantized.engine = "qnnpack"
        elif "fbgemm" in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = "fbgemm"

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            quantized = torch.ao.quantization.quantize_dynamic(
                model,
                {nn.Linear},
                dtype=torch.qint8,
            )
        return quantized
    except Exception as exc:
        logger.debug("Dynamic CPU quantization skipped (%s); running standard FP32 CPU model.", exc)
        return model


def load_referee_checkpoint(
    checkpoint_path: Optional[Path],
    device: str = "cpu",
    pretrained_fallback: bool = True,
    quantize_cpu: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load a trained `BallCentricR2Plus1DReferee` checkpoint (either full T4 or FP16 Local-Lite),
    or initialize a pretrained Kinetics-400 baseline if no checkpoint has been trained yet.
    """
    has_ckpt = checkpoint_path is not None and checkpoint_path.exists()
    model = BallCentricR2Plus1DReferee(pretrained=(pretrained_fallback and not has_ckpt))
    meta: Dict[str, Any] = {"checkpoint_loaded": False}

    if has_ckpt and checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        # Cast FP16-compressed storage tensors cleanly back to FP32 before loading
        restored_state = {
            k: (v.float() if isinstance(v, torch.Tensor) and v.dtype == torch.float16 else v)
            for k, v in state.items()
        }
        model.load_state_dict(restored_state, strict=False)
        if "temperature" in ckpt:
            model.temperature.fill_(float(ckpt["temperature"]))
        meta = dict(ckpt.get("metadata") or {})
        meta["checkpoint_loaded"] = True
        meta["checkpoint_path"] = str(checkpoint_path)
        logger.info("Loaded AI Referee checkpoint from %s", checkpoint_path)

    model.eval()
    if device == "cpu" and quantize_cpu:
        model = apply_safe_cpu_dynamic_quantization(model)
        meta["quantized_cpu_int8"] = True
    else:
        model = model.to(device)
        meta["quantized_cpu_int8"] = False

    return model, meta
