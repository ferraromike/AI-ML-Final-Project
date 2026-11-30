"""Pretrained Kinetics-400 R(2+1)D-18 + Offense/Defense Role Encoder for On-Ball Refereeing."""

from __future__ import annotations

import logging
import platform
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from ai_ref.constants import (
    CLASS_NAMES,
    DEFAULT_TUBE_FRAMES,
    NUM_CLASSES,
    ROLE_EMBEDDING_DIM,
    ROLE_KINEMATIC_DIM,
    VIDEO_EMBEDDING_DIM,
)

logger = logging.getLogger("ai_ref.models.r2plus1d")


class OffenseDefenseRoleEncoder(nn.Module):
    """
    Temporal Self-Attention Encoder over `(B, T, 10)` Offense-vs-Defense role kinematics.

    Explicitly informs the referee model which player possesses the ball (Offense) and which
    player is contesting (Defense), including whether the Defender was stationary/planted in
    Legal Guarding Position (Charge) vs. lunging laterally (Defensive Blocking/Reach-in Foul).
    """

    def __init__(
        self,
        in_dim: int = ROLE_KINEMATIC_DIM,
        embed_dim: int = ROLE_EMBEDDING_DIM,
        num_heads: int = 4,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.post_norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, role_seq: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(role_seq)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h = self.post_norm(h + attn_out)
        mean_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values
        return self.out_proj(torch.cat([mean_pool, max_pool], dim=-1))


class RefereeDecisionHead(nn.Module):
    """Calibrated 3-class MLP classification head over fused Visual + Offense/Defense features."""

    def __init__(
        self,
        in_features: int = VIDEO_EMBEDDING_DIM + ROLE_EMBEDDING_DIM,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(p=max(0.12, dropout * 0.65)),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class BallCentricR2Plus1DReferee(nn.Module):
    """
    Ball-Centric Pretrained `R(2+1)D-18` + Offense/Defense Role-Conditioned Referee Model.

    Fuses `512-D` Kinetics-400 spatiotemporal visual features from tight ball-centered crops
    with `128-D` Offense-vs-Defense role kinematics (`640-D` total). Also maintains backward
    compatibility with `512-D` legacy visual-only checkpoints (`use_role_kinematics=False`).
    """

    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        hidden_dim: int = 256,
        dropout: float = 0.35,
        use_role_kinematics: bool = True,
    ) -> None:
        super().__init__()
        self.pretrained_loaded = False
        self.use_role_kinematics = use_role_kinematics
        backbone = None

        if pretrained:
            try:
                backbone = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
                self.pretrained_loaded = True
                logger.info("Loaded Kinetics-400 pretrained R(2+1)D-18 weights.")
            except Exception as exc:
                logger.warning(
                    "Could not download Kinetics-400 weights (%s); initializing R(2+1)D-18 offline.",
                    exc,
                )

        if backbone is None:
            backbone = r2plus1d_18(weights=None)

        vis_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        if self.use_role_kinematics:
            self.role_encoder: Optional[OffenseDefenseRoleEncoder] = OffenseDefenseRoleEncoder(
                in_dim=ROLE_KINEMATIC_DIM,
                embed_dim=ROLE_EMBEDDING_DIM,
            )
            fused_dim = vis_dim + ROLE_EMBEDDING_DIM
        else:
            self.role_encoder = None
            fused_dim = vis_dim

        self.head = RefereeDecisionHead(
            in_features=fused_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def configure_trainable_layers(self, backbone_mode: str = "partial_finetune") -> Tuple[int, int]:
        """
        Configure layer freezing:
          - `'full_finetune'`:    all backbone layers + role_encoder + head trainable
          - `'partial_finetune'`: top residual block (`layer4`) + role_encoder + head trainable (Colab T4 default)
          - `'frozen_cached'` / `'frozen'`: role_encoder + head trainable (Local-Lite default)
        """
        mode = backbone_mode.strip().lower()
        for param in self.backbone.parameters():
            param.requires_grad = False

        if mode == "full_finetune":
            for param in self.backbone.parameters():
                param.requires_grad = True
        elif mode == "partial_finetune":
            layer4 = getattr(self.backbone, "layer4", None)
            if layer4 is not None:
                for param in layer4.parameters():
                    param.requires_grad = True
        elif mode in ("frozen", "frozen_cached"):
            pass
        else:
            raise ValueError(f"Unsupported backbone_mode: {backbone_mode}")

        if self.role_encoder is not None:
            for param in self.role_encoder.parameters():
                param.requires_grad = True
        for param in self.head.parameters():
            param.requires_grad = True

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total

    def get_parameter_groups(self, lr: float, backbone_lr_scale: float = 0.15) -> List[Dict[str, Any]]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        top_params = list(self.head.parameters())
        if self.role_encoder is not None:
            top_params.extend(list(self.role_encoder.parameters()))
        top_params = [p for p in top_params if p.requires_grad]

        groups: List[Dict[str, Any]] = []
        if backbone_params and backbone_lr_scale > 0.0:
            groups.append({"params": backbone_params, "lr": lr * backbone_lr_scale})
        if top_params:
            groups.append({"params": top_params, "lr": lr})
        return groups

    def extract_features(self, video_tube: torch.Tensor) -> torch.Tensor:
        return self.backbone(video_tube)

    def forward(
        self,
        x: torch.Tensor,
        role_kinematics: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.ndim == 5:
            vis_feats = self.backbone(x)
            t_len = x.shape[2]
        elif x.ndim == 2 and x.shape[-1] == VIDEO_EMBEDDING_DIM:
            vis_feats = x
            t_len = DEFAULT_TUBE_FRAMES
        else:
            raise ValueError(f"Expected 5D video tube (B,3,T,H,W) or 2D embedding (B,512); got {tuple(x.shape)}")

        if self.use_role_kinematics and self.role_encoder is not None:
            if role_kinematics is None:
                role_kinematics = torch.zeros(
                    (vis_feats.shape[0], t_len, ROLE_KINEMATIC_DIM),
                    dtype=vis_feats.dtype,
                    device=vis_feats.device,
                )
            else:
                role_kinematics = role_kinematics.to(device=vis_feats.device, dtype=vis_feats.dtype)
            role_feats = self.role_encoder(role_kinematics)
            fused = torch.cat([vis_feats, role_feats], dim=-1)
        else:
            fused = vis_feats

        return self.head(fused)

    def predict_proba(
        self,
        x: torch.Tensor,
        role_kinematics: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.forward(x, role_kinematics=role_kinematics)
        temp = torch.clamp(self.temperature, min=0.25, max=5.0)
        return torch.softmax(logits / temp, dim=-1)


def save_referee_checkpoint(
    model: BallCentricR2Plus1DReferee,
    dest_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
    fp16_storage: bool = False,
) -> Path:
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
        "use_role_kinematics": bool(model.use_role_kinematics),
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
    Load either a Role-Aware (`640-D`) or Legacy Visual-Only (`512-D`) checkpoint seamlessly.
    """
    has_ckpt = checkpoint_path is not None and checkpoint_path.exists()
    ckpt: Dict[str, Any] = {}
    use_role = True

    if has_ckpt and checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_preview = ckpt.get("state_dict", ckpt)
        if "use_role_kinematics" in ckpt:
            use_role = bool(ckpt["use_role_kinematics"])
        else:
            w0 = state_preview.get("head.net.0.weight")
            use_role = bool(w0 is not None and w0.shape[0] > VIDEO_EMBEDDING_DIM)

    model = BallCentricR2Plus1DReferee(
        pretrained=(pretrained_fallback and not has_ckpt),
        use_role_kinematics=use_role,
    )
    meta: Dict[str, Any] = {"checkpoint_loaded": False, "use_role_kinematics": use_role}

    if has_ckpt and checkpoint_path is not None:
        state = ckpt.get("state_dict", ckpt)
        restored_state = {
            k: (v.float() if isinstance(v, torch.Tensor) and v.dtype == torch.float16 else v)
            for k, v in state.items()
        }
        model.load_state_dict(restored_state, strict=False)
        if "temperature" in ckpt:
            model.temperature.fill_(float(ckpt["temperature"]))
        meta = dict(ckpt.get("metadata") or {})
        meta["checkpoint_loaded"] = True
        meta["use_role_kinematics"] = use_role
        meta["checkpoint_path"] = str(checkpoint_path)
        logger.info("Loaded AI Referee checkpoint from %s (role_kinematics=%s)", checkpoint_path, use_role)

    model.eval()
    if device == "cpu" and quantize_cpu:
        model = apply_safe_cpu_dynamic_quantization(model)
        meta["quantized_cpu_int8"] = True
    else:
        model = model.to(device)
        meta["quantized_cpu_int8"] = False

    return model, meta
