"""Multi-Backbone Pretrained Spatiotemporal Referee (`Swin3D-S` Default + `R(2+1)D-18` Support)."""

from __future__ import annotations

import logging
import platform
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models.video as vm

from ai_ref.constants import (
    CLASS_NAMES,
    DEFAULT_TUBE_FRAMES,
    NUM_CLASSES,
    ROLE_EMBEDDING_DIM,
    ROLE_KINEMATIC_DIM,
    SWIN3D_S_EMBEDDING_DIM,
    VIDEO_EMBEDDING_DIM,
)

logger = logging.getLogger("ai_ref.models.referee")


class OffenseDefenseRoleEncoder(nn.Module):
    """
    4-Head Temporal Self-Attention Encoder over `(B, T, D_kin)` Offense/Defense + Pose Contact features.
    """

    def __init__(
        self,
        in_dim: int = ROLE_KINEMATIC_DIM,
        embed_dim: int = ROLE_EMBEDDING_DIM,
        num_heads: int = 4,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.embed_dim = embed_dim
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
    """Calibrated 3-class MLP classification head over fused Spatiotemporal + Role/Pose features."""

    def __init__(
        self,
        in_features: int = SWIN3D_S_EMBEDDING_DIM + ROLE_EMBEDDING_DIM,
        hidden_dim: int = 384,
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


def _build_video_backbone(backbone_arch: str, pretrained: bool) -> Tuple[nn.Module, int, bool]:
    """Instantiate `swin3d_s`, `swin3d_b`, or `r2plus1d_18` and return `(module, feat_dim, loaded_pretrained)`."""
    arch = backbone_arch.strip().lower()
    loaded = False
    backbone: Optional[nn.Module] = None

    if arch == "swin3d_s":
        if pretrained:
            try:
                backbone = vm.swin3d_s(weights=vm.Swin3D_S_Weights.KINETICS400_V1)
                loaded = True
                logger.info("Loaded pretrained Kinetics-400 Swin3D-S (49.8M) weights.")
            except Exception as exc:
                logger.warning("Could not download Swin3D-S weights (%s); initializing offline.", exc)
        if backbone is None:
            backbone = vm.swin3d_s(weights=None)
        vis_dim = int(backbone.head.in_features)
        backbone.head = nn.Identity()
        return backbone, vis_dim, loaded

    if arch == "swin3d_b":
        if pretrained:
            try:
                backbone = vm.swin3d_b(weights=vm.Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1)
                loaded = True
                logger.info("Loaded pretrained ImageNet22K+Kinetics-400 Swin3D-B (88.0M) weights.")
            except Exception as exc:
                logger.warning("Could not download Swin3D-B weights (%s); initializing offline.", exc)
        if backbone is None:
            backbone = vm.swin3d_b(weights=None)
        vis_dim = int(backbone.head.in_features)
        backbone.head = nn.Identity()
        return backbone, vis_dim, loaded

    if arch == "r2plus1d_18":
        if pretrained:
            try:
                backbone = vm.r2plus1d_18(weights=vm.R2Plus1D_18_Weights.KINETICS400_V1)
                loaded = True
                logger.info("Loaded pretrained Kinetics-400 R(2+1)D-18 weights.")
            except Exception as exc:
                logger.warning("Could not download R(2+1)D-18 weights (%s); initializing offline.", exc)
        if backbone is None:
            backbone = vm.r2plus1d_18(weights=None)
        vis_dim = int(backbone.fc.in_features)
        backbone.fc = nn.Identity()
        return backbone, vis_dim, loaded

    raise ValueError(f"Unsupported backbone_arch '{backbone_arch}'. Choose 'swin3d_s', 'swin3d_b', or 'r2plus1d_18'.")


class BallCentricR2Plus1DReferee(nn.Module):
    """
    Unified Ball-Focused Spatiotemporal Referee Model (`Swin3D-S` Default + `R(2+1)D-18` Compatible).

    Note: Class name `BallCentricR2Plus1DReferee` (and alias `BallCentricRefereeModel`) is preserved
    so existing notebooks, scripts, and legacy `.pt` checkpoints remain 100% compatible.
    """

    def __init__(
        self,
        pretrained: bool = True,
        backbone_arch: str = "swin3d_s",
        num_classes: int = NUM_CLASSES,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.35,
        use_role_kinematics: bool = True,
        role_in_dim: int = ROLE_KINEMATIC_DIM,
        role_embed_dim: int = ROLE_EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        self.backbone_arch = backbone_arch.strip().lower()
        self.use_role_kinematics = use_role_kinematics
        self.role_in_dim = role_in_dim
        self.role_embed_dim = role_embed_dim

        backbone, vis_dim, loaded = _build_video_backbone(self.backbone_arch, pretrained=pretrained)
        self.pretrained_loaded = loaded
        self.vis_dim = vis_dim
        self.backbone = backbone

        if self.use_role_kinematics:
            self.role_encoder: Optional[OffenseDefenseRoleEncoder] = OffenseDefenseRoleEncoder(
                in_dim=role_in_dim,
                embed_dim=role_embed_dim,
            )
            fused_dim = vis_dim + role_embed_dim
        else:
            self.role_encoder = None
            fused_dim = vis_dim

        resolved_hidden = hidden_dim if hidden_dim is not None else (384 if self.backbone_arch.startswith("swin3d") else 256)
        self.head = RefereeDecisionHead(
            in_features=fused_dim,
            hidden_dim=resolved_hidden,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def configure_trainable_layers(self, backbone_mode: str = "partial_finetune") -> Tuple[int, int]:
        mode = backbone_mode.strip().lower()
        for param in self.backbone.parameters():
            param.requires_grad = False

        if mode == "full_finetune":
            for param in self.backbone.parameters():
                param.requires_grad = True
        elif mode == "partial_finetune":
            if self.backbone_arch.startswith("swin3d"):
                # Unfreeze final PatchMerging + top 3D Swin Transformer stage + final LayerNorm (~15.5M params)
                feats = getattr(self.backbone, "features", None)
                if feats is not None and len(feats) >= 2:
                    for blk in (feats[-2], feats[-1]):
                        for param in blk.parameters():
                            param.requires_grad = True
                norm_layer = getattr(self.backbone, "norm", None)
                if norm_layer is not None:
                    for param in norm_layer.parameters():
                        param.requires_grad = True
            else:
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
        elif x.ndim == 2 and x.shape[-1] == self.vis_dim:
            vis_feats = x
            t_len = DEFAULT_TUBE_FRAMES
        else:
            raise ValueError(
                f"Expected 5D video tube (B,3,T,H,W) or 2D embedding (B,{self.vis_dim}); got {tuple(x.shape)}"
            )

        if self.use_role_kinematics and self.role_encoder is not None:
            if role_kinematics is None:
                rk = torch.zeros(
                    (vis_feats.shape[0], t_len, self.role_in_dim),
                    dtype=vis_feats.dtype,
                    device=vis_feats.device,
                )
            else:
                rk = role_kinematics.to(device=vis_feats.device, dtype=vis_feats.dtype)
                if rk.shape[-1] > self.role_in_dim:
                    rk = rk[..., : self.role_in_dim]
                elif rk.shape[-1] < self.role_in_dim:
                    pad = torch.zeros(
                        (rk.shape[0], rk.shape[1], self.role_in_dim - rk.shape[-1]),
                        dtype=rk.dtype,
                        device=rk.device,
                    )
                    rk = torch.cat([rk, pad], dim=-1)
            role_feats = self.role_encoder(rk)
            fused = torch.cat([vis_feats, role_feats], dim=-1)
        else:
            fused = vis_feats

        return self.head(fused)

    def predict_proba(
        self,
        x: torch.Tensor,
        role_kinematics: Optional[torch.Tensor] = None,
        temperature_override: Optional[float] = None,
    ) -> torch.Tensor:
        logits = self.forward(x, role_kinematics=role_kinematics)
        if temperature_override is not None and temperature_override > 0.0:
            temp_val = float(max(0.25, min(5.0, temperature_override)))
            return torch.softmax(logits / temp_val, dim=-1)
        temp = torch.clamp(self.temperature, min=0.25, max=5.0)
        return torch.softmax(logits / temp, dim=-1)


BallCentricRefereeModel = BallCentricR2Plus1DReferee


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

    hidden_w = raw_state.get("head.net.2.weight")
    hidden_dim = int(hidden_w.shape[0]) if hidden_w is not None else 384

    payload = {
        "arch": "BallCentricRefereeModel",
        "backbone_arch": model.backbone_arch,
        "use_role_kinematics": bool(model.use_role_kinematics),
        "role_in_dim": int(model.role_in_dim),
        "role_embed_dim": int(model.role_embed_dim),
        "hidden_dim": hidden_dim,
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
    """
    Apply dynamic INT8 quantization on `model.head` Linear layers for CPU execution.
    Note: We intentionally do NOT quantize `SwinTransformer3d`'s internal `ShiftedWindowAttention3d.qkv`
    because Torchvision accesses `self.qkv.weight` as a Tensor attribute rather than calling `self.qkv(x)`.
    """
    try:
        arch = platform.machine().lower()
        if "arm" in arch or "aarch64" in arch:
            if "qnnpack" in torch.backends.quantized.supported_engines:
                torch.backends.quantized.engine = "qnnpack"
        elif "fbgemm" in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = "fbgemm"

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            if hasattr(model, "head") and isinstance(model.head, nn.Module):
                model.head = torch.ao.quantization.quantize_dynamic(
                    model.head,
                    {nn.Linear},
                    dtype=torch.qint8,
                )
        return model
    except Exception as exc:
        logger.debug("Dynamic CPU quantization skipped (%s); running standard FP32 CPU model.", exc)
        return model


def load_referee_checkpoint(
    checkpoint_path: Optional[Path],
    device: str = "cpu",
    default_backbone_arch: str = "swin3d_s",
    pretrained_fallback: bool = True,
    quantize_cpu: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Auto-detect and load `Swin3D-S`, `Swin3D-B`, or legacy `R(2+1)D-18` checkpoints seamlessly.
    """
    has_ckpt = checkpoint_path is not None and checkpoint_path.exists()
    ckpt: Dict[str, Any] = {}
    backbone_arch = default_backbone_arch
    use_role = True
    role_in_dim = ROLE_KINEMATIC_DIM
    role_embed_dim = ROLE_EMBEDDING_DIM
    hidden_dim: Optional[int] = None

    if has_ckpt and checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_preview = ckpt.get("state_dict", ckpt)

        # Auto-infer backbone architecture if loading an older checkpoint
        if "backbone_arch" in ckpt:
            backbone_arch = str(ckpt["backbone_arch"])
        elif any(k.startswith("backbone.stem.") for k in state_preview):
            backbone_arch = "r2plus1d_18"
        elif any(k.startswith("backbone.patch_embed.") for k in state_preview):
            backbone_arch = "swin3d_s"

        rw = state_preview.get("role_encoder.input_proj.0.weight")
        if rw is not None:
            use_role = True
            role_embed_dim = int(rw.shape[0])
            role_in_dim = int(rw.shape[1])
        else:
            use_role = bool(ckpt.get("use_role_kinematics", False))

        hw = state_preview.get("head.net.2.weight")
        if hw is not None:
            hidden_dim = int(hw.shape[0])

    model = BallCentricR2Plus1DReferee(
        pretrained=(pretrained_fallback and not has_ckpt),
        backbone_arch=backbone_arch,
        hidden_dim=hidden_dim,
        use_role_kinematics=use_role,
        role_in_dim=role_in_dim,
        role_embed_dim=role_embed_dim,
    )
    meta: Dict[str, Any] = {
        "checkpoint_loaded": False,
        "backbone_arch": backbone_arch,
        "use_role_kinematics": use_role,
    }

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
        meta["backbone_arch"] = backbone_arch
        meta["use_role_kinematics"] = use_role
        meta["checkpoint_path"] = str(checkpoint_path)
        logger.info(
            "Loaded AI Referee checkpoint %s (backbone=%s, role_pose=%s[%dD])",
            checkpoint_path.name,
            backbone_arch,
            use_role,
            role_in_dim if use_role else 0,
        )

    model.eval()
    if device == "cpu" and quantize_cpu:
        model = apply_safe_cpu_dynamic_quantization(model)
        meta["quantized_cpu_int8"] = True
    else:
        model = model.to(device)
        meta["quantized_cpu_int8"] = False

    return model, meta
