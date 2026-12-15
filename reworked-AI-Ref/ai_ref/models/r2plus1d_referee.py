"""Multi-Backbone Spatiotemporal Referee (`Swin3D-S` + Temporal Role/Pose + VARS Multi-View Attention)."""

from __future__ import annotations

import logging
import math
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
)

logger = logging.getLogger("ai_ref.models.referee")


def _build_sinusoidal_pos_encoding(max_len: int, dim: int) -> torch.Tensor:
    """Create `(1, max_len, dim)` sinusoidal temporal positional encodings."""
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / max(1, dim)))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)


class OffenseDefenseRoleEncoder(nn.Module):
    """
    Order-Aware Temporal Kinematic & Skeletal Contact Encoder over `(B, T, D_kin)`:
      1. Enriches frame states with frame-to-frame kinematic velocity (`r[t] - r[t-1]`).
      2. Applies local 1D temporal convolution + sinusoidal-initialized positional encoding
         so pre-contact legal guarding setup, peak collision, and follow-through are ordered in time.
      3. Uses 4-Head Self-Attention + Contact-Aware Temporal Attention Pooling + Max Pooling.
    """

    def __init__(
        self,
        in_dim: int = ROLE_KINEMATIC_DIM,
        embed_dim: int = ROLE_EMBEDDING_DIM,
        num_heads: int = 4,
        dropout: float = 0.20,
        max_frames: int = 64,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # Zero-initialized velocity projection (`r[t] - r[t-1]`) for smooth backward compatibility
        self.vel_proj = nn.Linear(in_dim, embed_dim, bias=False)
        nn.init.zeros_(self.vel_proj.weight)

        # Residual depthwise-separable 1D temporal conv capturing short impact transients
        conv_groups = 4 if embed_dim % 4 == 0 else 1
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=conv_groups),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=1),
        )
        nn.init.zeros_(self.temporal_conv[-1].weight)
        nn.init.zeros_(self.temporal_conv[-1].bias)

        self.pos_embed = nn.Parameter(_build_sinusoidal_pos_encoding(max_frames, embed_dim) * 0.25)

        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.post_norm = nn.LayerNorm(embed_dim)

        # Zero-init frame attention scorer -> equals exact uniform mean-pool at initialization,
        # then learns to focus on peak collision frames during training!
        self.frame_attn_pool = nn.Linear(embed_dim, 1)
        nn.init.zeros_(self.frame_attn_pool.weight)
        nn.init.zeros_(self.frame_attn_pool.bias)
        self.frame_kin_scorer = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.frame_kin_scorer.weight)
        nn.init.zeros_(self.frame_kin_scorer.bias)

        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # NBA Rule 12B 3-Phase Temporal Contrast Biomechanics ([0:5] Pre-Contact vs [5:11] Impact vs [11:16] Post-Contact)
        self.phase_contrast_proj = nn.Sequential(
            nn.Linear(embed_dim * 3 + in_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        nn.init.normal_(self.phase_contrast_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.phase_contrast_proj[-1].bias)

    def forward_with_frame_scores(self, role_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(pooled_role_embedding: (N, D_role), frame_whistle_logits: (N, T))`."""
        t_len = role_seq.shape[1]
        delta = torch.zeros_like(role_seq)
        if t_len > 1:
            delta[:, 1:, :] = role_seq[:, 1:, :] - role_seq[:, :-1, :]

        h = self.input_proj(role_seq) + self.vel_proj(delta)
        conv_res = self.temporal_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + conv_res

        if t_len <= self.pos_embed.shape[1]:
            pos = self.pos_embed[:, :t_len, :].to(dtype=h.dtype, device=h.device)
        else:
            pos = torch.nn.functional.interpolate(
                self.pos_embed.permute(0, 2, 1),
                size=t_len,
                mode="linear",
                align_corners=False,
            ).permute(0, 2, 1).to(dtype=h.dtype, device=h.device)
        h = h + pos

        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h = self.post_norm(h + attn_out)

        frame_scores = (self.frame_attn_pool(h) + self.frame_kin_scorer(role_seq)).squeeze(-1)  # (N, T)
        frame_weights = torch.softmax(frame_scores.float(), dim=-1).to(dtype=h.dtype)
        attn_pool = (frame_weights.unsqueeze(-1) * h).sum(dim=1)
        max_pool = h.max(dim=1).values
        base_pooled = self.out_proj(torch.cat([attn_pool, max_pool], dim=-1))

        if t_len >= 3:
            i1 = 5 if t_len == 16 else max(1, min(t_len - 2, int(round(5.0 * t_len / 16.0))))
            i2 = 11 if t_len == 16 else max(i1 + 1, min(t_len - 1, int(round(11.0 * t_len / 16.0))))
            h_pre = h[:, :i1, :].mean(dim=1)
            h_imp = h[:, i1:i2, :].mean(dim=1)
            h_post = h[:, i2:, :].mean(dim=1)
            r_pre = role_seq[:, :i1, :].mean(dim=1)
            r_imp = role_seq[:, i1:i2, :].max(dim=1).values
            r_post = role_seq[:, i2:, :].mean(dim=1)
        else:
            h_pre = h[:, :1, :].mean(dim=1)
            h_imp = h.mean(dim=1)
            h_post = h[:, -1:, :].mean(dim=1)
            r_pre = role_seq[:, :1, :].mean(dim=1)
            r_imp = role_seq.max(dim=1).values
            r_post = role_seq[:, -1:, :].mean(dim=1)

        phase_vec = torch.cat([h_imp, h_imp - h_pre, h_post - h_imp, r_pre, r_imp, r_post - r_pre], dim=-1)
        pooled_out = base_pooled + self.phase_contrast_proj(phase_vec)
        return pooled_out, frame_scores.float()

    def forward(self, role_seq: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.forward_with_frame_scores(role_seq)
        return pooled


class ViewAttentionAggregator(nn.Module):
    """
    VARS-Style Gated Multi-View / Multi-Window Attention Aggregator (Held et al., CVPRW):
      - Dynamically weights multiple camera angles or temporal windows `(B, V, D)` of the same play,
        suppressing occluded angles and amplifying the clearest view of the foul / clean block.
      - Degenerates identically to `Z[:, 0]` when `V == 1`.
    """

    def __init__(self, feat_dim: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.attn_u = nn.Linear(feat_dim, attn_dim)
        self.attn_v = nn.Linear(feat_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)

    def forward(
        self,
        view_features: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            view_features: `(B, V, D)` per-view fused embeddings.
            view_mask: Optional `(B, V)` boolean mask (`True` = valid view, `False` = padded).
        Returns:
            `(pooled_features: (B, D), view_weights: (B, V))`
        """
        bsz, n_views, _ = view_features.shape
        if n_views == 1:
            ones = torch.ones((bsz, 1), dtype=view_features.dtype, device=view_features.device)
            return view_features[:, 0, :], ones

        zn = self.norm(view_features)
        gated = torch.tanh(self.attn_u(zn)) * torch.sigmoid(self.attn_v(zn))
        scores = self.attn_w(gated).squeeze(-1).float()  # (B, V) in FP32 for stable softmax
        # Prevent single-view one-hot collapse across active views before padding/view_mask suppression
        scores = 2.6 * torch.tanh(scores / 2.6)

        if view_mask is not None:
            valid = view_mask.to(device=scores.device, dtype=torch.bool)
            # Ensure at least first view is unmasked per row to avoid all -inf NaNs
            all_false = ~valid.any(dim=-1)
            if all_false.any():
                valid = valid.clone()
                valid[all_false, 0] = True
            scores = scores.masked_fill(~valid, -1e4)

        weights_fp32 = torch.softmax(scores, dim=-1)
        weights = weights_fp32.to(dtype=view_features.dtype)
        pooled = (weights.unsqueeze(-1) * view_features).sum(dim=1)
        return pooled, weights_fp32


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
    Unified Ball-Focused Spatiotemporal Referee Model (`Swin3D-S` Default + VARS Multi-View Pooling):
      - Supports single-view `(B, 3, T, H, W)` / `(B, D_vis)` AND multi-view play bags
        `(B, V, 3, T, H, W)` / `(B, V, D_vis)` with masked backbone execution (`x[view_mask]`)
        to save T4 VRAM on mixed single-angle / multi-angle batches.
      - Preserves class name `BallCentricR2Plus1DReferee` (and alias `BallCentricRefereeModel`)
        for 100% compatibility with existing scripts and `.pt` checkpoints.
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

        self.fused_dim = fused_dim
        self.view_aggregator = ViewAttentionAggregator(feat_dim=fused_dim, attn_dim=128)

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
                feats = getattr(self.backbone, "features", None)
                if feats is not None and len(feats) >= 2:
                    # Unfreeze top 6 shifted-window blocks of Stage 3 (`14x14` fine arm/wrist motion)
                    # plus Stage 4 (`feats[-2]`, `feats[-1]`) for higher-accuracy foul discrimination.
                    if len(feats) >= 3 and hasattr(feats[-3], "__len__") and len(feats[-3]) > 0:
                        stage3_tail = list(feats[-3])[-6:]
                        for sub_blk in stage3_tail:
                            for param in sub_blk.parameters():
                                param.requires_grad = True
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
        elif mode == "stage4_finetune":
            if self.backbone_arch.startswith("swin3d"):
                feats = getattr(self.backbone, "features", None)
                if feats is not None and len(feats) >= 1:
                    for param in feats[-1].parameters():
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
        for param in self.view_aggregator.parameters():
            param.requires_grad = True
        for param in self.head.parameters():
            param.requires_grad = True

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total

    def get_parameter_groups(self, lr: float, backbone_lr_scale: float = 0.15) -> List[Dict[str, Any]]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        top_params = list(self.head.parameters()) + list(self.view_aggregator.parameters())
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

    def _encode_flat_views_with_frames(
        self,
        x_flat: torch.Tensor,
        rk_flat: Optional[torch.Tensor],
        valid_flat_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode flattened views into `(fused_feats: (N, D_fused), frame_logits: (N, T))`."""
        def _run_backbone_safe(v_in: torch.Tensor) -> torch.Tensor:
            if not self.training and v_in.device.type == "mps" and v_in.shape[-1] >= 160 and v_in.shape[0] > 4:
                parts = [self.backbone(v_in[i : i + 4]) for i in range(0, v_in.shape[0], 4)]
                return torch.cat(parts, dim=0)
            return self.backbone(v_in)

        n_total = x_flat.shape[0]
        if x_flat.ndim == 5:
            t_len = x_flat.shape[2]
            if valid_flat_mask is not None and not bool(valid_flat_mask.all()):
                valid_idx = torch.nonzero(valid_flat_mask, as_tuple=False).squeeze(-1)
                if valid_idx.numel() == 0:
                    valid_idx = torch.zeros((1,), dtype=torch.long, device=x_flat.device)
                vis_valid = _run_backbone_safe(x_flat.index_select(0, valid_idx))
                vis_feats = torch.zeros(
                    (n_total, self.vis_dim),
                    dtype=vis_valid.dtype,
                    device=vis_valid.device,
                )
                vis_feats.index_copy_(0, valid_idx, vis_valid)
            else:
                vis_feats = _run_backbone_safe(x_flat)
        elif x_flat.ndim == 2 and x_flat.shape[-1] == self.vis_dim:
            vis_feats = x_flat
            t_len = rk_flat.shape[1] if (rk_flat is not None and rk_flat.ndim >= 2) else DEFAULT_TUBE_FRAMES
        else:
            raise ValueError(
                f"Expected video tube (...,3,T,H,W) or embedding (...,{self.vis_dim}); got {tuple(x_flat.shape)}"
            )

        if self.use_role_kinematics and self.role_encoder is not None:
            if rk_flat is None:
                rk = torch.zeros(
                    (n_total, t_len, self.role_in_dim),
                    dtype=vis_feats.dtype,
                    device=vis_feats.device,
                )
            else:
                rk = rk_flat.to(device=vis_feats.device, dtype=vis_feats.dtype)
                if rk.shape[-1] > self.role_in_dim:
                    rk = rk[..., : self.role_in_dim]
                elif rk.shape[-1] < self.role_in_dim:
                    pad = torch.zeros(
                        (rk.shape[0], rk.shape[1], self.role_in_dim - rk.shape[-1]),
                        dtype=rk.dtype,
                        device=rk.device,
                    )
                    rk = torch.cat([rk, pad], dim=-1)
            role_feats, frame_scores = self.role_encoder.forward_with_frame_scores(rk)
            if self.training and x_flat.ndim == 5 and n_total > 0:
                # Modality + channel dropout during live RGB video training prevents unfrozen 3D visual
                # layers from overfitting arena pixels and drowning out 192-D Role+Pose physics
                drop_vis = torch.rand((n_total, 1), device=vis_feats.device) < 0.12
                vis_feats = torch.where(drop_vis, torch.zeros_like(vis_feats), vis_feats)
                vis_feats = torch.nn.functional.dropout(vis_feats, p=0.15, training=True)
            return torch.cat([vis_feats, role_feats], dim=-1), frame_scores

        zero_frames = torch.zeros((n_total, t_len), dtype=torch.float32, device=vis_feats.device)
        return vis_feats, zero_frames

    def _encode_flat_views(
        self,
        x_flat: torch.Tensor,
        rk_flat: Optional[torch.Tensor],
        valid_flat_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fused, _ = self._encode_flat_views_with_frames(x_flat, rk_flat, valid_flat_mask=valid_flat_mask)
        return fused

    def forward_with_attention_and_frames(
        self,
        x: torch.Tensor,
        role_kinematics: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full VARS + Temporal Whistle Localization forward pass returning:
          - `logits`: `(B, 3)` play-level pooled class logits
          - `view_weights`: `(B, V)` VARS multi-view attention weights
          - `per_view_logits`: `(B, V, 3)` per-window/per-angle class logits
          - `frame_logits`: `(B, V, T)` per-frame temporal whistle localization logits
        """
        is_multiview = x.ndim == 6 or (x.ndim == 3 and x.shape[-1] == self.vis_dim)
        if not is_multiview:
            fused_single, f_scores = self._encode_flat_views_with_frames(x, role_kinematics, valid_flat_mask=None)
            ones_w = torch.ones((fused_single.shape[0], 1), dtype=torch.float32, device=fused_single.device)
            single_logits = self.head(fused_single)
            return single_logits, ones_w, single_logits.unsqueeze(1), f_scores.unsqueeze(1)

        bsz, n_views = x.shape[0], x.shape[1]
        x_flat = x.reshape(bsz * n_views, *x.shape[2:])
        rk_flat: Optional[torch.Tensor] = None
        if role_kinematics is not None:
            if role_kinematics.ndim == 4:
                rk_flat = role_kinematics.reshape(bsz * n_views, *role_kinematics.shape[2:])
            elif role_kinematics.ndim == 3 and role_kinematics.shape[0] == bsz:
                rk_flat = role_kinematics.unsqueeze(1).expand(bsz, n_views, *role_kinematics.shape[1:]).reshape(
                    bsz * n_views, *role_kinematics.shape[1:]
                )

        flat_mask: Optional[torch.Tensor] = None
        if view_mask is not None:
            vm_bool = view_mask.to(device=x.device, dtype=torch.bool)
            all_false = ~vm_bool.any(dim=-1)
            if all_false.any():
                vm_bool = vm_bool.clone()
                vm_bool[all_false, 0] = True
            flat_mask = vm_bool.reshape(bsz * n_views)
        else:
            vm_bool = None

        fused_flat, f_scores_flat = self._encode_flat_views_with_frames(x_flat, rk_flat, valid_flat_mask=flat_mask)
        fused_views = fused_flat.reshape(bsz, n_views, self.fused_dim)
        per_view_logits = self.head(fused_flat).reshape(bsz, n_views, -1)
        pooled, view_weights = self.view_aggregator(fused_views, view_mask=vm_bool)
        t_dim = f_scores_flat.shape[-1]
        return self.head(pooled), view_weights, per_view_logits, f_scores_flat.reshape(bsz, n_views, t_dim)

    def forward_with_attention(
        self,
        x: torch.Tensor,
        role_kinematics: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, view_weights, _, _ = self.forward_with_attention_and_frames(
            x, role_kinematics=role_kinematics, view_mask=view_mask
        )
        return logits, view_weights

    def forward(
        self,
        x: torch.Tensor,
        role_kinematics: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits, _ = self.forward_with_attention(x, role_kinematics=role_kinematics, view_mask=view_mask)
        return logits

    def predict_proba_with_attention(
        self,
        x: torch.Tensor,
        role_kinematics: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
        temperature_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, view_weights = self.forward_with_attention(
            x, role_kinematics=role_kinematics, view_mask=view_mask
        )
        logits_fp32 = logits.float()
        if temperature_override is not None and temperature_override > 0.0:
            temp_val = float(max(0.25, min(5.0, temperature_override)))
            probs = torch.softmax(logits_fp32 / temp_val, dim=-1)
        else:
            temp = torch.clamp(self.temperature.float(), min=0.25, max=5.0)
            probs = torch.softmax(logits_fp32 / temp, dim=-1)
        return probs, view_weights

    def predict_proba(
        self,
        x: torch.Tensor,
        role_kinematics: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
        temperature_override: Optional[float] = None,
    ) -> torch.Tensor:
        probs, _ = self.predict_proba_with_attention(
            x,
            role_kinematics=role_kinematics,
            view_mask=view_mask,
            temperature_override=temperature_override,
        )
        return probs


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
        "use_vars_multiview": True,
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
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    torch.save(payload, part_path)
    part_path.replace(dest_path)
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
    Auto-detect and load `Swin3D-S`, `Swin3D-B`, or legacy `R(2+1)D-18` checkpoints seamlessly
    (both VARS multi-view checkpoints and earlier single-view checkpoints).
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
        "use_vars_multiview": False,
    }

    if has_ckpt and checkpoint_path is not None:
        state = ckpt.get("state_dict", ckpt)
        cur_state = model.state_dict()
        restored_state = {
            k: (v.float() if isinstance(v, torch.Tensor) and v.dtype == torch.float16 else v)
            for k, v in state.items()
            if k in cur_state and cur_state[k].shape == v.shape
        }
        model.load_state_dict(restored_state, strict=False)
        if "temperature" in ckpt:
            model.temperature.fill_(float(ckpt["temperature"]))
        meta = dict(ckpt.get("metadata") or {})
        meta["checkpoint_loaded"] = True
        meta["backbone_arch"] = backbone_arch
        meta["use_role_kinematics"] = use_role
        meta["use_vars_multiview"] = bool(
            ckpt.get("use_vars_multiview") or any(k.startswith("view_aggregator.") for k in restored_state)
        )
        meta["checkpoint_path"] = str(checkpoint_path)
        logger.info(
            "Loaded AI Referee checkpoint %s (backbone=%s, role_pose=%s[%dD], vars_multiview=%s)",
            checkpoint_path.name,
            backbone_arch,
            use_role,
            role_in_dim if use_role else 0,
            meta["use_vars_multiview"],
        )

    model.eval()
    if device == "cpu" and quantize_cpu:
        model = apply_safe_cpu_dynamic_quantization(model)
        meta["quantized_cpu_int8"] = True
    else:
        model = model.to(device)
        meta["quantized_cpu_int8"] = False

    return model, meta
