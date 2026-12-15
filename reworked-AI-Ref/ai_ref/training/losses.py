"""Class-balanced Multi-Class Focal Loss + Temporal Whistle Frame Localization Loss."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassFocalLoss(nn.Module):
    """
    Focal Cross-Entropy Loss designed for 3-class basketball officiating (`no_foul`,
    `defensive_foul`, `offensive_foul`), emphasizing borderline contested plays and
    rarer offensive charges while preventing overconfident logit drift via label smoothing.
    Supports optional per-sample `sample_weights` to prioritize user-labeled fine-tuning clips.
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        gamma: float = 1.35,
        label_smoothing: float = 0.07,
    ) -> None:
        super().__init__()
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Compute focal log-softmax in FP32 to prevent FP16 AMP underflow/NaNs on T4 GPUs
        logits_fp32 = logits.float()
        num_classes = logits_fp32.shape[-1]
        log_probs = F.log_softmax(logits_fp32, dim=-1)
        probs = torch.exp(log_probs)

        with torch.no_grad():
            smooth_targets = torch.full_like(
                logits_fp32,
                fill_value=self.label_smoothing / max(1, num_classes - 1),
            )
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        focal_factor = (1.0 - probs).clamp(min=1e-6).pow(self.gamma)
        per_class_loss = -smooth_targets * focal_factor * log_probs

        if self.class_weights is not None:
            per_class_loss = per_class_loss * self.class_weights.float().unsqueeze(0)

        per_sample_loss = per_class_loss.sum(dim=-1)
        if sample_weights is not None:
            sw = sample_weights.to(device=per_sample_loss.device, dtype=torch.float32).reshape(-1)
            if sw.shape[0] == per_sample_loss.shape[0]:
                denom = sw.sum().clamp(min=1e-6)
                return (per_sample_loss * sw).sum() / denom
        return per_sample_loss.mean()


def compute_whistle_frame_loss(
    frame_logits: torch.Tensor,
    view_mask: Optional[torch.Tensor],
    whistle_targets: torch.Tensor,
    whistle_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Soft Gaussian KL temporal supervision over per-frame whistle logits `(B, V, T)`:
      - On foul views (`whistle_targets >= 0`), pulls the frame-attention peak onto the exact
        foul/whistle frame (`sigma = 0.85` for user-pinned whistle frames, `1.50` for heuristic priors).
      - On non-foul views (`whistle_targets < 0`), gently regularizes toward a flat uniform temporal
        distribution so legal-contact / non-foul windows suppress sharp whistle spikes.
    """
    scores = frame_logits.float()
    if scores.ndim == 2:
        scores = scores.unsqueeze(1)
    bsz, n_views, t_len = scores.shape
    if t_len <= 1:
        return scores.sum() * 0.0

    wtgt = whistle_targets.to(device=scores.device, dtype=torch.long).reshape(bsz, n_views)
    ww = whistle_weights.to(device=scores.device, dtype=torch.float32).reshape(bsz, n_views)
    if view_mask is not None:
        vm = view_mask.to(device=scores.device, dtype=torch.bool).reshape(bsz, n_views)
    else:
        vm = torch.ones((bsz, n_views), dtype=torch.bool, device=scores.device)

    valid = vm & (ww > 1e-6)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    log_p = F.log_softmax(scores, dim=-1)
    t_grid = torch.arange(t_len, device=scores.device, dtype=torch.float32).view(1, 1, t_len)
    t_star = wtgt.clamp(min=0, max=t_len - 1).float().unsqueeze(-1)
    sigma = torch.where(
        ww >= 2.0,
        torch.full_like(ww, 0.85),
        torch.full_like(ww, 1.50),
    ).unsqueeze(-1)

    neg_half_z2 = (-0.5 * ((t_grid - t_star) / sigma).pow(2)).clamp(min=-20.0)
    log_q = F.log_softmax(neg_half_z2, dim=-1)
    q = torch.exp(log_q)
    kl_pos = (q * (log_q - log_p)).sum(dim=-1)

    unif_val = 1.0 / float(t_len)
    log_unif = math.log(unif_val)
    kl_neg = 0.10 * (unif_val * (log_unif - log_p)).sum(dim=-1)

    per_view_kl = torch.where(wtgt >= 0, kl_pos, kl_neg)
    active_w = torch.where(valid, ww, torch.zeros_like(ww))
    return (per_view_kl * active_w).sum() / active_w.sum().clamp(min=1e-6)
