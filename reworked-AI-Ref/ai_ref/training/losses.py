"""Class-balanced Multi-Class Focal Cross-Entropy Loss with Label Smoothing."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassFocalLoss(nn.Module):
    """
    Focal Cross-Entropy Loss designed for 3-class basketball officiating (`no_foul`,
    `defensive_foul`, `offensive_foul`), emphasizing borderline contested plays and
    rarer offensive charges while preventing overconfident logit drift via label smoothing.
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[-1]
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        with torch.no_grad():
            smooth_targets = torch.full_like(
                logits,
                fill_value=self.label_smoothing / max(1, num_classes - 1),
            )
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        focal_factor = (1.0 - probs).pow(self.gamma)
        per_class_loss = -smooth_targets * focal_factor * log_probs

        if self.class_weights is not None:
            per_class_loss = per_class_loss * self.class_weights.unsqueeze(0)

        return per_class_loss.sum(dim=-1).mean()
