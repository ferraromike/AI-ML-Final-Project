"""Training losses, temperature calibration, and unified Colab T4 / Local-Lite trainer."""

from ai_ref.training.losses import MultiClassFocalLoss
from ai_ref.training.trainer import calibrate_temperature, precompute_backbone_embeddings, train_ai_referee

__all__ = [
    "MultiClassFocalLoss",
    "calibrate_temperature",
    "precompute_backbone_embeddings",
    "train_ai_referee",
]
