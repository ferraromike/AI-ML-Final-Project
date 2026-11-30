"""Spatiotemporal model definitions (`Swin3D-S` / `R(2+1)D-18`) and portable checkpoint loaders."""

from ai_ref.models.r2plus1d_referee import (
    BallCentricR2Plus1DReferee,
    BallCentricRefereeModel,
    OffenseDefenseRoleEncoder,
    RefereeDecisionHead,
    apply_safe_cpu_dynamic_quantization,
    load_referee_checkpoint,
    save_referee_checkpoint,
)

__all__ = [
    "BallCentricR2Plus1DReferee",
    "BallCentricRefereeModel",
    "OffenseDefenseRoleEncoder",
    "RefereeDecisionHead",
    "apply_safe_cpu_dynamic_quantization",
    "load_referee_checkpoint",
    "save_referee_checkpoint",
]
