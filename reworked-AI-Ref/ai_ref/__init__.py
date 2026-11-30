"""AI Referee (`ai_ref`): Ball-Centric On-Ball Foul Detection with YOLO + Pretrained R(2+1)D-18."""

import warnings

warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

from ai_ref.constants import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    NUM_CLASSES,
    PROJECT_ROOT,
)
from ai_ref.profiles import HardwareProfile, configure_runtime_environment, get_hardware_profile

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "PROJECT_ROOT",
    "CLASS_NAMES",
    "NUM_CLASSES",
    "CLASS_TO_ID",
    "ID_TO_CLASS",
    "CLASS_DISPLAY_NAMES",
    "HardwareProfile",
    "get_hardware_profile",
    "configure_runtime_environment",
]
