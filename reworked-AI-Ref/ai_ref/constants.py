"""Canonical constants, 3-class referee taxonomy, and path helpers for AI Referee."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

# Root directory of `reworked-AI-Ref/`
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
METADATA_DIR: Path = DATA_DIR / "metadata"
RAW_DIR: Path = DATA_DIR / "raw"
TUBES_DIR: Path = DATA_DIR / "tubes"
TEST_DIR: Path = DATA_DIR / "test"
ANNOTATED_DIR: Path = DATA_DIR / "annotated"
WEIGHTS_DIR: Path = PROJECT_ROOT / "weights"

DEFAULT_CHECKPOINT_PATH: Path = WEIGHTS_DIR / "best_ai_ref.pt"
LOCAL_LITE_CHECKPOINT_PATH: Path = WEIGHTS_DIR / "best_ai_ref_local_lite.pt"
EMBEDDING_CACHE_PATH: Path = TUBES_DIR / "r2plus1d_embeddings_cache.pt"
UNIFIED_METADATA_CSV: Path = METADATA_DIR / "onball_plays.csv"
L2M_METADATA_CSV: Path = METADATA_DIR / "l2m_onball.csv"
REPLAY_METADATA_CSV: Path = METADATA_DIR / "replay_onball.csv"

# ---------------------------------------------------------------------------
# 3-Class On-Ball AI Referee Taxonomy
# ---------------------------------------------------------------------------
CLASS_NAMES: Tuple[str, str, str] = (
    "no_foul",
    "defensive_foul",
    "offensive_foul",
)
NUM_CLASSES: int = len(CLASS_NAMES)

CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

CLASS_DISPLAY_NAMES: Dict[int, str] = {
    0: "NO FOUL (Legal On-Ball Guarding)",
    1: "DEFENSIVE ON-BALL FOUL",
    2: "OFFENSIVE ON-BALL FOUL",
}

CLASS_SHORT_BADGES: Dict[int, str] = {
    0: "LEGAL PLAY | NO FOUL",
    1: "WHISTLE: DEFENSIVE FOUL",
    2: "WHISTLE: OFFENSIVE FOUL",
}

# BGR colors for OpenCV HUD overlays
CLASS_BGR_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (80, 210, 65),    # Crisp emerald green (legal play)
    1: (55, 55, 240),    # Bright referee red (defensive foul)
    2: (30, 155, 255),   # Vivid amber-orange (offensive foul / charge)
}

OFFENSE_PLAYER_BGR: Tuple[int, int, int] = (0, 205, 255)   # Bright gold for Offense (ball-handler)
DEFENSE_PLAYER_BGR: Tuple[int, int, int] = (255, 195, 45)  # Crisp cyan-blue for Defense (primary defender)

# Hex colors for Web UI & Matplotlib charts
CLASS_HEX_COLORS: Dict[int, str] = {
    0: "#41d250",
    1: "#f03737",
    2: "#ff9b1e",
}

# ---------------------------------------------------------------------------
# Pretrained Kinetics-400 R(2+1)D-18 + Offense/Defense Role Kinematics
# ---------------------------------------------------------------------------
KINETICS_MEAN: Tuple[float, float, float] = (0.43216, 0.394666, 0.37645)
KINETICS_STD: Tuple[float, float, float] = (0.22803, 0.22145, 0.216989)
VIDEO_CHANNELS: int = 3
DEFAULT_TUBE_FRAMES: int = 16
COLAB_T4_TUBE_SIZE: int = 224
LOCAL_LITE_TUBE_SIZE: int = 112
VIDEO_EMBEDDING_DIM: int = 512

ROLE_KINEMATIC_FEATURES: Tuple[str, ...] = (
    "offense_ball_dist",
    "defense_ball_dist",
    "handler_defender_iou",
    "handler_defender_dist",
    "offense_speed",
    "defense_speed",
    "closing_velocity",
    "defender_stationary_score",
    "offense_into_defense_alignment",
    "vertical_contest_diff",
)
ROLE_KINEMATIC_DIM: int = len(ROLE_KINEMATIC_FEATURES)
ROLE_EMBEDDING_DIM: int = 128

# COCO Class IDs used by Ultralytics YOLO
COCO_PERSON_CLASS_ID: int = 0
COCO_SPORTS_BALL_CLASS_ID: int = 32

# ---------------------------------------------------------------------------
# Unified On-Ball Dataset Schema (Replay Archive + L2M Reports)
# ---------------------------------------------------------------------------
UNIFIED_METADATA_COLUMNS: Tuple[str, ...] = (
    "play_id",
    "source",
    "game_id",
    "season",
    "game_date",
    "period",
    "clock",
    "player_committing",
    "player_disadvantaged",
    "raw_call_type",
    "review_decision",
    "onball_reason",
    "class_id",
    "class_name",
    "mp4_url",
    "video_path",
    "source_url",
    "description",
)


def resolve_path(path_arg: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve POSIX or Windows relative paths reliably against `reworked-AI-Ref/`."""
    norm = str(path_arg).replace("\\", "/").strip()
    cand = Path(norm)
    if cand.is_absolute():
        return cand
    if cand.exists():
        return cand.resolve()
    if cand.parts and cand.parts[0] == PROJECT_ROOT.name:
        return (PROJECT_ROOT.parent / cand).resolve()
    return (base_dir / cand).resolve()


def ensure_data_directories() -> None:
    """Create standard project runtime directories if they do not yet exist."""
    for folder in (
        DATA_DIR,
        METADATA_DIR,
        RAW_DIR,
        TUBES_DIR,
        TEST_DIR,
        ANNOTATED_DIR,
        WEIGHTS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)
    for cls_name in CLASS_NAMES:
        (RAW_DIR / cls_name).mkdir(parents=True, exist_ok=True)
