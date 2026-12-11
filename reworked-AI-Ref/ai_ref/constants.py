"""Canonical constants, 3-class referee taxonomy, 16-D Role+Pose schema, and path helpers."""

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
EMBEDDING_CACHE_PATH: Path = TUBES_DIR / "backbone_embeddings_cache.pt"
UNIFIED_METADATA_CSV: Path = METADATA_DIR / "onball_plays.csv"
L2M_METADATA_CSV: Path = METADATA_DIR / "l2m_onball.csv"
REPLAY_METADATA_CSV: Path = METADATA_DIR / "replay_onball.csv"
TEST_METADATA_CSV: Path = METADATA_DIR / "test_onball.csv"

# Default Whistle Sensitivity & Calibration Bounds (centered around 0.65)
DEFAULT_WHISTLE_SENSITIVITY: float = 0.65
MIN_WHISTLE_SENSITIVITY: float = 0.25
MAX_WHISTLE_SENSITIVITY: float = 0.95

# Fine-tuned Basketball Broadcast YOLOv11s Detector (12 basketball classes: ball_vis_*, player-in-possession, referee, rim)
BASKETBALL_YOLO_HF_URL: str = (
    "https://huggingface.co/boris-gans/basketball-yolo11s-detect/resolve/main/best.pt"
)
BASKETBALL_YOLO_FILENAME: str = "basketball_yolo11s.pt"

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

OFFENSE_PLAYER_BGR: Tuple[int, int, int] = (0, 205, 255)   # Gold for Offense (ball-handler)
DEFENSE_PLAYER_BGR: Tuple[int, int, int] = (255, 195, 45)  # Cyan-blue for Defense (primary contester)

# Hex colors for Web UI & Matplotlib charts
CLASS_HEX_COLORS: Dict[int, str] = {
    0: "#41d250",
    1: "#f03737",
    2: "#ff9b1e",
}

# ---------------------------------------------------------------------------
# Pretrained Video Backbone Specifications (Swin3D-S & R(2+1)D-18)
# ---------------------------------------------------------------------------
SWIN3D_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
SWIN3D_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
KINETICS_MEAN: Tuple[float, float, float] = (0.43216, 0.394666, 0.37645)
KINETICS_STD: Tuple[float, float, float] = (0.22803, 0.22145, 0.216989)

VIDEO_CHANNELS: int = 3
DEFAULT_TUBE_FRAMES: int = 16
COLAB_T4_TUBE_SIZE: int = 224
LOCAL_LITE_TUBE_SIZE: int = 112

SWIN3D_S_EMBEDDING_DIM: int = 768
VIDEO_EMBEDDING_DIM: int = 512  # Legacy R(2+1)D-18 visual dim

# 16-D Offense/Defense Role + YOLOv11-Pose 2-Player Contact Feature Vector
ROLE_KINEMATIC_FEATURES: Tuple[str, ...] = (
    # [0..9] Offense vs. Defense Role & Trajectory Physics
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
    # [10..15] YOLOv11-Pose 2-Player Skeletal Contact Mechanics
    "def_wrist_to_off_arm_dist",
    "def_wrist_to_ball_dist",
    "torso_hip_penetration",
    "defender_verticality_cos",
    "offense_elbow_push_ext",
    "lower_body_landing_intrusion",
)
ROLE_KINEMATIC_DIM: int = len(ROLE_KINEMATIC_FEATURES)
LEGACY_ROLE_KINEMATIC_DIM: int = 10
ROLE_EMBEDDING_DIM: int = 192

# COCO Class IDs used when running fallback COCO YOLO
COCO_PERSON_CLASS_ID: int = 0
COCO_SPORTS_BALL_CLASS_ID: int = 32

# Basketball-Fine-Tuned YOLO11s (`boris-gans/basketball-yolo11s-detect`) Class IDs
BBALL_BALL_CLASS_IDS: Tuple[int, ...] = (0, 1, 2, 3)  # ball-in-basket, ball_vis_full, ball_vis_partial, ball_vis_visible
BBALL_PLAYER_CLASS_IDS: Tuple[int, ...] = (5, 6, 7, 8, 9)
BBALL_OFFENSE_ACTION_CLASS_IDS: Tuple[int, ...] = (6, 7, 8)  # player-in-possession, jump-shot, layup-dunk
BBALL_DEFENSE_BLOCK_CLASS_IDS: Tuple[int, ...] = (9,)        # player-shot-block
BBALL_REFEREE_CLASS_ID: int = 10
BBALL_RIM_CLASS_ID: int = 11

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


def list_available_checkpoints() -> list[Path]:
    """Return all `.pt` model checkpoints inside `weights/` (excluding YOLO detector weights)."""
    if not WEIGHTS_DIR.exists():
        return []
    skip_prefixes = ("yolo", "basketball_yolo")
    found = [
        p
        for p in sorted(WEIGHTS_DIR.glob("*.pt"))
        if not any(p.name.lower().startswith(pref) for pref in skip_prefixes)
    ]
    return found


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
