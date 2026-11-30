"""Dataset, Google Drive cache, and multi-angle ball-focused preprocessing utilities."""

from ai_ref.data.dataset import (
    OnBallActionTubeDataset,
    build_dataloaders,
    compute_class_weights,
    discover_tube_files,
    harmonize_role_kinematics,
    normalize_rgb_tube,
    stratified_train_val_split,
)
from ai_ref.data.drive_cache import restore_tubes_from_drive_tar, save_tubes_to_drive_tar
from ai_ref.data.preprocess import (
    add_labeled_clip_for_tuning,
    generate_synthetic_demo_tubes,
    get_isolated_test_stems,
    get_tubes_dataset_stats,
    preprocess_onball_videos,
)

__all__ = [
    "OnBallActionTubeDataset",
    "build_dataloaders",
    "compute_class_weights",
    "discover_tube_files",
    "harmonize_role_kinematics",
    "normalize_rgb_tube",
    "stratified_train_val_split",
    "restore_tubes_from_drive_tar",
    "save_tubes_to_drive_tar",
    "add_labeled_clip_for_tuning",
    "generate_synthetic_demo_tubes",
    "get_isolated_test_stems",
    "get_tubes_dataset_stats",
    "preprocess_onball_videos",
]
