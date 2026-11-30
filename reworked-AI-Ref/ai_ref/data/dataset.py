"""PyTorch Dataset, Kinetics normalization, video augmentations, and stratified DataLoaders."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ai_ref.constants import (
     DEFAULT_TUBE_FRAMES,
    KINETICS_MEAN,
    KINETICS_STD,
    NUM_CLASSES,
    ROLE_KINEMATIC_DIM,
    TUBES_DIR,
    resolve_path,
)
from ai_ref.data.preprocess import get_isolated_test_stems

logger = logging.getLogger("ai_ref.data.dataset")


def normalize_rgb_tube(
    rgb_tube: torch.Tensor,
    target_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Convert a `(3, T, H, W)` uint8 or float `[0, 1]` RGB tube into a Kinetics-400 normalized
    `float32` tensor `(3, T, target_size, target_size)`.
    """
    if rgb_tube.dtype == torch.uint8:
        x = rgb_tube.float().div(255.0)
    else:
        x = rgb_tube.float()
        if x.max() > 2.0:
            x = x.div(255.0)

    if target_size is not None and (x.shape[-2] != target_size or x.shape[-1] != target_size):
        # Reshape `(3, T, H, W)` -> `(T, 3, H, W)` for fast 2D bilinear resize
        x_tchw = x.permute(1, 0, 2, 3)
        x_resized = F.interpolate(
            x_tchw,
            size=(target_size, target_size),
            mode="bilinear",
            align_corners=False,
        )
        x = x_resized.permute(1, 0, 2, 3).contiguous()

    mean = torch.tensor(KINETICS_MEAN, dtype=x.dtype, device=x.device).view(3, 1, 1, 1)
    std = torch.tensor(KINETICS_STD, dtype=x.dtype, device=x.device).view(3, 1, 1, 1)
    return (x - mean) / std


def augment_rgb_tube_consistent(rgb_float_01: torch.Tensor) -> torch.Tensor:
    """
    Apply temporally consistent spatial/photometric augmentations across all `T` frames
    of a `(3, T, H, W)` float `[0, 1]` action tube.
    """
    x = rgb_float_01
    _, t_len, h, w = x.shape

    # 1. Random horizontal flip (50%): basketball foul physics are horizontally symmetric
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-1])

    # 2. Random mild zoom-crop (88% - 100% scale) keeping the ball near center
    if torch.rand(1).item() < 0.7 and h >= 32 and w >= 32:
        scale = 0.88 + 0.12 * float(torch.rand(1).item())
        ch = max(16, int(round(h * scale)))
        cw = max(16, int(round(w * scale)))
        top = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
        left = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())
        cropped = x[:, :, top : top + ch, left : left + cw].permute(1, 0, 2, 3)
        x = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False).permute(1, 0, 2, 3)

    # 3. Temporally consistent brightness & contrast jitter
    if torch.rand(1).item() < 0.6:
        brightness = 0.88 + 0.24 * float(torch.rand(1).item())
        contrast = 0.88 + 0.24 * float(torch.rand(1).item())
        mean_val = x.mean(dim=(0, 2, 3), keepdim=True)
        x = ((x - mean_val) * contrast + mean_val) * brightness
        x = x.clamp(0.0, 1.0)

    # 4. Random single-frame temporal jitter / repetition (15% chance)
    if t_len >= 6 and torch.rand(1).item() < 0.15:
        drop_idx = int(torch.randint(1, t_len - 1, (1,)).item())
        x = x.clone()
        x[:, drop_idx] = x[:, drop_idx - 1]

    return x.contiguous()


def _read_tube_index(pt_files: Sequence[Path]) -> Dict[Path, Tuple[int, str]]:
    """Read `(class_id, play_id)` from `tubes_manifest.json` when available, falling back to `.pt`."""
    manifest_cache: Dict[Path, Dict[str, Any]] = {}
    out: Dict[Path, Tuple[int, str]] = {}

    for p in pt_files:
        parent = p.parent
        if parent not in manifest_cache:
            mfile = parent / "tubes_manifest.json"
            if mfile.exists():
                try:
                    manifest_cache[parent] = json.loads(mfile.read_text(encoding="utf-8"))
                except Exception:
                    manifest_cache[parent] = {}
            else:
                manifest_cache[parent] = {}

        entry = manifest_cache[parent].get(p.name)
        if isinstance(entry, dict) and "class_id" in entry:
            out[p] = (int(entry["class_id"]), str(entry.get("play_id") or p.stem))
        else:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            out[p] = (int(payload.get("class_id", 0)), str(payload.get("play_id") or p.stem))

    return out


class OnBallActionTubeDataset(Dataset):
    """Dataset of ball-centered `(3, T, H, W)` action tubes (or cached `512-D` embeddings)."""

    def __init__(
        self,
        pt_files: Sequence[Path],
        target_size: int = 224,
        augment: bool = False,
        cached_embeddings: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        self.pt_files: List[Path] = list(pt_files)
        self.target_size = target_size
        self.augment = augment
        self.cached_embeddings = cached_embeddings

        idx_map = _read_tube_index(self.pt_files)
        self.labels: List[int] = [idx_map[p][0] for p in self.pt_files]
        self.play_ids: List[str] = [idx_map[p][1] for p in self.pt_files]

    def __len__(self) -> int:
        return len(self.pt_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        pt_path = self.pt_files[idx]
        play_id = self.play_ids[idx]
        label = self.labels[idx]

        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        role_kin = payload.get("role_kinematics")
        if isinstance(role_kin, torch.Tensor) and role_kin.ndim == 2 and role_kin.shape[-1] == ROLE_KINEMATIC_DIM:
            role_tensor = role_kin.float()
        else:
            role_tensor = torch.zeros((DEFAULT_TUBE_FRAMES, ROLE_KINEMATIC_DIM), dtype=torch.float32)

        if self.augment:
            # Mild Gaussian noise regularization on kinematic trajectory during training
            role_tensor = role_tensor + 0.02 * torch.randn_like(role_tensor)

        if self.cached_embeddings is not None and play_id in self.cached_embeddings:
            emb = self.cached_embeddings[play_id].float()
            return emb, role_tensor, torch.tensor(label, dtype=torch.long), play_id

        raw_tube: torch.Tensor = payload["rgb_tube"]
        if raw_tube.dtype == torch.uint8:
            x = raw_tube.float().div(255.0)
        else:
            x = raw_tube.float()

        if self.augment:
            x = augment_rgb_tube_consistent(x)

        norm_tube = normalize_rgb_tube(x, target_size=self.target_size)
        return norm_tube, role_tensor, torch.tensor(label, dtype=torch.long), play_id


def discover_tube_files(tubes_dir: Path = TUBES_DIR, max_samples: int = 0) -> List[Path]:
    """Discover preprocessed `.pt` tube files while strictly excluding `data/test/` stems and caches."""
    resolved = resolve_path(tubes_dir)
    if not resolved.exists():
        return []
    test_stems = get_isolated_test_stems()
    files: List[Path] = []
    for f in sorted(resolved.glob("*.pt")):
        if "cache" in f.stem.lower() or f.stem in test_stems:
            continue
        files.append(f)
    if max_samples > 0:
        files = files[:max_samples]
    return files


def stratified_train_val_split(
    pt_files: Sequence[Path],
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[List[Path], List[Path]]:
    """Split `.pt` action tube files into stratified train and validation subsets."""
    rng = np.random.default_rng(seed)
    idx_map = _read_tube_index(pt_files)
    by_class: Dict[int, List[Path]] = {c: [] for c in range(NUM_CLASSES)}
    for p in pt_files:
        cid = idx_map[p][0]
        by_class.setdefault(cid, []).append(p)

    train_files: List[Path] = []
    val_files: List[Path] = []
    for cid, bucket in by_class.items():
        if not bucket:
            continue
        perm = list(rng.permutation(len(bucket)))
        shuffled = [bucket[i] for i in perm]
        if len(shuffled) == 1:
            train_files.extend(shuffled)
            continue
        n_val = max(1, int(round(len(shuffled) * val_ratio)))
        n_val = min(n_val, len(shuffled) - 1)
        val_files.extend(shuffled[:n_val])
        train_files.extend(shuffled[n_val:])

    return train_files, val_files


def compute_class_weights(labels: Sequence[int]) -> torch.Tensor:
    """Compute inverse-frequency normalized weights across the 3 classes."""
    counts = Counter(int(y) for y in labels)
    total = max(1, len(labels))
    weights = []
    for c in range(NUM_CLASSES):
        cnt = counts.get(c, 0)
        w = (total / (NUM_CLASSES * cnt)) if cnt > 0 else 1.0
        weights.append(float(np.clip(w, 0.35, 3.50)))
    w_tensor = torch.tensor(weights, dtype=torch.float32)
    return w_tensor / w_tensor.mean()


def build_dataloaders(
    train_files: Sequence[Path],
    val_files: Sequence[Path],
    target_size: int,
    batch_size: int,
    num_workers: int = 0,
    cached_embeddings: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
    """Create class-balanced training DataLoader, validation DataLoader, and class weight tensor."""
    train_ds = OnBallActionTubeDataset(
        train_files,
        target_size=target_size,
        augment=(cached_embeddings is None),
        cached_embeddings=cached_embeddings,
    )
    val_ds = OnBallActionTubeDataset(
        val_files,
        target_size=target_size,
        augment=False,
        cached_embeddings=cached_embeddings,
    )

    class_weights = compute_class_weights(train_ds.labels)
    label_counts = Counter(train_ds.labels)
    sample_weights = [1.0 / max(1, label_counts[y]) for y in train_ds.labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, class_weights
