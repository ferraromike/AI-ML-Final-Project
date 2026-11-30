"""PyTorch Dataset, Backbone-aware normalization, and Group-Stratified DataLoaders."""

from __future__ import annotations

import json
import logging
import re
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
    SWIN3D_MEAN,
    SWIN3D_STD,
    TUBES_DIR,
    resolve_path,
)
from ai_ref.data.preprocess import get_isolated_test_stems

logger = logging.getLogger("ai_ref.data.dataset")


def normalize_rgb_tube(
    rgb_tube: torch.Tensor,
    target_size: Optional[int] = None,
    backbone_arch: str = "swin3d_s",
) -> torch.Tensor:
    """
    Convert a `(3, T, H, W)` uint8 or float `[0, 1]` RGB tube into a normalized `float32`
    tensor using exact pretrained statistics (`SWIN3D_MEAN/STD` or `KINETICS_MEAN/STD`).
    """
    if rgb_tube.dtype == torch.uint8:
        x = rgb_tube.float().div(255.0)
    else:
        x = rgb_tube.float()
        if x.max() > 2.0:
            x = x.div(255.0)

    if target_size is not None and (x.shape[-2] != target_size or x.shape[-1] != target_size):
        x_tchw = x.permute(1, 0, 2, 3)
        x_resized = F.interpolate(
            x_tchw,
            size=(target_size, target_size),
            mode="bilinear",
            align_corners=False,
        )
        x = x_resized.permute(1, 0, 2, 3).contiguous()

    use_swin_stats = str(backbone_arch).lower().startswith("swin3d")
    mean_vals = SWIN3D_MEAN if use_swin_stats else KINETICS_MEAN
    std_vals = SWIN3D_STD if use_swin_stats else KINETICS_STD

    mean = torch.tensor(mean_vals, dtype=x.dtype, device=x.device).view(3, 1, 1, 1)
    std = torch.tensor(std_vals, dtype=x.dtype, device=x.device).view(3, 1, 1, 1)
    return (x - mean) / std


def augment_rgb_tube_consistent(rgb_float_01: torch.Tensor) -> torch.Tensor:
    x = rgb_float_01
    _, t_len, h, w = x.shape

    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-1])

    if torch.rand(1).item() < 0.7 and h >= 32 and w >= 32:
        scale = 0.88 + 0.12 * float(torch.rand(1).item())
        ch = max(16, int(round(h * scale)))
        cw = max(16, int(round(w * scale)))
        top = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
        left = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())
        cropped = x[:, :, top : top + ch, left : left + cw].permute(1, 0, 2, 3)
        x = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False).permute(1, 0, 2, 3)

    if torch.rand(1).item() < 0.6:
        brightness = 0.88 + 0.24 * float(torch.rand(1).item())
        contrast = 0.88 + 0.24 * float(torch.rand(1).item())
        mean_val = x.mean(dim=(0, 2, 3), keepdim=True)
        x = ((x - mean_val) * contrast + mean_val) * brightness
        x = x.clamp(0.0, 1.0)

    if t_len >= 6 and torch.rand(1).item() < 0.15:
        drop_idx = int(torch.randint(1, t_len - 1, (1,)).item())
        x = x.clone()
        x[:, drop_idx] = x[:, drop_idx - 1]

    return x.contiguous()


def _infer_base_play_id(play_id: str) -> str:
    return re.sub(r"_ang\d+$", "", play_id)


def _read_tube_index(pt_files: Sequence[Path]) -> Dict[Path, Tuple[int, str, str]]:
    """Read `(class_id, play_id, base_play_id)` from `tubes_manifest.json` or `.pt`."""
    manifest_cache: Dict[Path, Dict[str, Any]] = {}
    out: Dict[Path, Tuple[int, str, str]] = {}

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
            pid = str(entry.get("play_id") or p.stem)
            bpid = str(entry.get("base_play_id") or _infer_base_play_id(pid))
            out[p] = (int(entry["class_id"]), pid, bpid)
        else:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            pid = str(payload.get("play_id") or p.stem)
            bpid = str(payload.get("base_play_id") or _infer_base_play_id(pid))
            out[p] = (int(payload.get("class_id", 0)), pid, bpid)

    return out


def harmonize_role_kinematics(raw_kin: Any, target_frames: int = DEFAULT_TUBE_FRAMES) -> torch.Tensor:
    """Ensure any stored role/pose tensor (`10-D` legacy or `16-D` current) has shape `(T, 16)`."""
    out = torch.zeros((target_frames, ROLE_KINEMATIC_DIM), dtype=torch.float32)
    if not isinstance(raw_kin, torch.Tensor) or raw_kin.ndim != 2:
        return out
    t_copy = min(target_frames, raw_kin.shape[0])
    d_copy = min(ROLE_KINEMATIC_DIM, raw_kin.shape[1])
    out[:t_copy, :d_copy] = raw_kin[:t_copy, :d_copy].float()
    return out


class OnBallActionTubeDataset(Dataset):
    """Dataset of ball-focused `(3, T, H, W)` tubes + `(T, 16)` Role/Pose kinematics."""

    def __init__(
        self,
        pt_files: Sequence[Path],
        target_size: int = 224,
        backbone_arch: str = "swin3d_s",
        augment: bool = False,
        cached_embeddings: Optional[Dict[str, torch.Tensor]] = None,
        cache_in_ram: bool = False,
    ) -> None:
        self.pt_files: List[Path] = list(pt_files)
        self.target_size = target_size
        self.backbone_arch = backbone_arch
        self.augment = augment
        self.cached_embeddings = cached_embeddings
        self.cache_in_ram = cache_in_ram
        self._ram_cache: Dict[int, Dict[str, Any]] = {}

        idx_map = _read_tube_index(self.pt_files)
        self.labels: List[int] = [idx_map[p][0] for p in self.pt_files]
        self.play_ids: List[str] = [idx_map[p][1] for p in self.pt_files]

    def __len__(self) -> int:
        return len(self.pt_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        pt_path = self.pt_files[idx]
        play_id = self.play_ids[idx]
        label = self.labels[idx]

        if self.cache_in_ram and idx in self._ram_cache:
            payload = self._ram_cache[idx]
        else:
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            if self.cache_in_ram:
                self._ram_cache[idx] = {
                    "rgb_tube": payload["rgb_tube"],
                    "role_kinematics": payload.get("role_kinematics"),
                }
        role_tensor = harmonize_role_kinematics(payload.get("role_kinematics"))
        if self.augment:
            role_tensor = role_tensor + 0.02 * torch.randn_like(role_tensor)

        if self.cached_embeddings is not None and play_id in self.cached_embeddings:
            emb = self.cached_embeddings[play_id].float()
            return emb, role_tensor, torch.tensor(label, dtype=torch.long), play_id

        raw_tube: torch.Tensor = payload["rgb_tube"]
        x = raw_tube.float().div(255.0) if raw_tube.dtype == torch.uint8 else raw_tube.float()
        if self.augment:
            x = augment_rgb_tube_consistent(x)

        norm_tube = normalize_rgb_tube(x, target_size=self.target_size, backbone_arch=self.backbone_arch)
        return norm_tube, role_tensor, torch.tensor(label, dtype=torch.long), play_id


def discover_tube_files(tubes_dir: Path = TUBES_DIR, max_samples: int = 0) -> List[Path]:
    resolved = resolve_path(tubes_dir)
    if not resolved.exists():
        return []
    test_stems = get_isolated_test_stems()
    files: List[Path] = []
    for f in sorted(resolved.glob("*.pt")):
        base_stem = _infer_base_play_id(f.stem)
        if "cache" in f.stem.lower() or f.stem in test_stems or base_stem in test_stems:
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
    """
    Leakage-proof group-stratified split: groups multi-angle tubes by `base_play_id`
    so multiple replay angles of the same NBA play never straddle train and validation!
    """
    rng = np.random.default_rng(seed)
    idx_map = _read_tube_index(pt_files)

    groups_by_class: Dict[int, Dict[str, List[Path]]] = {c: {} for c in range(NUM_CLASSES)}
    for p in pt_files:
        cid, _, bpid = idx_map[p]
        groups_by_class.setdefault(cid, {}).setdefault(bpid, []).append(p)

    train_files: List[Path] = []
    val_files: List[Path] = []
    for cid, grp_dict in groups_by_class.items():
        grp_keys = list(grp_dict.keys())
        if not grp_keys:
            continue
        perm = list(rng.permutation(len(grp_keys)))
        shuffled_keys = [grp_keys[i] for i in perm]
        if len(shuffled_keys) == 1:
            for p in grp_dict[shuffled_keys[0]]:
                train_files.append(p)
            continue
        n_val = max(1, int(round(len(shuffled_keys) * val_ratio)))
        n_val = min(n_val, len(shuffled_keys) - 1)
        for k in shuffled_keys[:n_val]:
            val_files.extend(grp_dict[k])
        for k in shuffled_keys[n_val:]:
            train_files.extend(grp_dict[k])

    if not val_files and len(train_files) >= 2:
        val_files.append(train_files.pop(-1))

    return train_files, val_files


def compute_class_weights(labels: Sequence[int]) -> torch.Tensor:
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
    backbone_arch: str = "swin3d_s",
    num_workers: int = 0,
    cached_embeddings: Optional[Dict[str, torch.Tensor]] = None,
    cache_in_ram: bool = False,
) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
    train_ds = OnBallActionTubeDataset(
        train_files,
        target_size=target_size,
        backbone_arch=backbone_arch,
        augment=(cached_embeddings is None),
        cached_embeddings=cached_embeddings,
        cache_in_ram=cache_in_ram,
    )
    val_ds = OnBallActionTubeDataset(
        val_files,
        target_size=target_size,
        backbone_arch=backbone_arch,
        augment=False,
        cached_embeddings=cached_embeddings,
        cache_in_ram=cache_in_ram,
    )

    class_weights = compute_class_weights(train_ds.labels)
    label_counts = Counter(train_ds.labels)
    sample_weights = [1.0 / max(1, label_counts[y]) for y in train_ds.labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    pin = torch.cuda.is_available()
    use_persist = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=use_persist,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=use_persist,
    )
    return train_loader, val_loader, class_weights
