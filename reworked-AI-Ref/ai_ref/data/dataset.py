"""PyTorch Datasets (Single-Tube & VARS Multi-View Play Bags), Synced Augmentation & Leakage-Proof Splits."""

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
from torch.utils.data import DataLoader, Dataset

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


def augment_tube_and_role_consistent(
    rgb_float_01: torch.Tensor,
    role_tensor: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Synchronized spatiotemporal augmentation over `(rgb_tube, role_kinematics)`:
      - Horizontal mirror (all 16 Euclidean/speed/dot-product role features are mirror-invariant).
      - Conservative spatial jitter `[0.90, 1.00]` preserving peripheral wrists and ball.
      - Photometric brightness/contrast jitter.
      - Synchronized temporal frame repeat applied identically to BOTH `rgb_float_01` and `role_tensor`.
    """
    x = rgb_float_01
    rk = role_tensor.clone()
    _, t_len, h, w = x.shape

    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[-1])

    if torch.rand(1).item() < 0.65 and h >= 32 and w >= 32:
        scale = 0.90 + 0.10 * float(torch.rand(1).item())
        ch = max(16, int(round(h * scale)))
        cw = max(16, int(round(w * scale)))
        top = int(torch.randint(0, max(1, h - ch + 1), (1,)).item())
        left = int(torch.randint(0, max(1, w - cw + 1), (1,)).item())
        cropped = x[:, :, top : top + ch, left : left + cw].permute(1, 0, 2, 3)
        x = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False).permute(1, 0, 2, 3)

    if torch.rand(1).item() < 0.6:
        brightness = 0.90 + 0.20 * float(torch.rand(1).item())
        contrast = 0.90 + 0.20 * float(torch.rand(1).item())
        mean_val = x.mean(dim=(0, 2, 3), keepdim=True)
        x = ((x - mean_val) * contrast + mean_val) * brightness
        x = x.clamp(0.0, 1.0)

    if t_len >= 6 and torch.rand(1).item() < 0.15:
        drop_idx = int(torch.randint(1, t_len - 1, (1,)).item())
        x = x.clone()
        x[:, drop_idx] = x[:, drop_idx - 1]
        if drop_idx < rk.shape[0]:
            rk[drop_idx] = rk[drop_idx - 1]

    rk = (rk + 0.015 * torch.randn_like(rk)).clamp(-2.0, 2.5)
    return x.contiguous(), rk.contiguous()


def augment_rgb_tube_consistent(rgb_float_01: torch.Tensor) -> torch.Tensor:
    dummy_rk = torch.zeros((rgb_float_01.shape[1], ROLE_KINEMATIC_DIM), dtype=torch.float32)
    aug_x, _ = augment_tube_and_role_consistent(rgb_float_01, dummy_rk)
    return aug_x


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


def _prepare_uint8_tube(raw_tube: torch.Tensor, target_size: int) -> torch.Tensor:
    """Return compact `(3, T, target_size, target_size)` `uint8` tensor (4x smaller IPC/PCIe transfer)."""
    if raw_tube.dtype != torch.uint8:
        x_u8 = (raw_tube.float() * (255.0 if raw_tube.max() <= 2.0 else 1.0)).round().clamp(0, 255).to(torch.uint8)
    else:
        x_u8 = raw_tube
    if x_u8.shape[-2] == target_size and x_u8.shape[-1] == target_size:
        return x_u8.contiguous()
    x_f = x_u8.float().permute(1, 0, 2, 3)
    x_res = F.interpolate(x_f, size=(target_size, target_size), mode="bilinear", align_corners=False)
    return x_res.round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3).contiguous()


@torch.no_grad()
def gpu_prepare_video_batch(
    x_in: torch.Tensor,
    rk_in: torch.Tensor,
    backbone_arch: str = "swin3d_s",
    augment: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized on-GPU (`cuda` / `mps`) `uint8 -> float32` augmentation & normalization:
      - Cuts DataLoader CPU work and PCIe H2D transfer bandwidth by 4x (`uint8` vs `float32`).
      - Supports both single-view `(B, 3, T, H, W)` and multi-view bags `(B, V, 3, T, H, W)`.
    """
    if x_in.dtype != torch.uint8:
        return x_in, rk_in

    is_multiview = x_in.ndim == 6
    if is_multiview:
        bsz, n_views, ch, t_len, h, w = x_in.shape
        x = x_in.reshape(bsz * n_views, ch, t_len, h, w).float().div_(255.0)
        rk = rk_in.reshape(bsz * n_views, rk_in.shape[2], rk_in.shape[3]).clone()
    else:
        x = x_in.float().div_(255.0)
        rk = rk_in.clone()
        _, t_len, h, w = x.shape[1:]

    n_flat = x.shape[0]
    if augment and n_flat > 0:
        flip_mask = torch.rand((n_flat, 1, 1, 1, 1), device=x.device) < 0.5
        x = torch.where(flip_mask, torch.flip(x, dims=[-1]), x)

        if h >= 32 and w >= 32 and float(torch.rand(1).item()) < 0.65:
            scale = 0.90 + 0.10 * float(torch.rand(1).item())
            ch_sz = max(16, int(round(h * scale)))
            cw_sz = max(16, int(round(w * scale)))
            top = int(torch.randint(0, max(1, h - ch_sz + 1), (1,)).item())
            left = int(torch.randint(0, max(1, w - cw_sz + 1), (1,)).item())
            cropped = x[:, :, :, top : top + ch_sz, left : left + cw_sz].permute(0, 2, 1, 3, 4)
            flat_bt = cropped.reshape(n_flat * t_len, 3, ch_sz, cw_sz)
            resized = F.interpolate(flat_bt, size=(h, w), mode="bilinear", align_corners=False)
            x = resized.reshape(n_flat, t_len, 3, h, w).permute(0, 2, 1, 3, 4).contiguous()

        if float(torch.rand(1).item()) < 0.6:
            bright = 0.90 + 0.20 * torch.rand((n_flat, 1, 1, 1, 1), device=x.device, dtype=x.dtype)
            contr = 0.90 + 0.20 * torch.rand((n_flat, 1, 1, 1, 1), device=x.device, dtype=x.dtype)
            mean_v = x.mean(dim=(1, 3, 4), keepdim=True)
            x = ((x - mean_v) * contr + mean_v).mul_(bright).clamp_(0.0, 1.0)

        if t_len >= 6 and float(torch.rand(1).item()) < 0.15:
            drop_idx = int(torch.randint(1, t_len - 1, (1,)).item())
            x[:, :, drop_idx] = x[:, :, drop_idx - 1]
            if drop_idx < rk.shape[1]:
                rk[:, drop_idx] = rk[:, drop_idx - 1]

        rk.add_(0.015 * torch.randn_like(rk)).clamp_(-2.0, 2.5)

    use_swin_stats = str(backbone_arch).lower().startswith("swin3d")
    mean_vals = SWIN3D_MEAN if use_swin_stats else KINETICS_MEAN
    std_vals = SWIN3D_STD if use_swin_stats else KINETICS_STD
    mean = torch.tensor(mean_vals, dtype=x.dtype, device=x.device).view(1, 3, 1, 1, 1)
    std = torch.tensor(std_vals, dtype=x.dtype, device=x.device).view(1, 3, 1, 1, 1)
    x = x.sub_(mean).div_(std)

    if is_multiview:
        x = x.reshape(bsz, n_views, 3, t_len, h, w)
        rk = rk.reshape(bsz, n_views, rk_in.shape[2], rk_in.shape[3])
    return x, rk


class OnBallActionTubeDataset(Dataset):
    """Single-tube dataset `(3, T, H, W)` + `(T, 16)` Role/Pose kinematics."""

    def __init__(
        self,
        pt_files: Sequence[Path],
        target_size: int = 224,
        backbone_arch: str = "swin3d_s",
        augment: bool = False,
        cached_embeddings: Optional[Dict[str, torch.Tensor]] = None,
        cache_in_ram: bool = False,
        return_uint8_for_gpu: bool = False,
    ) -> None:
        self.pt_files: List[Path] = list(pt_files)
        self.target_size = target_size
        self.backbone_arch = backbone_arch
        self.augment = augment
        self.cached_embeddings = cached_embeddings
        self.cache_in_ram = cache_in_ram
        self.return_uint8_for_gpu = return_uint8_for_gpu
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

        if self.cached_embeddings is not None and play_id in self.cached_embeddings:
            if self.augment:
                role_tensor = (role_tensor + 0.015 * torch.randn_like(role_tensor)).clamp(-2.0, 2.5)
            emb = self.cached_embeddings[play_id].float()
            return emb, role_tensor, torch.tensor(label, dtype=torch.long), play_id

        raw_tube: torch.Tensor = payload["rgb_tube"]
        if self.return_uint8_for_gpu:
            u8_tube = _prepare_uint8_tube(raw_tube, self.target_size)
            return u8_tube, role_tensor, torch.tensor(label, dtype=torch.long), play_id

        x = raw_tube.float().div(255.0) if raw_tube.dtype == torch.uint8 else raw_tube.float()
        if self.augment:
            x, role_tensor = augment_tube_and_role_consistent(x, role_tensor)

        norm_tube = normalize_rgb_tube(x, target_size=self.target_size, backbone_arch=self.backbone_arch)
        return norm_tube, role_tensor, torch.tensor(label, dtype=torch.long), play_id


def _extract_whistle_supervision(
    payload: Dict[str, Any],
    role_tensor: torch.Tensor,
    label: int,
) -> Tuple[int, float]:
    """Return `(whistle_target_idx in [-1..T-1], whistle_loss_weight)` for a single 16-frame view."""
    t_len = max(1, int(role_tensor.shape[0]))
    is_user_sup = bool(payload.get("user_whistle_supervised", False))
    if int(label) == 0:
        return -1, (1.25 if is_user_sup else 0.30)

    raw_tgt = payload.get("whistle_target_idx")
    if raw_tgt is not None and int(raw_tgt) >= 0:
        tgt_i = int(np.clip(int(raw_tgt), 0, t_len - 1))
        return tgt_i, (2.50 if is_user_sup else 0.85)

    # Heuristic peak collision frame inside the 16-frame kinematic sequence for pre-existing scraped tubes
    t_idx = torch.arange(t_len, dtype=torch.float32)
    center_prior = torch.exp(-0.5 * ((t_idx - 0.5 * (t_len - 1)) / max(1.0, 0.35 * t_len)) ** 2)
    iou = role_tensor[:, 2] if role_tensor.shape[1] > 2 else torch.zeros(t_len)
    closing = role_tensor[:, 6].clamp(min=0.0) if role_tensor.shape[1] > 6 else torch.zeros(t_len)
    torso_pen = role_tensor[:, 12] if role_tensor.shape[1] > 12 else torch.zeros(t_len)
    score = 0.38 * iou + 0.34 * torso_pen + 0.18 * closing + 0.14 * center_prior
    return int(torch.argmax(score).item()), 0.45


class OnBallPlayBagDataset(Dataset):
    """
    VARS-Style Multi-View Play-Grouped Dataset:
      - Groups multi-angle `.pt` tubes (`_ang0`, `_ang1`, ...) of the same `base_play_id` into one
        play bag `(views_x, views_role, view_mask, label, base_play_id)` of up to `max_views` views.
      - Supports optional `return_whistle_meta=True` exposing per-view `whistle_target_idx`,
        `whistle_weight`, and `sample_loss_weight` (up-weighting user-annotated plays & whistle frames).
    """

    def __init__(
        self,
        pt_files: Sequence[Path],
        target_size: int = 224,
        backbone_arch: str = "swin3d_s",
        max_views: int = 2,
        augment: bool = False,
        cached_embeddings: Optional[Dict[str, torch.Tensor]] = None,
        cache_in_ram: bool = False,
        return_uint8_for_gpu: bool = False,
        return_whistle_meta: bool = False,
    ) -> None:
        self.target_size = target_size
        self.backbone_arch = backbone_arch
        self.max_views = max(1, int(max_views))
        self.augment = augment
        self.cached_embeddings = cached_embeddings
        self.cache_in_ram = cache_in_ram
        self.return_uint8_for_gpu = return_uint8_for_gpu
        self.return_whistle_meta = return_whistle_meta
        self._ram_cache: Dict[Path, Dict[str, Any]] = {}

        idx_map = _read_tube_index(pt_files)
        grouped: Dict[str, List[Tuple[Path, str, int]]] = {}
        for p in pt_files:
            cid, pid, bpid = idx_map[p]
            grouped.setdefault(bpid, []).append((p, pid, cid))

        self.play_bags: List[Tuple[str, int, List[Tuple[Path, str]]]] = []
        self.labels: List[int] = []
        self.play_ids: List[str] = []

        for bpid, items in grouped.items():
            items_sorted = sorted(items, key=lambda it: it[1])
            cls_id = int(items_sorted[0][2])
            views_list = [(it[0], it[1]) for it in items_sorted]
            self.play_bags.append((bpid, cls_id, views_list))
            self.labels.append(cls_id)
            self.play_ids.append(bpid)

        # Causal Inverse-Propensity Domain De-Confounding across broadcast (`l2m_`) vs replay (`rep_`) sources:
        # Prevents visual/kinematic heads from associating camera zoom/FPS (`rep_` vs `l2m_`) with foul sub-type
        # while preserving exact 1:1:1 marginal class weights.
        self.domain_ipw: List[float] = [1.0] * len(self.play_bags)
        dom_tags: List[str] = []
        for bpid, _, _ in self.play_bags:
            clean_id = bpid[5:] if bpid.startswith("user_") else bpid
            if clean_id.startswith("rep_"):
                dom_tags.append("rep")
            elif clean_id.startswith("l2m_") or clean_id[:3].isdigit():
                dom_tags.append("l2m")
            else:
                dom_tags.append("other")
        has_both_domains = ("l2m" in dom_tags) and ("rep" in dom_tags)
        if has_both_domains and len(self.play_bags) >= 18:
            dom_totals: Dict[str, float] = {}
            dom_cls_counts: Dict[Tuple[int, str], float] = {}
            for (_, cid, _), dtag in zip(self.play_bags, dom_tags):
                dom_totals[dtag] = dom_totals.get(dtag, 0.0) + 1.0
                dom_cls_counts[(cid, dtag)] = dom_cls_counts.get((cid, dtag), 0.0) + 1.0
            raw_ipw: List[float] = []
            for (_, cid, _), dtag in zip(self.play_bags, dom_tags):
                dtot = dom_totals.get(dtag, 0.0)
                dcc = dom_cls_counts.get((cid, dtag), 0.0)
                if dtag in ("l2m", "rep") and dtot >= 4.0 and dcc > 0.0:
                    p_c_given_d = dcc / dtot
                    w_ipw = float(np.clip(((1.0 / float(NUM_CLASSES)) / p_c_given_d) ** 0.72, 0.45, 3.25))
                else:
                    w_ipw = 1.0
                raw_ipw.append(w_ipw)
            # Re-normalize within each class so marginal class totals remain unchanged (exact 1:1:1 on balanced splits)
            cls_sums: Dict[int, float] = {}
            cls_cnts: Dict[int, int] = {}
            for (_, cid, _), wv in zip(self.play_bags, raw_ipw):
                cls_sums[cid] = cls_sums.get(cid, 0.0) + wv
                cls_cnts[cid] = cls_cnts.get(cid, 0) + 1
            self.domain_ipw = [
                wv * (float(cls_cnts[cid]) / max(1e-6, cls_sums[cid]))
                for (_, cid, _), wv in zip(self.play_bags, raw_ipw)
            ]

    def __len__(self) -> int:
        return len(self.play_bags)

    def _load_single_view(self, pt_path: Path, play_id: str, label: int) -> Tuple[torch.Tensor, torch.Tensor, int, float]:
        if self.cache_in_ram and pt_path in self._ram_cache:
            payload = self._ram_cache[pt_path]
        else:
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            if self.cache_in_ram:
                self._ram_cache[pt_path] = {
                    "rgb_tube": payload["rgb_tube"],
                    "role_kinematics": payload.get("role_kinematics"),
                    "whistle_target_idx": payload.get("whistle_target_idx"),
                    "user_whistle_supervised": payload.get("user_whistle_supervised", False),
                }

        role_tensor = harmonize_role_kinematics(payload.get("role_kinematics"))
        w_tgt, w_weight = _extract_whistle_supervision(payload, role_tensor, label)
        if self.cached_embeddings is not None and play_id in self.cached_embeddings:
            emb = self.cached_embeddings[play_id].float()
            if self.augment:
                role_tensor = (role_tensor + 0.015 * torch.randn_like(role_tensor)).clamp(-2.0, 2.5)
                emb_std = emb.std().clamp(min=0.05)
                emb = emb + 0.04 * emb_std * torch.randn_like(emb)
            return emb, role_tensor, w_tgt, w_weight

        raw_tube: torch.Tensor = payload["rgb_tube"]
        if self.return_uint8_for_gpu:
            return _prepare_uint8_tube(raw_tube, self.target_size), role_tensor, w_tgt, w_weight

        x = raw_tube.float().div(255.0) if raw_tube.dtype == torch.uint8 else raw_tube.float()
        if self.augment:
            x, role_tensor = augment_tube_and_role_consistent(x, role_tensor)
        norm_tube = normalize_rgb_tube(x, target_size=self.target_size, backbone_arch=self.backbone_arch)
        return norm_tube, role_tensor, w_tgt, w_weight

    def __getitem__(self, idx: int) -> Any:
        base_pid, label, views_list = self.play_bags[idx]
        chosen = list(views_list)
        if self.augment and len(chosen) > 1:
            perm = torch.randperm(len(chosen)).tolist()
            chosen = [chosen[i] for i in perm]
        elif self.augment and len(chosen) == 1 and self.max_views >= 2:
            # Present single-shot broadcast plays as 2-view augmented bags 45% of the time so
            # VARS multi-view pooling never associates `n_views == 2` exclusively with replay fouls.
            if bool(torch.rand(()) < 0.45):
                chosen = [chosen[0], chosen[0]]
        chosen = chosen[: self.max_views]

        loaded_x: List[torch.Tensor] = []
        loaded_rk: List[torch.Tensor] = []
        loaded_wtgt: List[int] = []
        loaded_ww: List[float] = []
        for p_path, p_id in chosen:
            vx, vrk, wtgt, ww = self._load_single_view(p_path, p_id, label)
            loaded_x.append(vx)
            loaded_rk.append(vrk)
            loaded_wtgt.append(wtgt)
            loaded_ww.append(ww)

        n_real = len(loaded_x)
        view_mask = torch.zeros((self.max_views,), dtype=torch.bool)
        view_mask[:n_real] = True

        while len(loaded_x) < self.max_views:
            loaded_x.append(torch.zeros_like(loaded_x[0]))
            loaded_rk.append(torch.zeros_like(loaded_rk[0]))
            loaded_wtgt.append(-1)
            loaded_ww.append(0.0)

        bag_x = torch.stack(loaded_x, dim=0)
        bag_rk = torch.stack(loaded_rk, dim=0)
        lbl_t = torch.tensor(label, dtype=torch.long)
        if not self.return_whistle_meta:
            return bag_x, bag_rk, view_mask, lbl_t, base_pid

        is_user_play = base_pid.startswith("user_")
        ipw_mult = float(self.domain_ipw[idx]) if idx < len(self.domain_ipw) else 1.0
        sample_w = torch.tensor((1.65 if is_user_play else 1.0) * ipw_mult, dtype=torch.float32)
        wtgt_t = torch.tensor(loaded_wtgt, dtype=torch.long)
        ww_t = torch.tensor(loaded_ww, dtype=torch.float32)
        return bag_x, bag_rk, view_mask, lbl_t, wtgt_t, ww_t, sample_w, base_pid


def discover_tube_files(tubes_dir: Path = TUBES_DIR, max_samples: int = 0) -> List[Path]:
    resolved = resolve_path(tubes_dir)
    if not resolved.exists():
        return []
    test_stems = get_isolated_test_stems()
    all_files: List[Path] = []
    for f in sorted(resolved.glob("*.pt")):
        base_stem = _infer_base_play_id(f.stem)
        if "cache" in f.stem.lower() or f.stem in test_stems or base_stem in test_stems:
            continue
        all_files.append(f)
    non_synth = [f for f in all_files if not f.name.startswith("synth_")]
    files = non_synth if len(non_synth) >= 6 else all_files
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
    When human-reviewed `user_*` active-learning tubes are added to an existing base corpus,
    keeps the base validation split fixed (preventing warm-start train->val leakage) while
    routing 100% of `user_*` plays into `train_files`.
    """
    idx_map = _read_tube_index(pt_files)
    user_files = [
        p for p in pt_files if str(idx_map[p][1]).startswith("user_") or str(idx_map[p][2]).startswith("user_")
    ]
    base_files = [
        p for p in pt_files if not (str(idx_map[p][1]).startswith("user_") or str(idx_map[p][2]).startswith("user_"))
    ]
    active_pool = base_files if (user_files and len(base_files) >= 9) else list(pt_files)

    rng = np.random.default_rng(seed)
    groups_by_class: Dict[int, Dict[str, List[Path]]] = {c: {} for c in range(NUM_CLASSES)}
    for p in active_pool:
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

    if user_files and active_pool is base_files:
        train_files.extend(user_files)

    if not val_files and len(train_files) >= 2:
        val_files.append(train_files.pop(-1))

    return train_files, val_files


def compute_class_weights(
    labels: Sequence[int],
    play_ids: Optional[Sequence[str]] = None,
) -> torch.Tensor:
    """
    Compute damped inverse-frequency class weights (`power = 0.65`) for Focal Loss.
    Accounts for `2.5x` user-play `sample_weights` when `play_ids` are provided so user-uploaded
    clips prioritize those plays within their class without skewing global 3-class priors.
    """
    eff_counts: Dict[int, float] = {c: 0.0 for c in range(NUM_CLASSES)}
    if play_ids is not None and len(play_ids) == len(labels):
        for y, pid in zip(labels, play_ids):
            w_s = 2.50 if str(pid).startswith("user_") else 1.0
            eff_counts[int(y)] = eff_counts.get(int(y), 0.0) + w_s
    else:
        for y in labels:
            eff_counts[int(y)] = eff_counts.get(int(y), 0.0) + 1.0

    total = max(1.0, sum(eff_counts.values()))
    weights = []
    for c in range(NUM_CLASSES):
        cnt = eff_counts.get(c, 0.0)
        raw_w = ((total / (NUM_CLASSES * cnt)) ** 1.0) if cnt > 0.0 else 1.0
        weights.append(float(np.clip(raw_w, 0.50, 2.60)))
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
    multiview: bool = True,
    max_views: int = 2,
    high_ram: bool = False,
    gpu_preprocess: bool = False,
    return_whistle_meta: bool = False,
) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
    use_u8 = bool(gpu_preprocess and cached_embeddings is None)
    if multiview:
        train_ds: Dataset = OnBallPlayBagDataset(
            train_files,
            target_size=target_size,
            backbone_arch=backbone_arch,
            max_views=max_views,
            augment=True,
            cached_embeddings=cached_embeddings,
            cache_in_ram=cache_in_ram,
            return_uint8_for_gpu=use_u8,
            return_whistle_meta=return_whistle_meta,
        )
        val_ds: Dataset = OnBallPlayBagDataset(
            val_files,
            target_size=target_size,
            backbone_arch=backbone_arch,
            max_views=max_views,
            augment=False,
            cached_embeddings=cached_embeddings,
            cache_in_ram=cache_in_ram,
            return_uint8_for_gpu=use_u8,
            return_whistle_meta=return_whistle_meta,
        )
        train_labels = train_ds.labels  # type: ignore[attr-defined]
        train_pids = getattr(train_ds, "play_ids", None)
    else:
        train_ds = OnBallActionTubeDataset(
            train_files,
            target_size=target_size,
            backbone_arch=backbone_arch,
            augment=True,
            cached_embeddings=cached_embeddings,
            cache_in_ram=cache_in_ram,
            return_uint8_for_gpu=use_u8,
        )
        val_ds = OnBallActionTubeDataset(
            val_files,
            target_size=target_size,
            backbone_arch=backbone_arch,
            augment=False,
            cached_embeddings=cached_embeddings,
            cache_in_ram=cache_in_ram,
            return_uint8_for_gpu=use_u8,
        )
        train_labels = train_ds.labels  # type: ignore[attr-defined]
        train_pids = None

    class_weights = compute_class_weights(train_labels, play_ids=train_pids if return_whistle_meta else None)

    # Compact `uint8` batches are 4x smaller (~38 MB), making `pin_memory=True` safe even on 12.7 GB Colab T4!
    pin = bool(torch.cuda.is_available() and (high_ram or use_u8 or cached_embeddings is not None))
    extra_dl: Dict[str, Any] = {}
    if num_workers > 0:
        extra_dl["prefetch_factor"] = 2
        extra_dl["timeout"] = 60
        extra_dl["multiprocessing_context"] = "spawn"

    drop_tail = bool(
        len(train_ds) >= 2 * batch_size and 0 < (len(train_ds) % batch_size) < max(4, batch_size // 4)
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_tail,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=False,
        **extra_dl,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=False,
        **extra_dl,
    )
    return train_loader, val_loader, class_weights
