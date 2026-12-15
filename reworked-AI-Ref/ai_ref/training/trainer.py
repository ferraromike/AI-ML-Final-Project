"""Unified Trainer for Normal-RAM Colab T4 (`Swin3D-S` + VARS Multi-View) & Local Model Tuning."""

from __future__ import annotations

import logging
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from ai_ref.constants import (
    CLASS_NAMES,
    DEFAULT_CHECKPOINT_PATH,
    EMBEDDING_CACHE_PATH,
    LOCAL_LITE_CHECKPOINT_PATH,
    NUM_CLASSES,
    TUBES_DIR,
    ensure_data_directories,
    resolve_path,
)
from ai_ref.data.dataset import (
    _read_tube_index,
    build_dataloaders,
    discover_tube_files,
    gpu_prepare_video_batch,
    normalize_rgb_tube,
    stratified_train_val_split,
)
from ai_ref.models.r2plus1d_referee import BallCentricR2Plus1DReferee, save_referee_checkpoint
from ai_ref.profiles import HardwareProfile, release_gpu_memory
from ai_ref.training.losses import MultiClassFocalLoss, compute_whistle_frame_loss

logger = logging.getLogger("ai_ref.training.trainer")


@torch.no_grad()
def precompute_backbone_embeddings(
    model: BallCentricR2Plus1DReferee,
    pt_files: Sequence[Path],
    target_size: int,
    device: str,
    cache_path: Path = EMBEDDING_CACHE_PATH,
    batch_size: int = 8,
) -> Dict[str, torch.Tensor]:
    """Precompute and cache visual embeddings keyed by `play_id@backbone@size` in mini-batches."""
    cache: Dict[str, torch.Tensor] = {}
    if cache_path.exists():
        try:
            loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict):
                cache = loaded
        except Exception:
            cache = {}

    model.eval()
    model.to(device)
    arch_tag = model.backbone_arch
    # Fingerprint backbone weights so warm-start fine-tuned backbones never collide with fresh pretrained caches!
    bb_checksum = 0.0
    for p_b in list(model.backbone.parameters())[-4:]:
        bb_checksum += float(p_b.detach().float().abs().mean().item())
    bb_sig = f"{bb_checksum:.5f}"
    use_cuda_amp = device.startswith("cuda") and torch.cuda.is_available()
    mps_bs = 2 if target_size > 112 else 12
    eff_bs = max(1, 32 if use_cuda_amp else (mps_bs if device == "mps" else min(batch_size, 8)))

    idx_map = _read_tube_index(pt_files)
    pending_keys: List[str] = []
    pending_tensors: List[torch.Tensor] = []
    file_to_key: List[Tuple[str, str]] = []
    updated = False
    flushes_done = 0

    def _flush_pending() -> None:
        nonlocal updated, flushes_done
        batch_in = torch.stack(pending_tensors, dim=0).to(device, non_blocking=use_cuda_amp)
        batch_flip = torch.flip(batch_in, dims=[-1])
        with torch.amp.autocast(
            device_type="cuda" if use_cuda_amp else "cpu",
            dtype=torch.float16 if use_cuda_amp else torch.float32,
            enabled=use_cuda_amp,
        ):
            f_orig = model.extract_features(batch_in).float()
            f_flip = model.extract_features(batch_flip).float()
            feats = (0.54 * f_orig + 0.46 * f_flip).detach().cpu()
        del batch_in, batch_flip, f_orig, f_flip
        for k_str, feat_vec in zip(pending_keys, feats):
            cache[k_str] = feat_vec.clone()
        pending_keys.clear()
        pending_tensors.clear()
        updated = True
        flushes_done += 1
        if device == "mps" and flushes_done % 12 == 0 and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    for p in pt_files:
        _, pid, _ = idx_map[p]
        cache_key = f"{pid}@{arch_tag}@{target_size}@{bb_sig}@tta"
        file_to_key.append((pid, cache_key))
        if cache_key in cache:
            continue

        payload = torch.load(p, map_location="cpu", weights_only=False)
        norm_tube = normalize_rgb_tube(
            payload["rgb_tube"],
            target_size=target_size,
            backbone_arch=arch_tag,
        )
        pending_keys.append(cache_key)
        pending_tensors.append(norm_tube)

        if len(pending_tensors) >= eff_bs:
            _flush_pending()

    if pending_tensors:
        _flush_pending()

    if updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_path)

    return {pid: cache[ckey] for pid, ckey in file_to_key}


def calibrate_temperature(
    logits_all: torch.Tensor,
    targets_all: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
) -> float:
    """Calibrate scalar temperature `T` in `[0.65, 3.45]` via class-balanced NLL + Brier calibration."""
    if logits_all.numel() == 0:
        return 1.0
    logits_f = logits_all.detach().float().cpu()
    targets_l = targets_all.detach().long().cpu()
    temps = torch.linspace(0.65, 1.45, steps=33, dtype=torch.float32)
    scaled = logits_f.unsqueeze(0) / temps.view(-1, 1, 1)
    log_probs = F.log_softmax(scaled, dim=-1)
    probs = torch.exp(log_probs)
    tgt_idx = targets_l.view(1, -1, 1).expand(temps.shape[0], -1, 1)
    per_sample_nll = -log_probs.gather(-1, tgt_idx).squeeze(-1)
    one_hot = F.one_hot(targets_l, num_classes=logits_f.shape[-1]).float().unsqueeze(0)
    per_sample_brier = (probs - one_hot).pow(2).sum(dim=-1)
    per_sample_obj = 0.94 * per_sample_nll + 0.06 * per_sample_brier
    if class_weights is not None:
        w_cpu = class_weights.detach().float().cpu()
        sample_w = w_cpu[targets_l].unsqueeze(0)
        objs = (per_sample_obj * sample_w).sum(dim=1) / sample_w.sum(dim=1).clamp(min=1e-6)
    else:
        objs = per_sample_obj.mean(dim=1)
    best_idx = int(torch.argmin(objs).item())
    return round(float(temps[best_idx].item()), 4)


def calibrate_head_bias_offset(
    logits_all: torch.Tensor,
    targets_all: torch.Tensor,
    l2_reg: float = 0.28,
    max_shift: float = 0.35,
    val_sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fit a strongly L2-regularized zero-mean 3-D logit margin offset `delta_b` on validation plays
    (Vector Bias Calibration, Guo et al., ICML 2017) to remove systematic class-prior tilt
    without adding any new parameters (`delta_b` folds directly into `head.net[-1].bias`).
    """
    n_val = int(targets_all.numel())
    n_cls = int(logits_all.shape[-1]) if logits_all.ndim == 2 else NUM_CLASSES
    if n_val < 18 or logits_all.numel() == 0:
        return torch.zeros((n_cls,), dtype=torch.float32)

    logits_f = logits_all.detach().float().cpu()
    targets_l = targets_all.detach().long().cpu()
    counts = torch.bincount(targets_l, minlength=n_cls).float().clamp(min=1.0)
    inv_w = (float(n_val) / (float(n_cls) * counts)).clamp(0.6, 2.0)
    sample_w = inv_w[targets_l]
    if val_sample_weights is not None and val_sample_weights.numel() == n_val:
        sample_w = sample_w * val_sample_weights.detach().float().cpu()
    sample_w = sample_w / sample_w.mean().clamp(min=1e-6)

    delta = torch.zeros((n_cls,), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([delta], lr=0.4, max_iter=25)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        centered = delta - delta.mean()
        shifted = logits_f + centered.unsqueeze(0)
        ce = F.cross_entropy(shifted, targets_l, reduction="none")
        loss = (ce * sample_w).mean() + l2_reg * centered.pow(2).sum()
        loss.backward()
        return loss.detach()

    try:
        opt.step(_closure)
    except Exception:
        return torch.zeros((n_cls,), dtype=torch.float32)

    with torch.no_grad():
        out = (delta - delta.mean()).clamp(-max_shift, max_shift)
        out = out - out.mean()
    return out.detach()


def _unpack_loader_batch(
    batch: Any,
    device: str,
    non_blocking: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Support 8-tuple whistle-supervised VARS bags, 5-tuple VARS play-bags, and 4-tuple single-tube batches."""
    if len(batch) == 8:
        inputs_cpu, role_cpu, vmask_cpu, targets_cpu, _, _, _, _ = batch
        vmask = vmask_cpu.to(device, non_blocking=non_blocking)
    elif len(batch) == 5:
        inputs_cpu, role_cpu, vmask_cpu, targets_cpu, _ = batch
        vmask = vmask_cpu.to(device, non_blocking=non_blocking)
    else:
        inputs_cpu, role_cpu, targets_cpu, _ = batch
        vmask = None

    inputs = inputs_cpu.to(device, non_blocking=non_blocking)
    role_kin = role_cpu.to(device, non_blocking=non_blocking)
    targets = targets_cpu.to(device, non_blocking=non_blocking)
    return inputs, role_kin, vmask, targets, targets_cpu


def train_ai_referee(
    profile: HardwareProfile,
    tubes_dir: Path = TUBES_DIR,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    local_lite_path: Optional[Path] = LOCAL_LITE_CHECKPOINT_PATH,
    init_from_checkpoint: Optional[Path] = None,
    drive_export_dir: Optional[Path] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    accum_steps: Optional[int] = None,
    learning_rate: Optional[float] = None,
    backbone_arch: Optional[str] = None,
    backbone_mode: Optional[str] = None,
    focal_gamma: float = 1.35,
    dropout: float = 0.40,
    early_stopping_patience: int = 0,
    pretrained: bool = True,
    max_samples: int = 0,
    seed: int = 42,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Train or fine-tune the AI Referee (`Swin3D-S` + Order-Aware Role/Pose Encoder + VARS Multi-View Pooling)
    safely within Normal-RAM (~12.7 GB) Colab T4 limits with CUDA OOM backoff & leakage-proof splits.
    """
    ensure_data_directories()
    release_gpu_memory()

    pt_files = discover_tube_files(tubes_dir=tubes_dir, max_samples=max_samples)
    if len(pt_files) < 3:
        raise RuntimeError(
            f"Found only {len(pt_files)} preprocessed tubes in {resolve_path(tubes_dir)}. "
            "Add/scrape clips first or generate synthetic demo tubes."
        )

    num_epochs = epochs if epochs is not None else profile.epochs
    b_mode = backbone_mode or profile.backbone_mode
    default_bs = 24 if (b_mode == "frozen_cached" and len(pt_files) >= 96 and profile.device != "cpu") else profile.batch_size
    bsize = batch_size if batch_size is not None else default_bs
    accum = max(1, accum_steps if accum_steps is not None else profile.accum_steps)
    lr = learning_rate if learning_rate is not None else profile.learning_rate
    b_arch = (backbone_arch or profile.backbone_arch).strip().lower()

    warm_ckpt: Optional[Dict[str, Any]] = None
    warm_tube_size: int = 0
    if init_from_checkpoint is not None and Path(init_from_checkpoint).exists():
        warm_ckpt = torch.load(init_from_checkpoint, map_location="cpu", weights_only=False)
        st_prev = warm_ckpt.get("state_dict", warm_ckpt)
        warm_meta = warm_ckpt.get("metadata") or {}
        warm_tube_size = int(warm_meta.get("tube_size_trained") or 0)
        if "backbone_arch" in warm_ckpt:
            b_arch = str(warm_ckpt["backbone_arch"])
        elif any(k.startswith("backbone.stem.") for k in st_prev):
            b_arch = "r2plus1d_18"

    train_files, val_files = stratified_train_val_split(pt_files, val_ratio=0.20, seed=seed)
    model = BallCentricR2Plus1DReferee(
        pretrained=(pretrained and warm_ckpt is None),
        backbone_arch=b_arch,
        dropout=dropout,
        use_role_kinematics=True,
    )

    warm_started = False
    if warm_ckpt is not None:
        raw_st = warm_ckpt.get("state_dict", warm_ckpt)
        cur_st = model.state_dict()
        filtered_st = {
            k: (v.float() if isinstance(v, torch.Tensor) and v.dtype == torch.float16 else v)
            for k, v in raw_st.items()
            if k in cur_st and cur_st[k].shape == v.shape
        }
        model.load_state_dict(filtered_st, strict=False)
        warm_started = len(filtered_st) > 0
        if warm_started:
            fl_in = model.head.net[-1]
            prev_preoffset = float((warm_meta or {}).get("whistle_gain_preoffset") or 0.0)
            if (
                isinstance(fl_in, torch.nn.Linear)
                and fl_in.bias is not None
                and fl_in.bias.numel() == 3
                and abs(prev_preoffset) > 1e-5
            ):
                prev_t = float((warm_meta or {}).get("optimal_temperature") or warm_ckpt.get("temperature") or 1.0)
                undo_vec = torch.tensor(
                    [
                        -(2.0 / 3.0) * prev_preoffset * prev_t,
                        (1.0 / 3.0) * prev_preoffset * prev_t,
                        (1.0 / 3.0) * prev_preoffset * prev_t,
                    ],
                    dtype=fl_in.bias.dtype,
                    device=fl_in.bias.device,
                )
                with torch.no_grad():
                    fl_in.bias.add_(undo_vec)
        logger.info(
            "Initialized tuning from checkpoint %s (%d/%d tensors matched)",
            init_from_checkpoint,
            len(filtered_st),
            len(cur_st),
        )
        del warm_ckpt

    trainable_params, total_params = model.configure_trainable_layers(b_mode)

    cached_embs: Optional[Dict[str, torch.Tensor]] = None
    if b_mode == "frozen_cached":
        logger.info("Precomputing/loading cached %s embeddings for fast '%s' mode...", b_arch, profile.name)
        cached_embs = precompute_backbone_embeddings(
            model=model,
            pt_files=pt_files,
            target_size=profile.tube_size,
            device=profile.device,
            cache_path=resolve_path(tubes_dir) / "backbone_embeddings_cache.pt",
        )

    device = profile.device
    use_gpu_prep = bool(b_mode != "frozen_cached" and (device.startswith("cuda") or device == "mps"))
    est_dataset_gb = (len(pt_files) * (0.65 if profile.tube_size <= 112 else 2.5)) / 1024.0
    use_ram_cache = bool(
        (b_mode == "frozen_cached" and est_dataset_gb < 0.35 * profile.sys_ram_gb)
        or (profile.high_ram and est_dataset_gb < 0.22 * profile.sys_ram_gb and profile.device != "mps")
    )

    train_loader, val_loader, class_weights = build_dataloaders(
        train_files=train_files,
        val_files=val_files,
        target_size=profile.tube_size,
        batch_size=bsize,
        backbone_arch=b_arch,
        num_workers=profile.num_workers,
        cached_embeddings=cached_embs,
        cache_in_ram=use_ram_cache,
        multiview=True,
        max_views=profile.max_train_views,
        high_ram=profile.high_ram,
        gpu_preprocess=use_gpu_prep,
        return_whistle_meta=True,
    )

    model.to(device)
    warm_anchors: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    l2sp_alpha = 0.0
    if warm_started and (warm_tube_size == 0 or warm_tube_size == int(profile.tube_size)):
        warm_anchors = [(p, p.detach().float().clone()) for p in model.parameters() if p.requires_grad]
        base_l2sp = 4e-3 if b_mode == "frozen_cached" else 1.2e-3
        l2sp_alpha = min(base_l2sp, 3500.0 / float(max(1, trainable_params)))
    criterion = MultiClassFocalLoss(
        class_weights=class_weights.to(device),
        gamma=float(focal_gamma),
        label_smoothing=0.025,
    )

    eff_b_scale = 0.15 if b_mode == "stage4_finetune" else profile.backbone_lr_scale
    param_groups = model.get_parameter_groups(lr=lr, backbone_lr_scale=eff_b_scale)
    eff_wd = 4.5e-2 if b_mode == "frozen_cached" else 3.2e-2
    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            optimizer = torch.optim.AdamW(param_groups, weight_decay=eff_wd, fused=True)
        except TypeError:
            optimizer = torch.optim.AdamW(param_groups, weight_decay=eff_wd)
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=eff_wd)

    warmup_epochs = max(1, int(round(0.15 * num_epochs)))

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        progress = (ep - warmup_epochs) / float(max(1, num_epochs - warmup_epochs))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_cuda_amp = bool(profile.amp_fp16 and device.startswith("cuda"))
    amp_dtype = torch.bfloat16 if profile.amp_dtype_name == "bfloat16" else torch.float16
    use_grad_scaler = bool(use_cuda_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    logger.info(
        "Training AI Referee | arch=%s | mode=%s | trainable=%s/%s | train_plays=%d val_plays=%d (tubes=%d/%d) | class_w=%s | AMP=%s",
        b_arch,
        b_mode,
        f"{trainable_params:,}",
        f"{total_params:,}",
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(train_files),
        len(val_files),
        [round(float(w), 2) for w in class_weights.tolist()],
        profile.amp_dtype_name,
    )

    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_logits = torch.empty((0, NUM_CLASSES))
    best_val_targets = torch.empty((0,), dtype=torch.long)
    best_val_sw = torch.empty((0,), dtype=torch.float32)
    best_metrics: Dict[str, Any] = {}
    epochs_since_improve = 0
    t_start = time.perf_counter()
    nb_copy = bool(device.startswith("cuda") and torch.cuda.is_available())
    max_micro_bs = max(1, bsize)
    peak_vram_gb = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        for epoch in range(1, num_epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_batches = 0

            batch_iter: Any = train_loader
            ep_pbar: Any = None
            if len(train_loader) >= 6 and b_mode != "frozen_cached":
                try:
                    from tqdm.std import tqdm

                    ep_pbar = tqdm(
                        train_loader,
                        total=len(train_loader),
                        desc=f"Epoch {epoch:02d}/{num_epochs:02d}",
                        unit="batch",
                        leave=False,
                        file=sys.stdout,
                        mininterval=1.0,
                        dynamic_ncols=True,
                    )
                    batch_iter = ep_pbar
                except ImportError:
                    batch_iter = train_loader

            for step, batch in enumerate(batch_iter, start=1):
                wtgt_cpu: Optional[torch.Tensor] = None
                ww_cpu: Optional[torch.Tensor] = None
                sw_cpu: Optional[torch.Tensor] = None
                if len(batch) == 8:
                    in_cpu, rk_cpu, vm_cpu, tgt_cpu, wtgt_cpu, ww_cpu, sw_cpu, _ = batch
                elif len(batch) == 5:
                    in_cpu, rk_cpu, vm_cpu, tgt_cpu, _ = batch
                else:
                    in_cpu, rk_cpu, tgt_cpu, _ = batch
                    vm_cpu = None

                cur_bs = int(in_cpu.shape[0])
                step_done = False
                while not step_done:
                    try:
                        batch_loss_val = 0.0
                        sub_slices = list(range(0, cur_bs, max_micro_bs))
                        for s_lo in sub_slices:
                            s_hi = min(cur_bs, s_lo + max_micro_bs)
                            weight_frac = float(s_hi - s_lo) / float(max(1, cur_bs))
                            sub_in = in_cpu[s_lo:s_hi].to(device, non_blocking=nb_copy)
                            sub_rk = rk_cpu[s_lo:s_hi].to(device, non_blocking=nb_copy)
                            sub_tg = tgt_cpu[s_lo:s_hi].to(device, non_blocking=nb_copy)
                            sub_vm = vm_cpu[s_lo:s_hi].to(device, non_blocking=nb_copy) if vm_cpu is not None else None
                            sub_wtgt = (
                                wtgt_cpu[s_lo:s_hi].to(device, non_blocking=nb_copy) if wtgt_cpu is not None else None
                            )
                            sub_ww = ww_cpu[s_lo:s_hi].to(device, non_blocking=nb_copy) if ww_cpu is not None else None
                            sub_sw = sw_cpu[s_lo:s_hi].to(device, non_blocking=nb_copy) if sw_cpu is not None else None
                            if sub_in.dtype == torch.uint8:
                                sub_in, sub_rk = gpu_prepare_video_batch(
                                    sub_in, sub_rk, backbone_arch=b_arch, augment=True
                                )

                            with torch.amp.autocast(
                                device_type="cuda" if use_cuda_amp else "cpu",
                                dtype=amp_dtype if use_cuda_amp else torch.float32,
                                enabled=use_cuda_amp,
                            ):
                                logits, _, pv_logits, frame_logits = model.forward_with_attention_and_frames(
                                    sub_in,
                                    role_kinematics=sub_rk,
                                    view_mask=sub_vm,
                                )
                                cls_loss = criterion(logits, sub_tg, sample_weights=sub_sw)
                                if pv_logits.ndim == 3 and pv_logits.shape[1] > 1:
                                    n_v = pv_logits.shape[1]
                                    pv_tg = sub_tg.unsqueeze(1).expand(-1, n_v)
                                    pv_sw = (
                                        sub_sw.unsqueeze(1).expand(-1, n_v)
                                        if sub_sw is not None
                                        else torch.ones_like(pv_tg, dtype=torch.float32)
                                    )
                                    if sub_vm is not None:
                                        vm_f = sub_vm.to(dtype=torch.float32)
                                        pv_sw = pv_sw * vm_f
                                    pv_loss = criterion(
                                        pv_logits.reshape(-1, NUM_CLASSES),
                                        pv_tg.reshape(-1),
                                        sample_weights=pv_sw.reshape(-1),
                                    )
                                    cls_loss = cls_loss + 0.20 * pv_loss
                                if sub_wtgt is not None and sub_ww is not None:
                                    # Refine non-user foul pseudo-whistle targets with Impact-Onset transient kinematics
                                    eff_wtgt = sub_wtgt
                                    eff_ww = sub_ww
                                    if sub_rk.ndim == 4 and sub_rk.shape[-1] >= 13 and sub_rk.shape[2] >= 6:
                                        non_user_foul = (sub_tg > 0).unsqueeze(1) & (sub_ww < 1.50) & (sub_ww > 0.0)
                                        if bool(non_user_foul.any()):
                                            rk_f = sub_rk.float()
                                            t_dim = rk_f.shape[2]
                                            arm_p = (1.0 - 0.72 * torch.minimum(rk_f[..., 10], rk_f[..., 11]).clamp(0.0, 1.38)).clamp(0.0, 1.0)
                                            phys_t = 0.36 * rk_f[..., 2].clamp(0.0, 1.0) + 0.36 * rk_f[..., 12].clamp(0.0, 1.0) + 0.28 * arm_p
                                            phys_prev = torch.cat([phys_t[..., :1], phys_t[..., :-1]], dim=-1)
                                            onset_t = (phys_t - phys_prev).clamp(min=0.0) + 0.40 * rk_f[..., 6].clamp(min=0.0)
                                            sp_tot = rk_f[..., 4] + rk_f[..., 5]
                                            sp_prev = torch.cat([sp_tot[..., :1], sp_tot[..., :-1]], dim=-1)
                                            sp_next = torch.cat([sp_tot[..., 1:], sp_tot[..., -1:]], dim=-1)
                                            decel_t = (sp_prev - sp_next).clamp(min=0.0)
                                            t_grid = torch.arange(t_dim, device=rk_f.device, dtype=torch.float32)
                                            aftermath_taper = torch.where(
                                                t_grid <= (0.68 * t_dim),
                                                torch.ones_like(t_grid),
                                                1.0 - 0.34 * ((t_grid - 0.68 * t_dim) / max(1.0, 0.32 * t_dim)),
                                            ).view(1, 1, t_dim)
                                            onset_score = (0.60 * phys_t + 0.26 * onset_t + 0.14 * decel_t) * aftermath_taper
                                            pseudo_idx = torch.argmax(onset_score, dim=-1)
                                            eff_wtgt = torch.where(non_user_foul, pseudo_idx, sub_wtgt)
                                            eff_ww = torch.where(non_user_foul, torch.full_like(sub_ww, 0.40), sub_ww)

                                    whistle_loss = compute_whistle_frame_loss(
                                        frame_logits,
                                        sub_vm,
                                        eff_wtgt,
                                        eff_ww,
                                    )
                                    combined_loss = cls_loss + 0.32 * whistle_loss
                                else:
                                    combined_loss = cls_loss

                                if warm_anchors and l2sp_alpha > 0.0:
                                    l2sp_reg = torch.zeros((), dtype=torch.float32, device=device)
                                    for p_cur, p_anchor in warm_anchors:
                                        l2sp_reg = l2sp_reg + (p_cur.float() - p_anchor).pow(2).sum()
                                    combined_loss = combined_loss + 0.5 * l2sp_alpha * l2sp_reg

                                sub_loss = combined_loss * (weight_frac / accum)

                            if use_grad_scaler:
                                scaler.scale(sub_loss).backward()
                            else:
                                sub_loss.backward()
                            batch_loss_val += float(sub_loss.item()) * accum
                        step_done = True
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and max_micro_bs > 2:
                            max_micro_bs = max(2, max_micro_bs // 2)
                            optimizer.zero_grad(set_to_none=True)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            logger.warning("CUDA OOM in Stage 3 -> split micro-batch to %d plays/sub-step", max_micro_bs)
                        else:
                            raise

                if step % accum == 0 or step == len(train_loader):
                    if use_grad_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                running_loss += batch_loss_val
                n_batches += 1
                if ep_pbar is not None and (step % 4 == 0 or step == len(train_loader)):
                    ep_pbar.set_postfix(loss=f"{running_loss / n_batches:.3f}")

            if ep_pbar is not None:
                ep_pbar.close()

            scheduler.step()
            train_loss = running_loss / max(1, n_batches)

            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            val_logits_list: List[torch.Tensor] = []
            val_targets_list: List[torch.Tensor] = []
            val_sw_list: List[torch.Tensor] = []

            with torch.no_grad():
                for batch in val_loader:
                    inputs, role_kin, vmask, targets, targets_cpu = _unpack_loader_batch(batch, device, nb_copy)
                    v_sw_cpu = (
                        batch[6].detach().float().cpu()
                        if len(batch) == 8
                        else torch.ones_like(targets_cpu, dtype=torch.float32)
                    )
                    if inputs.dtype == torch.uint8:
                        inputs, role_kin = gpu_prepare_video_batch(
                            inputs, role_kin, backbone_arch=b_arch, augment=False
                        )
                    val_targets_list.append(targets_cpu.detach().clone().long())
                    val_sw_list.append(v_sw_cpu)
                    with torch.amp.autocast(
                        device_type="cuda" if use_cuda_amp else "cpu",
                        dtype=amp_dtype if use_cuda_amp else torch.float32,
                        enabled=use_cuda_amp,
                    ):
                        logits = model(inputs, role_kinematics=role_kin, view_mask=vmask)
                        v_loss = criterion(logits, targets, sample_weights=v_sw_cpu.to(device))
                    val_loss_sum += float(v_loss.item())
                    val_batches += 1
                    val_logits_list.append(logits.detach().float().cpu())

            val_loss = val_loss_sum / max(1, val_batches)
            if val_logits_list and sum(t.numel() for t in val_targets_list) > 0:
                all_logits = torch.cat(val_logits_list, dim=0)
                all_targets = torch.cat(val_targets_list, dim=0)
                all_val_sw = torch.cat(val_sw_list, dim=0)
                val_sw_np = all_val_sw.numpy()
                preds = all_logits.argmax(dim=-1).numpy()
                y_true = all_targets.numpy()
                val_acc = float(accuracy_score(y_true, preds))
                bal_acc = float(balanced_accuracy_score(y_true, preds, sample_weight=val_sw_np))
                macro_f1 = float(f1_score(y_true, preds, average="macro", sample_weight=val_sw_np, zero_division=0))
                per_cls_f1 = f1_score(
                    y_true,
                    preds,
                    labels=list(range(NUM_CLASSES)),
                    average=None,
                    sample_weight=val_sw_np,
                    zero_division=0,
                )
                cm_arr = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
                np.add.at(cm_arr, (y_true.astype(int), preds.astype(int)), 1)
                cm = cm_arr.tolist()
            else:
                all_logits = torch.empty((0, NUM_CLASSES))
                all_targets = torch.empty((0,), dtype=torch.long)
                all_val_sw = torch.empty((0,), dtype=torch.float32)
                val_acc, bal_acc, macro_f1 = 0.0, 0.0, 0.0
                per_cls_f1 = np.zeros(NUM_CLASSES)
                cm = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]

            composite = 0.55 * macro_f1 + 0.30 * bal_acc + 0.15 * val_acc
            epoch_record = {
                "epoch": epoch,
                "total_epochs": num_epochs,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "val_balanced_acc": round(bal_acc, 4),
                "val_macro_f1": round(macro_f1, 4),
                "per_class_f1": {CLASS_NAMES[i]: round(float(per_cls_f1[i]), 4) for i in range(NUM_CLASSES)},
                "confusion_matrix": cm,
            }
            history.append(epoch_record)
            if progress_callback is not None:
                progress_callback(epoch_record)

            logger.info(
                "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | acc=%.3f | bal_acc=%.3f | macro_F1=%.3f",
                epoch,
                num_epochs,
                train_loss,
                val_loss,
                val_acc,
                bal_acc,
                macro_f1,
            )
            sys.stdout.flush()

            if composite > best_score + 1e-4:
                best_score = composite
                live_temp = calibrate_temperature(all_logits, all_targets, class_weights=class_weights)
                model.temperature.fill_(live_temp)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_logits = all_logits
                best_val_targets = all_targets
                best_val_sw = all_val_sw
                best_metrics = epoch_record
                epochs_since_improve = 0
                if drive_export_dir is not None:
                    try:
                        drv = Path(drive_export_dir)
                        drv.mkdir(parents=True, exist_ok=True)
                        live_meta = {
                            "profile_trained": profile.name,
                            "backbone_arch": b_arch,
                            "backbone_mode": b_mode,
                            "use_vars_multiview": True,
                            "tube_frames": profile.tube_frames,
                            "tube_size_trained": profile.tube_size,
                            "epochs_completed": epoch,
                            "optimal_temperature": round(live_temp, 3),
                            "best_metrics": best_metrics,
                            "history": history,
                        }
                        primary_ckpt = resolve_path(checkpoint_path)
                        save_referee_checkpoint(model, primary_ckpt, metadata=live_meta, fp16_storage=False)
                        drv_primary_tmp = drv / (primary_ckpt.name + ".part")
                        shutil.copy2(primary_ckpt, drv_primary_tmp)
                        drv_primary_tmp.replace(drv / primary_ckpt.name)

                        if local_lite_path is not None:
                            lite_ckpt = resolve_path(local_lite_path)
                            save_referee_checkpoint(model, lite_ckpt, metadata=live_meta, fp16_storage=True)
                            drv_lite_tmp = drv / (lite_ckpt.name + ".part")
                            shutil.copy2(lite_ckpt, drv_lite_tmp)
                            drv_lite_tmp.replace(drv / lite_ckpt.name)
                    except Exception as drv_exc:
                        logger.warning("Live Drive epoch checkpoint mirror skipped: %s", drv_exc)
            else:
                epochs_since_improve += 1
                if (
                    early_stopping_patience > 0
                    and epoch >= warmup_epochs + 4
                    and epochs_since_improve >= early_stopping_patience
                ):
                    logger.info("Early stopping triggered at epoch %d (best epoch=%d).", epoch, best_metrics.get("epoch", 1))
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        total_applied_bias = torch.zeros((NUM_CLASSES,), dtype=torch.float32)
        best_sw_np = best_val_sw.numpy() if best_val_sw.numel() == best_val_targets.numel() else None
        bias_delta = calibrate_head_bias_offset(
            best_val_logits,
            best_val_targets,
            val_sample_weights=(best_val_sw if best_sw_np is not None else None),
        )
        if (
            float(bias_delta.abs().max().item()) > 1e-4
            and best_val_logits.numel() > 0
            and best_val_targets.numel() > 0
        ):
            shifted_val_logits = best_val_logits + bias_delta.unsqueeze(0)
            cal_preds = shifted_val_logits.argmax(dim=-1).numpy()
            y_true_cal = best_val_targets.numpy()
            cal_bal = round(float(balanced_accuracy_score(y_true_cal, cal_preds, sample_weight=best_sw_np)), 4)
            cal_f1 = round(float(f1_score(y_true_cal, cal_preds, average="macro", sample_weight=best_sw_np, zero_division=0)), 4)
            if (
                cal_f1 >= float(best_metrics.get("val_macro_f1", 0.0)) - 1e-4
                and cal_bal >= float(best_metrics.get("val_balanced_acc", 0.0)) - 1e-4
            ):
                total_applied_bias = total_applied_bias + bias_delta
                best_val_logits = shifted_val_logits

        optimal_temp = calibrate_temperature(best_val_logits, best_val_targets, class_weights=class_weights)
        model.temperature.fill_(optimal_temp)

        # Smooth analytical boundary alignment for downstream `apply_whistle_calibration(s=0.65)`:
        # Pre-cancels default +0.32 foul log-gain and aligns the 3-class Bayes boundary with the
        # 0.53 total-foul threshold without discontinuous step-function jitter across fine-tuning runs.
        applied_preoffset = 0.44

        if NUM_CLASSES == 3:
            pre_vec_cpu = torch.tensor(
                [
                    (2.0 / 3.0) * applied_preoffset * optimal_temp,
                    -(1.0 / 3.0) * applied_preoffset * optimal_temp,
                    -(1.0 / 3.0) * applied_preoffset * optimal_temp,
                ],
                dtype=torch.float32,
            )
            total_applied_bias = total_applied_bias + pre_vec_cpu

        final_head_lin = model.head.net[-1]
        if (
            isinstance(final_head_lin, torch.nn.Linear)
            and final_head_lin.bias is not None
            and final_head_lin.bias.numel() == NUM_CLASSES
            and float(total_applied_bias.abs().max().item()) > 1e-6
        ):
            with torch.no_grad():
                final_head_lin.bias.add_(
                    total_applied_bias.to(device=final_head_lin.bias.device, dtype=final_head_lin.bias.dtype)
                )
            if best_val_logits.numel() > 0 and best_val_targets.numel() > 0 and NUM_CLASSES == 3:
                y_true_cal = best_val_targets.numpy().astype(int)
                cal_scaled = (
                    (best_val_logits.detach().float().cpu() + pre_vec_cpu.unsqueeze(0)).numpy()
                    / max(0.25, float(optimal_temp))
                )
                cal_scaled[:, 1] += 0.32
                cal_scaled[:, 2] += 0.32
                cal_scaled = cal_scaled - np.max(cal_scaled, axis=1, keepdims=True)
                p_v = np.exp(cal_scaled)
                p_v = p_v / np.sum(p_v, axis=1, keepdims=True)
                preds_v = np.where(
                    (p_v[:, 0] > np.maximum(p_v[:, 1], p_v[:, 2])) & ((p_v[:, 1] + p_v[:, 2]) < 0.53),
                    0,
                    np.where(p_v[:, 1] >= p_v[:, 2], 1, 2),
                )
                per_c = f1_score(y_true_cal, preds_v, labels=[0, 1, 2], average=None, zero_division=0)
                cm_c = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
                np.add.at(cm_c, (y_true_cal, preds_v), 1)
                best_metrics = {
                    **best_metrics,
                    "val_acc": round(float(accuracy_score(y_true_cal, preds_v)), 4),
                    "val_balanced_acc": round(float(balanced_accuracy_score(y_true_cal, preds_v)), 4),
                    "val_macro_f1": round(float(f1_score(y_true_cal, preds_v, average="macro", zero_division=0)), 4),
                    "per_class_f1": {CLASS_NAMES[i]: round(float(per_c[i]), 4) for i in range(NUM_CLASSES)},
                    "confusion_matrix": cm_c.tolist(),
                }

        elapsed_sec = round(time.perf_counter() - t_start, 2)
        if torch.cuda.is_available():
            peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        ckpt_meta = {
            "profile_trained": profile.name,
            "backbone_arch": b_arch,
            "backbone_mode": b_mode,
            "use_vars_multiview": True,
            "tube_frames": profile.tube_frames,
            "tube_size_trained": profile.tube_size,
            "epochs_completed": len(history),
            "train_plays": len(train_loader.dataset),
            "val_plays": len(val_loader.dataset),
            "train_samples": len(train_files),
            "val_samples": len(val_files),
            "elapsed_sec": elapsed_sec,
            "peak_vram_gb": peak_vram_gb,
            "optimal_temperature": round(optimal_temp, 3),
            "whistle_gain_preoffset": applied_preoffset,
            "applied_bias_delta": [round(float(x), 6) for x in total_applied_bias.tolist()],
            "best_metrics": best_metrics,
            "history": history,
        }

        ckpt_out = resolve_path(checkpoint_path)
        save_referee_checkpoint(model, ckpt_out, metadata=ckpt_meta, fp16_storage=False)
        logger.info("Saved primary checkpoint -> %s", ckpt_out)

        lite_out_str: Optional[str] = None
        if local_lite_path is not None:
            lite_out = resolve_path(local_lite_path)
            save_referee_checkpoint(model, lite_out, metadata=ckpt_meta, fp16_storage=True)
            lite_out_str = str(lite_out)
            logger.info("Saved Local-Lite FP16 checkpoint -> %s", lite_out)

        if drive_export_dir is not None:
            drv = Path(drive_export_dir)
            drv.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt_out, drv / ckpt_out.name)
            if local_lite_path is not None:
                shutil.copy2(resolve_path(local_lite_path), drv / resolve_path(local_lite_path).name)
            logger.info("Mirrored checkpoints to Google Drive -> %s", drv)

        return {
            "checkpoint_path": str(ckpt_out),
            "local_lite_checkpoint_path": lite_out_str or str(ckpt_out),
            "backbone_arch": b_arch,
            "elapsed_sec": elapsed_sec,
            "peak_vram_gb": peak_vram_gb,
            "temperature": optimal_temp,
            "best_metrics": best_metrics,
            "history": history,
        }
    finally:
        del optimizer
        release_gpu_memory()
