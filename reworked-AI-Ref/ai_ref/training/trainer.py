"""Unified Trainer for Colab T4 FP16 Fine-Tuning and Local-Lite Cached-Backbone Training."""

from __future__ import annotations

import logging
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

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
    build_dataloaders,
    discover_tube_files,
    normalize_rgb_tube,
    stratified_train_val_split,
)
from ai_ref.models.r2plus1d_referee import BallCentricR2Plus1DReferee, save_referee_checkpoint
from ai_ref.profiles import HardwareProfile
from ai_ref.training.losses import MultiClassFocalLoss

logger = logging.getLogger("ai_ref.training.trainer")


@torch.no_grad()
def precompute_backbone_embeddings(
    model: BallCentricR2Plus1DReferee,
    pt_files: Sequence[Path],
    target_size: int,
    device: str,
    cache_path: Path = EMBEDDING_CACHE_PATH,
) -> Dict[str, torch.Tensor]:
    """
    Precompute and cache `512-D` `R(2+1)D-18` visual embeddings on disk for `frozen_cached`
    `local-lite` mode so CPU/MPS laptops can train epochs in milliseconds without 3D Conv swap.
    """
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
    updated = False

    for p in pt_files:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        pid = str(payload.get("play_id") or p.stem)
        cache_key = f"{pid}@{target_size}"
        if cache_key in cache:
            continue

        norm_tube = normalize_rgb_tube(payload["rgb_tube"], target_size=target_size).unsqueeze(0).to(device)
        feat = model.extract_features(norm_tube).squeeze(0).detach().cpu()
        cache[cache_key] = feat
        updated = True

    if updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_path)

    # Return view keyed directly by `play_id` for the requested `target_size`
    resolved_map: Dict[str, torch.Tensor] = {}
    for p in pt_files:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        pid = str(payload.get("play_id") or p.stem)
        resolved_map[pid] = cache[f"{pid}@{target_size}"]
    return resolved_map


def calibrate_temperature(
    logits_all: torch.Tensor,
    targets_all: torch.Tensor,
) -> float:
    """Grid-search optimal softmax temperature $T \in [0.40, 3.00]$ minimizing validation NLL."""
    if logits_all.numel() == 0:
        return 1.0
    best_t = 1.0
    best_nll = float("inf")
    for candidate_t in np.linspace(0.40, 3.00, num=53):
        nll = float(F.cross_entropy(logits_all / float(candidate_t), targets_all).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(candidate_t)
    return best_t


def train_ai_referee(
    profile: HardwareProfile,
    tubes_dir: Path = TUBES_DIR,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    local_lite_path: Path = LOCAL_LITE_CHECKPOINT_PATH,
    drive_export_dir: Optional[Path] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    accum_steps: Optional[int] = None,
    learning_rate: Optional[float] = None,
    backbone_mode: Optional[str] = None,
    pretrained: bool = True,
    max_samples: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train the 3-Class Ball-Centric `R(2+1)D-18` AI Referee model and export both the primary
    checkpoint (`best_ai_ref.pt`) and portable Local-Lite checkpoint (`best_ai_ref_local_lite.pt`).
    """
    ensure_data_directories()
    pt_files = discover_tube_files(tubes_dir=tubes_dir, max_samples=max_samples)
    if len(pt_files) < 3:
        raise RuntimeError(
            f"Found only {len(pt_files)} preprocessed tubes in {resolve_path(tubes_dir)}. "
            "Run Stage 1+2 first (or pass --synthetic-demo to generate test tubes)."
        )

    num_epochs = epochs if epochs is not None else profile.epochs
    bsize = batch_size if batch_size is not None else profile.batch_size
    accum = max(1, accum_steps if accum_steps is not None else profile.accum_steps)
    lr = learning_rate if learning_rate is not None else profile.learning_rate
    b_mode = backbone_mode or profile.backbone_mode

    train_files, val_files = stratified_train_val_split(pt_files, val_ratio=0.20, seed=seed)
    model = BallCentricR2Plus1DReferee(pretrained=pretrained)
    trainable_params, total_params = model.configure_trainable_layers(b_mode)

    cached_embs: Optional[Dict[str, torch.Tensor]] = None
    if b_mode == "frozen_cached":
        logger.info("Precomputing/loading cached 512-D R(2+1)D-18 embeddings for fast '%s' mode...", profile.name)
        cached_embs = precompute_backbone_embeddings(
            model=model,
            pt_files=pt_files,
            target_size=profile.tube_size,
            device=profile.device,
            cache_path=resolve_path(tubes_dir) / "r2plus1d_embeddings_cache.pt",
        )

    train_loader, val_loader, class_weights = build_dataloaders(
        train_files=train_files,
        val_files=val_files,
        target_size=profile.tube_size,
        batch_size=bsize,
        num_workers=profile.num_workers,
        cached_embeddings=cached_embs,
    )

    device = profile.device
    model.to(device)
    criterion = MultiClassFocalLoss(class_weights=class_weights.to(device), gamma=1.5, label_smoothing=0.05)

    param_groups = model.get_parameter_groups(lr=lr, backbone_lr_scale=profile.backbone_lr_scale)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=2e-2)

    # Cosine annealing with 10% linear warmup
    warmup_epochs = max(1, int(round(0.10 * num_epochs)))

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        progress = (ep - warmup_epochs) / float(max(1, num_epochs - warmup_epochs))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_cuda_amp = bool(profile.amp_fp16 and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

    logger.info(
        "Starting AI Referee Training | profile=%s | backbone=%s | trainable=%s/%s | train=%d val=%d | epochs=%d",
        profile.name,
        b_mode,
        f"{trainable_params:,}",
        f"{total_params:,}",
        len(train_files),
        len(val_files),
        num_epochs,
    )

    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_val_logits = torch.empty((0, NUM_CLASSES))
    best_val_targets = torch.empty((0,), dtype=torch.long)
    best_metrics: Dict[str, Any] = {}
    t_start = time.perf_counter()

    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, (inputs, role_kin, targets, _) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            role_kin = role_kin.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda" if use_cuda_amp else "cpu", enabled=use_cuda_amp):
                logits = model(inputs, role_kinematics=role_kin)
                loss = criterion(logits, targets) / accum

            if use_cuda_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step % accum == 0 or step == len(train_loader):
                if use_cuda_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * accum
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        val_logits_list: List[torch.Tensor] = []
        val_targets_list: List[torch.Tensor] = []

        with torch.no_grad():
            for inputs, role_kin, targets, _ in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                role_kin = role_kin.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda" if use_cuda_amp else "cpu", enabled=use_cuda_amp):
                    logits = model(inputs, role_kinematics=role_kin)
                    v_loss = criterion(logits, targets)
                val_loss_sum += float(v_loss.item())
                val_batches += 1
                val_logits_list.append(logits.float().cpu())
                val_targets_list.append(targets.cpu())

        val_loss = val_loss_sum / max(1, val_batches)
        if val_logits_list:
            all_logits = torch.cat(val_logits_list, dim=0)
            all_targets = torch.cat(val_targets_list, dim=0)
            preds = all_logits.argmax(dim=-1).numpy()
            y_true = all_targets.numpy()
            val_acc = float(accuracy_score(y_true, preds))
            macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
            per_cls_f1 = f1_score(
                y_true,
                preds,
                labels=list(range(NUM_CLASSES)),
                average=None,
                zero_division=0,
            )
            cm = confusion_matrix(y_true, preds, labels=list(range(NUM_CLASSES))).tolist()
        else:
            all_logits = torch.empty((0, NUM_CLASSES))
            all_targets = torch.empty((0,), dtype=torch.long)
            val_acc, macro_f1 = 0.0, 0.0
            per_cls_f1 = np.zeros(NUM_CLASSES)
            cm = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]

        composite = 0.65 * macro_f1 + 0.35 * val_acc
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(macro_f1, 4),
            "per_class_f1": {CLASS_NAMES[i]: round(float(per_cls_f1[i]), 4) for i in range(NUM_CLASSES)},
            "confusion_matrix": cm,
        }
        history.append(epoch_record)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | acc=%.3f | macro_F1=%.3f",
            epoch,
            num_epochs,
            train_loss,
            val_loss,
            val_acc,
            macro_f1,
        )

        if composite >= best_score:
            best_score = composite
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = all_logits
            best_val_targets = all_targets
            best_metrics = epoch_record

    if best_state is not None:
        model.load_state_dict(best_state)

    optimal_temp = calibrate_temperature(best_val_logits, best_val_targets)
    model.temperature.fill_(optimal_temp)
    elapsed_sec = round(time.perf_counter() - t_start, 2)

    ckpt_meta = {
        "profile_trained": profile.name,
        "backbone_mode": b_mode,
        "tube_frames": profile.tube_frames,
        "tube_size_trained": profile.tube_size,
        "epochs": num_epochs,
        "train_samples": len(train_files),
        "val_samples": len(val_files),
        "elapsed_sec": elapsed_sec,
        "optimal_temperature": round(optimal_temp, 3),
        "best_metrics": best_metrics,
        "history": history,
    }

    ckpt_out = resolve_path(checkpoint_path)
    lite_out = resolve_path(local_lite_path)
    save_referee_checkpoint(model, ckpt_out, metadata=ckpt_meta, fp16_storage=False)
    save_referee_checkpoint(model, lite_out, metadata=ckpt_meta, fp16_storage=True)

    logger.info("Saved primary checkpoint    -> %s", ckpt_out)
    logger.info("Saved Local-Lite checkpoint -> %s (FP16 compact, universal CPU/MPS/GPU)", lite_out)

    if drive_export_dir is not None:
        drv = Path(drive_export_dir)
        drv.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_out, drv / ckpt_out.name)
        shutil.copy2(lite_out, drv / lite_out.name)
        logger.info("Mirrored checkpoints to Google Drive -> %s", drv)

    return {
        "checkpoint_path": str(ckpt_out),
        "local_lite_checkpoint_path": str(lite_out),
        "elapsed_sec": elapsed_sec,
        "temperature": optimal_temp,
        "best_metrics": best_metrics,
        "history": history,
    }
