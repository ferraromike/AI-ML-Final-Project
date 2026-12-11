"""End-to-end unit and product integration tests for `reworked-AI-Ref`."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_ref.constants import (  # noqa: E402
    DEFAULT_WHISTLE_SENSITIVITY,
    NUM_CLASSES,
    ROLE_KINEMATIC_DIM,
    TUBES_DIR,
    WEIGHTS_DIR,
)
from ai_ref.data.dataset import (  # noqa: E402
    OnBallPlayBagDataset,
    gpu_prepare_video_batch,
    normalize_rgb_tube,
    stratified_train_val_split,
)
from ai_ref.data.drive_cache import restore_tubes_from_drive_tar, save_tubes_to_drive_tar  # noqa: E402
from ai_ref.data.preprocess import (  # noqa: E402
    add_labeled_clip_for_tuning,
    generate_synthetic_demo_tubes,
    get_tubes_dataset_stats,
    preprocess_onball_videos,
)
from ai_ref.inference.referee import AIRefereeEngine, apply_whistle_calibration  # noqa: E402
from ai_ref.models.r2plus1d_referee import (  # noqa: E402
    BallCentricR2Plus1DReferee,
    OffenseDefenseRoleEncoder,
    load_referee_checkpoint,
    save_referee_checkpoint,
)
from ai_ref.profiles import get_hardware_profile  # noqa: E402
from ai_ref.scrapers.l2m_scraper import chronological_nba_game_key  # noqa: E402
from ai_ref.scrapers.onball_filter import (  # noqa: E402
    classify_l2m_onball_play,
    classify_replay_onball_play,
)
from ai_ref.scrapers.unified_builder import interleave_recent_class_and_source  # noqa: E402
from ai_ref.tracking.ball_tracker import BallCentricTracker, _compute_single_crop_pose_features  # noqa: E402
from ai_ref.training.losses import MultiClassFocalLoss, compute_whistle_frame_loss  # noqa: E402
from ai_ref.training.trainer import calibrate_temperature, train_ai_referee  # noqa: E402


def _write_synthetic_basketball_mp4(dest: Path, num_frames: int = 36, width: int = 640, height: int = 360) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dest), fourcc, 24.0, (width, height))
    for t in range(num_frames):
        frac = t / max(1, num_frames - 1)
        frm = np.zeros((height, width, 3), dtype=np.uint8)
        frm[:, :] = (85, 130, 175)

        ox = int(width * (0.28 + 0.34 * frac))
        dx = int(width * (0.68 - 0.24 * frac))
        cy = int(height * 0.58)
        cv2.rectangle(frm, (ox - 20, cy - 65), (ox + 20, cy + 65), (210, 90, 40), -1)
        cv2.rectangle(frm, (dx - 20, cy - 65), (dx + 20, cy + 65), (235, 235, 235), -1)

        bx = ox + 18
        by = cy - 28 - int(14 * np.sin(np.pi * frac))
        cv2.circle(frm, (bx, by), 11, (25, 120, 245), -1)
        writer.write(frm)
    writer.release()
    return dest


class TestAIRefereeStudioPipeline(unittest.TestCase):
    def test_hardware_profiles_and_normal_ram_t4_bounds(self) -> None:
        with patch("ai_ref.profiles.detect_system_ram_gb", return_value=12.7), patch(
            "ai_ref.profiles.detect_compute_device",
            return_value=("cuda", "Tesla T4 (15.0 GB CUDA)", 15.0, 7),
        ):
            t4_norm = get_hardware_profile("colab-t4")
            self.assertFalse(t4_norm.high_ram)
            self.assertEqual(t4_norm.backbone_arch, "swin3d_s")
            self.assertEqual(t4_norm.detector_mode, "basketball_yolo11s")
            self.assertEqual(t4_norm.tube_size, 224)
            self.assertEqual(t4_norm.preprocess_chunk_clips, 8)
            self.assertGreaterEqual(t4_norm.yolo_batch_size, 192)
            self.assertGreaterEqual(t4_norm.pose_batch_size, 256)
            self.assertEqual(t4_norm.batch_size * t4_norm.accum_steps, 16)

        lite = get_hardware_profile("local-lite", device_override="cpu")
        self.assertEqual(lite.tube_size, 112)

    def test_strict_two_gate_onball_filtering(self) -> None:
        c0 = classify_l2m_onball_play("Foul: Shooting", "CNC", "Defender maintains verticality on the drive.")
        self.assertTrue(c0.is_onball)
        self.assertEqual(c0.class_id, 0)

        c1 = classify_l2m_onball_play("Foul: Personal", "INC", "Defender reaches in and contacts dribbler's wrist.")
        self.assertTrue(c1.is_onball)
        self.assertEqual(c1.class_id, 1)

        c2 = classify_l2m_onball_play("Foul: Offensive", "CC", "Driver dislodges set legal defender on the drive.")
        self.assertTrue(c2.is_onball)
        self.assertEqual(c2.class_id, 2)

        self.assertFalse(classify_l2m_onball_play("Foul: Offensive", "CC", "Player sets an illegal screen.").is_onball)
        self.assertFalse(classify_l2m_onball_play("Foul: Loose Ball", "CC", "Contact during the rebound.").is_onball)
        self.assertFalse(classify_l2m_onball_play("Foul: Personal", "INC", "Defender holds cutter across lane.").is_onball)
        self.assertFalse(classify_l2m_onball_play("Foul: Personal", "CC", "Player grabs jersey near baseline.").is_onball)

        r2 = classify_replay_onball_play(
            "Challenge of Called Foul: Clippers @ Spurs",
            "coachs-challenge",
            "The foul challenged by LA was overturned to an offensive foul on the ball handler.",
        )
        self.assertTrue(r2.is_onball)
        self.assertEqual(r2.class_id, 2)

    def test_pose_confidence_gating_and_role_alignment(self) -> None:
        base_row = np.zeros(ROLE_KINEMATIC_DIM, dtype=np.float32)
        base_row[15] = 0.0
        kpts_xy = np.zeros((2, 17, 2), dtype=np.float32)
        # Upper body confident inside 224x224 crop
        kpts_xy[0, [5, 6, 7, 8, 9, 10]] = [[80, 70], [95, 70], [90, 95], [105, 95], [108, 102], [112, 100]]
        kpts_xy[1, [5, 6, 7, 8, 9, 10]] = [[130, 68], [145, 68], [122, 92], [135, 92], [114, 101], [128, 98]]
        # Hallucinated overlapping ankles inside crop, but with near-zero confidence!
        kpts_xy[0, [15, 16]] = [[110, 200], [112, 200]]
        kpts_xy[1, [15, 16]] = [[111, 200], [113, 200]]
        kpts_conf = np.full((2, 17), 0.85, dtype=np.float32)
        kpts_conf[:, [13, 14, 15, 16]] = 0.04  # Low-confidence ankles must be rejected!

        out_low = _compute_single_crop_pose_features(
            kpts_xy=kpts_xy,
            kpts_conf=kpts_conf,
            crop_w=224,
            crop_h=224,
            base_row=base_row,
            crop_hint=(0.50, 0.45, 0.40, 0.45, 0.62, 0.45),
        )
        self.assertEqual(float(out_low[15]), 0.0)
        self.assertGreater(float(out_low[10]), 0.0)

        # When ankles ARE confident, lower-body landing intrusion updates properly
        kpts_conf[:, [15, 16]] = 0.90
        out_high = _compute_single_crop_pose_features(
            kpts_xy=kpts_xy,
            kpts_conf=kpts_conf,
            crop_w=224,
            crop_h=224,
            base_row=base_row,
            crop_hint=(0.50, 0.45, 0.40, 0.45, 0.62, 0.45),
        )
        self.assertGreater(float(out_high[15]), 0.80)

    def test_temporal_order_sensitivity_and_vars_multiview_masking(self) -> None:
        torch.manual_seed(7)
        enc = OffenseDefenseRoleEncoder(in_dim=ROLE_KINEMATIC_DIM, embed_dim=64, num_heads=4)
        enc.eval()
        # Ramp sequence vs time-reversed ramp sequence MUST produce distinct representations!
        seq_fwd = torch.linspace(0.0, 1.0, steps=16).view(1, 16, 1).repeat(1, 1, ROLE_KINEMATIC_DIM)
        seq_rev = torch.flip(seq_fwd, dims=[1])
        with torch.no_grad():
            emb_fwd = enc(seq_fwd)
            emb_rev = enc(seq_rev)
        diff = float(torch.norm(emb_fwd - emb_rev).item())
        self.assertGreater(diff, 1e-3, "Role encoder must be sensitive to temporal frame ordering!")

        # Verify VARS Multi-View masking skips padded views and gives exact single-view equivalence when 1 view valid
        model = BallCentricR2Plus1DReferee(pretrained=False, backbone_arch="r2plus1d_18")
        model.eval()
        v1 = torch.randn(2, 3, 16, 112, 112)
        v2_garbage = torch.randn(2, 3, 16, 112, 112) * 50.0
        rk1 = torch.randn(2, 16, ROLE_KINEMATIC_DIM)
        rk2_garbage = torch.randn(2, 16, ROLE_KINEMATIC_DIM) * 50.0

        bag_x = torch.stack([v1, v2_garbage], dim=1)
        bag_rk = torch.stack([rk1, rk2_garbage], dim=1)
        mask_only_first = torch.tensor([[True, False], [True, False]])

        with torch.no_grad():
            logits_single = model(v1, role_kinematics=rk1)
            logits_masked, attn_w = model.forward_with_attention(bag_x, role_kinematics=bag_rk, view_mask=mask_only_first)

        self.assertTrue(torch.allclose(logits_single, logits_masked, atol=1e-4))
        self.assertAlmostEqual(float(attn_w[0, 0].item()), 1.0, places=3)
        self.assertAlmostEqual(float(attn_w[0, 1].item()), 0.0, places=3)

    def test_fp16_focal_loss_numerical_stability(self) -> None:
        loss_fn = MultiClassFocalLoss(class_weights=torch.tensor([1.0, 0.9, 1.4]))
        fp16_logits = torch.tensor([[12.0, -14.0, -8.0], [-9.0, 11.0, -6.0]], dtype=torch.float16, requires_grad=True)
        targets = torch.tensor([2, 0], dtype=torch.long)
        loss = loss_fn(fp16_logits, targets)
        self.assertFalse(torch.isnan(loss).item())
        loss.backward()
        self.assertFalse(torch.isnan(fp16_logits.grad).any().item())

    def test_swin3d_s_cross_resolution_and_legacy_r2plus1d_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model = BallCentricR2Plus1DReferee(pretrained=False, backbone_arch="swin3d_s")
            model.eval()

            x_224 = torch.randn(2, 3, 16, 224, 224)
            rk_16 = torch.randn(2, 16, ROLE_KINEMATIC_DIM)
            with torch.no_grad():
                probs_224 = model.predict_proba(x_224, role_kinematics=rk_16)
            self.assertEqual(tuple(probs_224.shape), (2, NUM_CLASSES))
            self.assertTrue(torch.allclose(probs_224.sum(dim=-1), torch.ones(2), atol=1e-4))

            lite_ckpt = tmp_dir / "swin3d_local_lite.pt"
            save_referee_checkpoint(model, lite_ckpt, metadata={"test": True}, fp16_storage=True)
            loaded, meta = load_referee_checkpoint(lite_ckpt, device="cpu", pretrained_fallback=False, quantize_cpu=True)
            self.assertEqual(meta["backbone_arch"], "swin3d_s")
            self.assertTrue(meta["use_vars_multiview"])

            x_112 = torch.randn(2, 2, 3, 16, 112, 112)
            rk_mv = torch.randn(2, 2, 16, ROLE_KINEMATIC_DIM)
            with torch.no_grad():
                probs_112, v_w = loaded.predict_proba_with_attention(x_112, role_kinematics=rk_mv, temperature_override=1.2)
            self.assertEqual(tuple(probs_112.shape), (2, NUM_CLASSES))
            self.assertEqual(tuple(v_w.shape), (2, 2))
            self.assertTrue(torch.allclose(probs_112.sum(dim=-1), torch.ones(2), atol=1e-4))

    def test_drive_tar_cache_play_bagging_and_group_stratified_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_tubes = tmp_dir / "tubes_src"
            dst_tubes = tmp_dir / "tubes_dst"
            tar_file = tmp_dir / "cache" / "onball_tubes_cache.tar"

            generate_synthetic_demo_tubes(num_samples_per_class=3, tube_frames=16, tube_size=112, output_dir=src_tubes)
            sample_pt = next(src_tubes.glob("*.pt"))
            payload = torch.load(sample_pt, map_location="cpu", weights_only=False)
            for ang in (0, 1):
                p_copy = dict(payload)
                p_copy["play_id"] = f"rep_multi_999_ang{ang}"
                p_copy["base_play_id"] = "rep_multi_999"
                torch.save(p_copy, src_tubes / f"rep_multi_999_ang{ang}.pt")

            packed = save_tubes_to_drive_tar(tar_file, tubes_dir=src_tubes)
            self.assertEqual(packed, 11)
            restored = restore_tubes_from_drive_tar(tar_file, tubes_dir=dst_tubes)
            self.assertEqual(restored, 11)

            all_pts = sorted(dst_tubes.glob("*.pt"))
            bag_ds = OnBallPlayBagDataset(all_pts, target_size=112, max_views=2)
            # 9 single-angle synthetic plays + 1 two-angle `rep_multi_999` play = 10 unique plays!
            self.assertEqual(len(bag_ds), 10)

            tr, va = stratified_train_val_split(all_pts, val_ratio=0.25, seed=7)
            tr_names = {p.name for p in tr}
            va_names = {p.name for p in va}
            self.assertFalse(
                ("rep_multi_999_ang0.pt" in tr_names and "rep_multi_999_ang1.pt" in va_names)
                or ("rep_multi_999_ang1.pt" in tr_names and "rep_multi_999_ang0.pt" in va_names)
            )

    def test_zero_jump_tracker_training_and_hud_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tubes_dir = tmp_dir / "tubes"
            ckpt_lite = tmp_dir / "test_swin3d.pt"
            clip_mp4 = _write_synthetic_basketball_mp4(tmp_dir / "drive_play.mp4")
            out_mp4 = tmp_dir / "drive_play_annotated.mp4"

            lite_prof = get_hardware_profile("local-lite", device_override="cpu", detector_mode="yolo11n")
            tracker = BallCentricTracker(profile=lite_prof, allow_hf_download=False)
            track_res = tracker.analyze_video(clip_mp4, start_sec=0.2, end_sec=1.3, ball_box_scale=1.10)
            rgb_tube, role_pose = tracker.extract_tube_and_role_pose(clip_mp4, track_res, tube_size=112, run_pose=False)
            self.assertEqual(tuple(rgb_tube.shape), (3, 16, 112, 112))
            self.assertEqual(tuple(role_pose.shape), (16, ROLE_KINEMATIC_DIM))
            self.assertGreater(track_res.ball_box_side, 60)
            self.assertFalse(hasattr(track_res.frame_tracks[0], "offense_box"))
            self.assertEqual(len(track_res.frame_tracks[0].ball_box), 4)

            xs = np.array([ft.ball_xy[0] for ft in track_res.frame_tracks])
            max_frame_jump = float(np.max(np.abs(np.diff(xs))))
            self.assertLessEqual(max_frame_jump, 0.06 * track_res.width)

            generate_synthetic_demo_tubes(num_samples_per_class=3, tube_frames=16, tube_size=112, output_dir=tubes_dir)
            train_out = train_ai_referee(
                profile=lite_prof,
                tubes_dir=tubes_dir,
                checkpoint_path=ckpt_lite,
                local_lite_path=None,
                backbone_arch="swin3d_s",
                epochs=2,
                pretrained=False,
            )
            self.assertTrue(ckpt_lite.exists())
            self.assertEqual(train_out["backbone_arch"], "swin3d_s")

            engine = AIRefereeEngine(profile=lite_prof, checkpoint_path=ckpt_lite)
            ruling = engine.evaluate_video(
                video_path=clip_mp4,
                render_annotated=True,
                output_video_path=out_mp4,
                foul_sensitivity=0.55,
                charge_block_bias=0.10,
                start_sec=0.1,
                end_sec=1.2,
                ball_box_scale=1.05,
                playback_speed=0.5,
            )
            self.assertIn(ruling.predicted_class_id, (0, 1, 2))
            self.assertGreater(ruling.ball_box_side, 60)
            self.assertEqual(len(ruling.view_attention_weights), ruling.inference_windows_evaluated)
            self.assertTrue(out_mp4.exists())

    def test_super_batched_multi_clip_preprocessing(self) -> None:
        import csv
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            tubes_dir = tmp_dir / "tubes"
            meta_csv = tmp_dir / "meta.csv"

            rows = []
            for i in range(4):
                mp4_p = _write_synthetic_basketball_mp4(raw_dir / f"rep_play_{i:03d}.mp4", num_frames=30)
                rows.append(
                    {
                        "play_id": f"rep_play_{i:03d}",
                        "source": "replay_archive",
                        "class_id": i % 3,
                        "class_name": ["no_foul", "defensive_foul", "offensive_foul"][i % 3],
                        "video_path": str(mp4_p),
                    }
                )
            with open(meta_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            base_prof = get_hardware_profile("colab-t4", device_override="cpu", detector_mode="yolo11n")
            sb_prof = replace(base_prof, preprocess_chunk_clips=2, yolo_batch_size=16, pose_batch_size=16, scan_fps=10.0)
            tar_ckpt = tmp_dir / "incremental_cache.tar"
            summary = preprocess_onball_videos(
                profile=sb_prof,
                metadata_csv=meta_csv,
                output_dir=tubes_dir,
                angles_per_replay=2,
                min_contact_score=0.05,
                allow_hf_download=False,
                drive_checkpoint_tar=tar_ckpt,
                checkpoint_every_clips=2,
            )
            self.assertEqual(summary["processed_clips"], 4)
            self.assertGreaterEqual(summary["processed_tubes"], 4)
            self.assertTrue(tar_ckpt.exists())
            pt_list = list(tubes_dir.glob("*.pt"))
            self.assertGreaterEqual(len(pt_list), 4)
            sample_payload = torch.load(pt_list[0], map_location="cpu", weights_only=False)
            self.assertEqual(tuple(sample_payload["rgb_tube"].shape), (3, 16, 224, 224))
            self.assertEqual(tuple(sample_payload["role_kinematics"].shape), (16, ROLE_KINEMATIC_DIM))

    def test_gpu_uint8_batch_prep_and_instant_engine_recalibration(self) -> None:
        raw_u8 = torch.randint(0, 256, (2, 2, 3, 16, 112, 112), dtype=torch.uint8)
        rk_in = torch.randn(2, 2, 16, ROLE_KINEMATIC_DIM)
        norm_batch, rk_out = gpu_prepare_video_batch(raw_u8, rk_in, backbone_arch="swin3d_s", augment=False)
        ref_single = normalize_rgb_tube(raw_u8[0, 1], target_size=112, backbone_arch="swin3d_s")
        self.assertTrue(torch.allclose(norm_batch[0, 1], ref_single, atol=1e-5))
        self.assertTrue(torch.allclose(rk_out, rk_in, atol=1e-6))

        aug_batch, aug_rk = gpu_prepare_video_batch(raw_u8, rk_in, backbone_arch="swin3d_s", augment=True)
        self.assertEqual(tuple(aug_batch.shape), (2, 2, 3, 16, 112, 112))
        self.assertFalse(torch.isnan(aug_batch).any().item())
        self.assertFalse(torch.isnan(aug_rk).any().item())

        logits_v = torch.tensor([[4.0, 0.5, -1.0], [-1.0, 3.5, 0.2], [0.1, -0.5, 3.8]], dtype=torch.float32)
        tgts_v = torch.tensor([0, 1, 2], dtype=torch.long)
        t_opt = calibrate_temperature(logits_v, tgts_v, class_weights=torch.tensor([1.0, 1.0, 1.5]))
        self.assertGreaterEqual(t_opt, 0.65)
        self.assertLessEqual(t_opt, 2.15)

        with tempfile.TemporaryDirectory() as tmp:
            clip_mp4 = _write_synthetic_basketball_mp4(Path(tmp) / "cache_test.mp4", num_frames=24)
            lite_prof = get_hardware_profile("local-lite", device_override="cpu", detector_mode="yolo11n")
            eng = AIRefereeEngine(profile=lite_prof)
            r1 = eng.evaluate_video(clip_mp4, render_annotated=False)
            t0 = time.perf_counter()
            r2 = eng.evaluate_video(clip_mp4, render_annotated=False, foul_sensitivity=0.80, temperature_override=1.4)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_ms, 50.0)
            self.assertEqual(r1.whistle_frame_idx, r2.whistle_frame_idx)
            cached_tt = eng.get_cached_track_and_peak_tube(clip_mp4)
            self.assertIsNotNone(cached_tt)

    def test_whistle_sensitivity_065_scaling_and_multi_source_interleaving(self) -> None:
        self.assertAlmostEqual(DEFAULT_WHISTLE_SENSITIVITY, 0.65, places=3)

        # 1. Clear legal guarding play stays NO FOUL at default 0.65 sensitivity
        p_clean, pred_clean, _ = apply_whistle_calibration(np.array([0.62, 0.22, 0.16]), foul_sensitivity=0.65)
        self.assertEqual(pred_clean, 0)
        self.assertAlmostEqual(float(p_clean.sum()), 1.0, places=5)

        # 2. Split-foul collision (57% total foul mass split across Def/Off) calls DEFENSIVE FOUL at 0.65
        p_split, pred_split, _ = apply_whistle_calibration(np.array([0.43, 0.35, 0.22]), foul_sensitivity=0.65)
        self.assertEqual(pred_split, 1)
        self.assertGreater(float(p_split[1] + p_split[2]), 0.50)

        # 3. Monotonic smooth foul-probability scaling across [0.25 .. 0.95] around 0.65
        foul_totals = []
        for s_val in (0.25, 0.45, 0.65, 0.80, 0.95):
            ps, _, _ = apply_whistle_calibration(np.array([0.48, 0.30, 0.22]), foul_sensitivity=s_val)
            self.assertAlmostEqual(float(ps.sum()), 1.0, places=5)
            foul_totals.append(float(ps[1] + ps[2]))
        for idx in range(len(foul_totals) - 1):
            self.assertLess(foul_totals[idx], foul_totals[idx + 1])

        # 4. Chronological newest-first sorting & Replay/L2M source interleaving
        self.assertGreater(
            chronological_nba_game_key("0022601215", "2026-27"),
            chronological_nba_game_key("0042500407", "2025-26"),
        )
        mixed_rows = [
            {"play_id": "rep_old", "source": "replay_archive", "game_id": "0042500401", "season": "2025-26", "class_id": 1, "mp4_url": "u1"},
            {"play_id": "rep_new", "source": "replay_archive", "game_id": "0022601230", "season": "2026-27", "class_id": 1, "mp4_url": "u2"},
            {"play_id": "l2m_new", "source": "l2m", "game_id": "0022601215", "season": "2026-27", "class_id": 1, "mp4_url": "u3"},
        ]
        ordered = interleave_recent_class_and_source(mixed_rows)
        self.assertEqual([r["play_id"] for r in ordered], ["rep_new", "l2m_new", "rep_old"])

    def test_frame_slider_whistle_supervision_and_temporal_loss(self) -> None:
        torch.manual_seed(11)
        model = BallCentricR2Plus1DReferee(pretrained=False, backbone_arch="swin3d_s")
        model.configure_trainable_layers("frozen_cached")
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)

        # Cached 768-D embeddings + distinct 16-frame kinematic signature peaking around frame 4
        emb_bag = torch.randn(1, 2, 768)
        rk_bag = torch.randn(1, 2, 16, ROLE_KINEMATIC_DIM) * 0.2
        rk_bag[0, 0, 4, :] += 2.5
        vmask = torch.tensor([[True, True]])
        wtgt = torch.tensor([[4, -1]], dtype=torch.long)
        ww = torch.tensor([[2.5, 1.25]], dtype=torch.float32)

        for _ in range(18):
            opt.zero_grad()
            _, _, _, frame_logits = model.forward_with_attention_and_frames(
                emb_bag, role_kinematics=rk_bag, view_mask=vmask
            )
            w_loss = compute_whistle_frame_loss(frame_logits, vmask, wtgt, ww)
            w_loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            _, _, _, learned_fl = model.forward_with_attention_and_frames(
                emb_bag, role_kinematics=rk_bag, view_mask=vmask
            )
        pred_whistle_t = int(torch.argmax(learned_fl[0, 0]).item())
        self.assertEqual(pred_whistle_t, 4, "Whistle localizer must converge onto the user-pinned whistle frame!")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tubes_dir = tmp_dir / "tubes_whistle"
            clip_mp4 = _write_synthetic_basketball_mp4(tmp_dir / "whistle_teach.mp4", num_frames=48)
            lite_prof = get_hardware_profile("local-lite", device_override="cpu", detector_mode="yolo11n")
            tracker = BallCentricTracker(profile=lite_prof, allow_hf_download=False)

            res = add_labeled_clip_for_tuning(
                video_path=clip_mp4,
                class_id=1,
                profile=lite_prof,
                output_dir=tubes_dir,
                foul_frame_idx=12,
                no_foul_frame_idx=38,
                shared_tracker=tracker,
            )
            self.assertEqual(res["foul_frame_idx"], 12)
            self.assertEqual(res["no_foul_frame_idx"], 38)
            self.assertTrue(res["negative_window_saved"])
            self.assertGreaterEqual(int(res["saved_tubes"]), 2)

            saved_pts = sorted(tubes_dir.glob("*.pt"))
            pos_targets = []
            neg_count = 0
            for p_file in saved_pts:
                pl = torch.load(p_file, map_location="cpu", weights_only=False)
                self.assertTrue(pl.get("user_whistle_supervised"))
                if pl["class_id"] == 1:
                    pos_targets.append(int(pl["whistle_target_idx"]))
                elif pl["class_id"] == 0:
                    self.assertEqual(int(pl["whistle_target_idx"]), -1)
                    neg_count += 1
            self.assertGreaterEqual(len(pos_targets), 1)
            self.assertTrue(all(0 <= t < 16 for t in pos_targets))
            self.assertEqual(neg_count, 1)

            # Verify synthetic tubes are excluded automatically once >= 6 real/user tubes exist
            generate_synthetic_demo_tubes(num_samples_per_class=2, tube_frames=16, tube_size=112, output_dir=tubes_dir)
            for k in range(5):
                add_labeled_clip_for_tuning(
                    video_path=clip_mp4,
                    class_id=0,
                    profile=lite_prof,
                    output_dir=tubes_dir,
                    no_foul_frame_idx=20 + k,
                    shared_tracker=tracker,
                )
            st = get_tubes_dataset_stats(tubes_dir)
            self.assertEqual(len(list(tubes_dir.glob("synth_*.pt"))), 6)
            self.assertGreaterEqual(st["user_tubes"], 6)
            self.assertEqual(st["synthetic_tubes"], 0)
            self.assertEqual(st["total_tubes"], st["real_base_tubes"] + st["user_tubes"])

    def test_live_studio_web_app_controls_and_model_tuning(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]

        proc = subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "app.py"), "--host", "127.0.0.1", "--port", str(free_port), "--no-browser"],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        temp_tuned_ckpt = WEIGHTS_DIR / "_unit_test_tuned.pt"
        had_tubes_before = any(TUBES_DIR.glob("*.pt"))
        try:
            base_url = f"http://127.0.0.1:{free_port}"
            ready = False
            for _ in range(30):
                try:
                    with urllib.request.urlopen(f"{base_url}/api/status", timeout=1.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.25)
            self.assertTrue(ready, "Studio Web App failed to start")

            with tempfile.TemporaryDirectory() as tmp:
                clip_path = _write_synthetic_basketball_mp4(Path(tmp) / "studio_clip.mp4", num_frames=18)
                boundary = "----AIRefStudioBoundary123"
                body = (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="profile"\r\n\r\nlocal-lite\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="detector"\r\n\r\nyolo11n\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="sensitivity"\r\n\r\n0.55\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="charge_block_bias"\r\n\r\n-0.05\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="ball_box_scale"\r\n\r\n1.05\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="playback_speed"\r\n\r\n0.5\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="video"; filename="studio_clip.mp4"\r\n'
                    f"Content-Type: video/mp4\r\n\r\n"
                ).encode("utf-8") + clip_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")

                req = urllib.request.Request(
                    f"{base_url}/api/evaluate",
                    data=body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60.0) as eval_resp:
                    payload = json.loads(eval_resp.read().decode("utf-8"))
                    self.assertIn("ruling", payload)
                    self.assertTrue(payload.get("clip_id"))
                    self.assertIn("timeline", payload["ruling"])
                    self.assertGreater(len(payload["ruling"]["timeline"].get("contact", [])), 0)
                    Path(payload["ruling"]["annotated_video_path"]).unlink(missing_ok=True)

                # Verify zero-reupload cached `clip_id` re-evaluation & progress endpoint
                re_body = (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="clip_id"\r\n\r\n{payload["clip_id"]}\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="job_id"\r\n\r\ntest_job_1\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="profile"\r\n\r\nlocal-lite\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="detector"\r\n\r\nyolo11n\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="sensitivity"\r\n\r\n0.65\r\n'
                    f"--{boundary}--\r\n"
                ).encode("utf-8")
                re_req = urllib.request.Request(
                    f"{base_url}/api/evaluate",
                    data=re_body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
                with urllib.request.urlopen(re_req, timeout=30.0) as re_resp:
                    re_payload = json.loads(re_resp.read().decode("utf-8"))
                    self.assertIn("ruling", re_payload)
                    Path(re_payload["ruling"]["annotated_video_path"]).unlink(missing_ok=True)

                with urllib.request.urlopen(f"{base_url}/api/eval_progress?job_id=test_job_1", timeout=5.0) as pr_resp:
                    pr_data = json.loads(pr_resp.read().decode("utf-8"))
                    self.assertEqual(pr_data["progress"], 1.0)

                # Verify frame-slider whistle & no-foul annotation endpoint `/api/add_sample`
                add_body = (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="clip_id"\r\n\r\n{payload["clip_id"]}\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="class_id"\r\n\r\n1\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="foul_frame_idx"\r\n\r\n3\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="no_foul_frame_idx"\r\n\r\n15\r\n'
                    f"--{boundary}--\r\n"
                ).encode("utf-8")
                add_req = urllib.request.Request(
                    f"{base_url}/api/add_sample",
                    data=add_body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
                existing_tubes = set(TUBES_DIR.glob("*.pt")) if TUBES_DIR.exists() else set()
                try:
                    with urllib.request.urlopen(add_req, timeout=30.0) as add_resp:
                        add_data = json.loads(add_resp.read().decode("utf-8"))
                        self.assertEqual(add_data.get("foul_frame_idx"), 3)
                        self.assertEqual(add_data.get("no_foul_frame_idx"), 15)
                        self.assertGreaterEqual(int(add_data.get("saved_tubes", 0)), 2)
                finally:
                    if TUBES_DIR.exists():
                        for tf in TUBES_DIR.glob("*.pt"):
                            if tf not in existing_tubes:
                                tf.unlink(missing_ok=True)

                tune_req = urllib.request.Request(
                    f"{base_url}/api/tune",
                    data=json.dumps(
                        {
                            "init_mode": "fresh",
                            "backbone_arch": "r2plus1d_18",
                            "backbone_mode": "frozen_cached",
                            "epochs": 2,
                            "lr": 0.0005,
                            "max_samples": 12,
                            "save_name": "_unit_test_tuned.pt",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(tune_req, timeout=10.0) as tr_resp:
                    self.assertEqual(tr_resp.status, 200)

                finished_tune = False
                for _ in range(80):
                    with urllib.request.urlopen(f"{base_url}/api/tune_status", timeout=5.0) as st_resp:
                        st = json.loads(st_resp.read().decode("utf-8"))
                        if not st["running"]:
                            self.assertIsNone(st["error"])
                            finished_tune = True
                            break
                    time.sleep(0.5)
                self.assertTrue(finished_tune)
                self.assertTrue(temp_tuned_ckpt.exists())
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            temp_tuned_ckpt.unlink(missing_ok=True)
            if not had_tubes_before and TUBES_DIR.exists():
                for f in TUBES_DIR.glob("*"):
                    if f.is_file():
                        f.unlink(missing_ok=True)

    def test_colab_notebook_main_branch_and_cell_syntax(self) -> None:
        import ast
        import inspect

        sig = inspect.signature(train_ai_referee)
        self.assertEqual(sig.parameters["early_stopping_patience"].default, 0)

        swin_model = BallCentricR2Plus1DReferee(pretrained=False, backbone_arch="swin3d_s")
        trainable_p, _ = swin_model.configure_trainable_layers("partial_finetune")
        self.assertGreater(trainable_p, 22_000_000)

        nb_path = PROJECT_ROOT / "AI_Referee_Colab_T4.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn('REPO_BRANCH = "main"', full_text)
        self.assertIn("blob/main/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb", full_text)
        self.assertIn("early_stopping_patience=0", full_text)
        self.assertIn('train_result["checkpoint_path"]', full_text)
        self.assertNotIn('REPO_BRANCH = "rework"', full_text)
        self.assertNotIn("blob/rework/", full_text)
        self.assertNotIn("files.upload()", full_text)

        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                ast.parse(src, filename=f"cell_{idx}")

        repo_root = PROJECT_ROOT.parent
        self.assertFalse((repo_root / "NBA-Replay-Foul-Classifier").exists())
        self.assertFalse((repo_root / "NBA-Foul-Classifier-WIP").exists())


if __name__ == "__main__":
    unittest.main()
