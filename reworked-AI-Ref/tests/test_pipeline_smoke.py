"""End-to-end unit and smoke tests for `reworked-AI-Ref`."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_ref.constants import NUM_CLASSES  # noqa: E402
from ai_ref.data.preprocess import generate_synthetic_demo_tubes  # noqa: E402
from ai_ref.inference.referee import AIRefereeEngine  # noqa: E402
from ai_ref.models.r2plus1d_referee import (  # noqa: E402
    BallCentricR2Plus1DReferee,
    load_referee_checkpoint,
    save_referee_checkpoint,
)
from ai_ref.profiles import get_hardware_profile  # noqa: E402
from ai_ref.scrapers.onball_filter import (  # noqa: E402
    classify_l2m_onball_play,
    classify_replay_onball_play,
)
from ai_ref.tracking.ball_tracker import BallCentricTracker  # noqa: E402
from ai_ref.training.losses import MultiClassFocalLoss  # noqa: E402
from ai_ref.training.trainer import train_ai_referee  # noqa: E402


def _write_synthetic_basketball_mp4(dest: Path, num_frames: int = 36, width: int = 640, height: int = 360) -> Path:
    """Create a short synthetic basketball drive MP4 clip for tracker & HUD tests."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dest), fourcc, 24.0, (width, height))
    for t in range(num_frames):
        frac = t / max(1, num_frames - 1)
        frm = np.zeros((height, width, 3), dtype=np.uint8)
        frm[:, :] = (85, 130, 175)  # Hardwood BGR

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


class TestAIRefereePipeline(unittest.TestCase):
    def test_hardware_profiles(self) -> None:
        t4 = get_hardware_profile("colab-t4", device_override="cpu")
        lite = get_hardware_profile("local-lite", device_override="cpu")
        self.assertEqual(t4.tube_size, 224)
        self.assertEqual(t4.inference_windows, 3)
        self.assertEqual(lite.tube_size, 112)
        self.assertEqual(lite.inference_windows, 1)

    def test_strict_onball_filtering(self) -> None:
        # Valid L2M plays -> 3 classes
        c0 = classify_l2m_onball_play("Foul: Shooting", "CNC", "Defender maintains verticality on the drive.")
        self.assertTrue(c0.is_onball)
        self.assertEqual(c0.class_id, 0)

        c1 = classify_l2m_onball_play("Foul: Personal", "INC", "Defender reaches in and contacts dribbler's wrist.")
        self.assertTrue(c1.is_onball)
        self.assertEqual(c1.class_id, 1)

        c2 = classify_l2m_onball_play("Foul: Offensive", "CC", "Driver dislodges set legal defender on the drive.")
        self.assertTrue(c2.is_onball)
        self.assertEqual(c2.class_id, 2)

        # Excluded off-ball / loose-ball / screen / post-up / cutter L2M plays
        excl_screen = classify_l2m_onball_play("Foul: Offensive", "CC", "Player sets an illegal screen at top of key.")
        self.assertFalse(excl_screen.is_onball)

        excl_loose = classify_l2m_onball_play("Foul: Loose Ball", "CC", "Contact during the rebound.")
        self.assertFalse(excl_loose.is_onball)

        excl_offball_cut = classify_l2m_onball_play("Foul: Personal", "INC", "Defender holds cutter running across lane.")
        self.assertFalse(excl_offball_cut.is_onball)

        excl_no_ball_cue = classify_l2m_onball_play("Foul: Personal", "CC", "Player grabs jersey near baseline.")
        self.assertFalse(excl_no_ball_cue.is_onball)

        # Valid & Excluded Replay Archive plays
        r0 = classify_replay_onball_play(
            "Challenge of Called Foul: Knicks @ Celtics",
            "coachs-challenge",
            "The foul challenged by Boston was overturned to no foul due to marginal contact.",
        )
        self.assertTrue(r0.is_onball)
        self.assertEqual(r0.class_id, 0)

        r2 = classify_replay_onball_play(
            "Challenge of Called Foul: Clippers @ Spurs",
            "coachs-challenge",
            "The foul challenged by LA was overturned to an offensive foul on the ball handler.",
        )
        self.assertTrue(r2.is_onball)
        self.assertEqual(r2.class_id, 2)

        r_oob = classify_replay_onball_play(
            "Challenge OOB: Heat @ Bucks",
            "coachs-challenge",
            "Out of bounds ruling stands; Milwaukee ball.",
        )
        self.assertFalse(r_oob.is_onball)

        # Verbose HTML decision alias support
        c_alias = classify_l2m_onball_play("Foul: Shooting", "Correct Non-Call", "Clean contest on jumper.")
        self.assertTrue(c_alias.is_onball)
        self.assertEqual(c_alias.class_id, 0)

    def test_fp16_focal_loss_numerical_stability(self) -> None:
        loss_fn = MultiClassFocalLoss(class_weights=torch.tensor([1.0, 0.9, 1.4]))
        fp16_logits = torch.tensor([[12.0, -14.0, -8.0], [-9.0, 11.0, -6.0]], dtype=torch.float16, requires_grad=True)
        targets = torch.tensor([2, 0], dtype=torch.long)
        loss = loss_fn(fp16_logits, targets)
        self.assertFalse(torch.isnan(loss).item())
        self.assertFalse(torch.isinf(loss).item())
        loss.backward()
        self.assertIsNotNone(fp16_logits.grad)
        self.assertFalse(torch.isnan(fp16_logits.grad).any().item())

    def test_cross_resolution_model_and_local_lite_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model = BallCentricR2Plus1DReferee(pretrained=False)
            model.eval()

            # Forward pass at Colab T4 spatial size (224x224)
            x_t4 = torch.randn(2, 3, 16, 224, 224)
            with torch.no_grad():
                probs_t4 = model.predict_proba(x_t4)
            self.assertEqual(tuple(probs_t4.shape), (2, NUM_CLASSES))
            self.assertTrue(torch.allclose(probs_t4.sum(dim=-1), torch.ones(2), atol=1e-4))

            # Export FP16-compact Local-Lite checkpoint & reload with CPU dynamic INT8 quantization
            lite_ckpt = tmp_dir / "best_ai_ref_local_lite.pt"
            save_referee_checkpoint(model, lite_ckpt, metadata={"test": True}, fp16_storage=True)
            loaded_model, meta = load_referee_checkpoint(
                lite_ckpt,
                device="cpu",
                pretrained_fallback=False,
                quantize_cpu=True,
            )
            self.assertTrue(meta["checkpoint_loaded"])

            # Forward pass at Local-Lite spatial size (112x112) using exact same weights!
            x_lite = torch.randn(2, 3, 16, 112, 112)
            with torch.no_grad():
                probs_lite = loaded_model.predict_proba(x_lite)
            self.assertEqual(tuple(probs_lite.shape), (2, NUM_CLASSES))
            self.assertTrue(torch.allclose(probs_lite.sum(dim=-1), torch.ones(2), atol=1e-4))

    def test_end_to_end_tracker_training_and_hud_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tubes_dir = tmp_dir / "tubes"
            ckpt_full = tmp_dir / "best_ai_ref.pt"
            ckpt_lite = tmp_dir / "best_ai_ref_local_lite.pt"
            clip_mp4 = _write_synthetic_basketball_mp4(tmp_dir / "drive_play.mp4")
            out_mp4 = tmp_dir / "drive_play_annotated.mp4"

            lite_prof = get_hardware_profile("local-lite", device_override="cpu")

            # Verify tracker analyzes clip, identifies Offense vs Defense teams & crops 112 tube + (16,10) role kinematics
            tracker = BallCentricTracker(profile=lite_prof)
            track_res = tracker.analyze_video(clip_mp4)
            self.assertEqual(track_res.total_frames, 36)
            self.assertTrue(bool(track_res.offense_team_color))
            self.assertTrue(bool(track_res.defense_team_color))
            tube_112 = tracker.extract_ball_centered_tube(clip_mp4, track_res, tube_size=112)
            role_seq = tracker.extract_role_kinematics_sequence(track_res)
            self.assertEqual(tuple(tube_112.shape), (3, 16, 112, 112))
            self.assertEqual(tuple(role_seq.shape), (16, 10))
            self.assertEqual(tube_112.dtype, torch.uint8)

            # Generate synthetic 3-class tubes & run 2-epoch training
            generate_synthetic_demo_tubes(
                num_samples_per_class=4,
                tube_frames=16,
                tube_size=112,
                output_dir=tubes_dir,
            )
            train_out = train_ai_referee(
                profile=lite_prof,
                tubes_dir=tubes_dir,
                checkpoint_path=ckpt_full,
                local_lite_path=ckpt_lite,
                epochs=2,
                pretrained=False,
            )
            self.assertTrue(ckpt_full.exists())
            self.assertTrue(ckpt_lite.exists())
            self.assertEqual(len(train_out["history"]), 2)

            # Evaluate video & render annotated HUD MP4
            engine = AIRefereeEngine(profile=lite_prof, checkpoint_path=ckpt_lite)
            ruling = engine.evaluate_video(
                video_path=clip_mp4,
                render_annotated=True,
                output_video_path=out_mp4,
            )
            self.assertIn(ruling.predicted_class_id, (0, 1, 2))
            self.assertTrue(out_mp4.exists())
            self.assertGreater(out_mp4.stat().st_size, 1024)

    def test_cli_entrypoints(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "ai_ref", "profile", "--profile", "local-lite"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('"name": "local-lite"', proc.stdout)

    def test_live_local_web_app_http_roundtrip(self) -> None:
        import json
        import socket
        import time
        import urllib.request

        # Pick an unused ephemeral local port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]

        proc = subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "app.py"), "--host", "127.0.0.1", "--port", str(free_port), "--no-browser"],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            base_url = f"http://127.0.0.1:{free_port}"
            ready = False
            for _ in range(30):
                try:
                    with urllib.request.urlopen(f"{base_url}/api/status", timeout=1.0) as resp:
                        if resp.status == 200:
                            status_data = json.loads(resp.read().decode("utf-8"))
                            self.assertEqual(status_data["status"], "ok")
                            ready = True
                            break
                except Exception:
                    time.sleep(0.25)
            self.assertTrue(ready, "Local Web App failed to respond on /api/status")

            # Upload a synthetic basketball MP4 to POST /api/evaluate and verify H.264 video response
            with tempfile.TemporaryDirectory() as tmp:
                clip_path = _write_synthetic_basketball_mp4(Path(tmp) / "upload_test.mp4", num_frames=20)
                boundary = "----AIRefTestBoundary987654"
                body = (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="profile"\r\n\r\nlocal-lite\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="sensitivity"\r\n\r\n0.50\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="video"; filename="upload_test.mp4"\r\n'
                    f"Content-Type: video/mp4\r\n\r\n"
                ).encode("utf-8") + clip_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")

                req = urllib.request.Request(
                    f"{base_url}/api/evaluate",
                    data=body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45.0) as eval_resp:
                    self.assertEqual(eval_resp.status, 200)
                    payload = json.loads(eval_resp.read().decode("utf-8"))
                    self.assertIn("ruling", payload)
                    self.assertIn("video_url", payload)
                    self.assertIn("offense_team", payload["ruling"])
                    self.assertIn("defense_team", payload["ruling"])

                with urllib.request.urlopen(f"{base_url}{payload['video_url']}", timeout=10.0) as vid_resp:
                    self.assertEqual(vid_resp.status, 200)
                    vid_bytes = vid_resp.read()
                    self.assertGreater(len(vid_bytes), 1024)

                # Clean up generated web test video so data/annotated stays clean
                rendered = Path(payload["ruling"]["annotated_video_path"])
                rendered.unlink(missing_ok=True)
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


if __name__ == "__main__":
    unittest.main()
