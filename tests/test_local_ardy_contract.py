"""Local ARDY integration contracts.

These tests deliberately avoid loading an 8B encoder or a diffusion checkpoint.
They protect the local viewer's device-routing, progress-stage, and history
boundary while keeping the real model call covered by the official scripts.
"""

from __future__ import annotations

import importlib
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

from ardy.skeleton import CoreSkeleton27
from ardy.viz.core_skin import CoreSkin


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))


load_model_module = importlib.import_module("ardy.model.load_model")
generation_module = importlib.import_module("generation_service")
visualize_module = importlib.import_module("visualize")


class _FakeEncoder:
    def __init__(self) -> None:
        self.to_calls: list[dict[str, object]] = []

    def to(self, **kwargs):
        self.to_calls.append(kwargs)
        return self


class _FakeMotionRep:
    fps = 20

    def inverse(self, _motion, is_normalized: bool) -> dict[str, np.ndarray]:
        assert is_normalized is True
        return {
            "posed_joints": np.zeros((1, 10, 27, 3), dtype=np.float32),
            "local_rot_mats": np.zeros((1, 10, 27, 3, 3), dtype=np.float32),
            "root_positions": np.zeros((1, 10, 3), dtype=np.float32),
            "foot_contacts": np.zeros((1, 10, 4), dtype=bool),
        }


class _FakeModel:
    motion_rep = _FakeMotionRep()
    diffusion = type("Diffusion", (), {"num_base_steps": 4})()
    num_frames_per_token = 4
    gen_horizon_len = 4
    skeleton = object()

    def __init__(self) -> None:
        self.last_kwargs: dict[str, object] = {}

    def __call__(self, *_args, **_kwargs):
        self.last_kwargs = _kwargs
        return object()


class CpuTextEncoderContractTests(TestCase):
    def test_explicit_cpu_text_encoder_device_wins_over_motion_device(self) -> None:
        encoder = _FakeEncoder()
        with mock.patch.dict(os.environ, {"TEXT_ENCODER_DEVICE": "cpu"}), mock.patch.object(
            load_model_module,
            "_select_text_encoder_conf",
            return_value=({"_target_": "fake"}, None),
        ), mock.patch.object(load_model_module, "instantiate_from_dict", return_value=encoder):
            result = load_model_module.load_text_encoder(mode="local", device="cuda")

        self.assertIs(result, encoder)
        self.assertEqual(encoder.to_calls[-1]["device"], "cpu")
        self.assertEqual(encoder.to_calls[-1]["dtype"], torch.bfloat16)


class HuggingFaceCacheContractTests(TestCase):
    def test_windows_cache_disables_symlink_snapshot_mode(self) -> None:
        original_env = os.environ.get("HF_HUB_DISABLE_SYMLINKS")
        original_flag = load_model_module.hf_constants.HF_HUB_DISABLE_SYMLINKS
        try:
            os.environ.pop("HF_HUB_DISABLE_SYMLINKS", None)
            with mock.patch.object(load_model_module.os, "name", "nt"):
                load_model_module._configure_hf_cache()

            self.assertEqual(os.environ["HF_HUB_DISABLE_SYMLINKS"], "1")
            self.assertTrue(load_model_module.hf_constants.HF_HUB_DISABLE_SYMLINKS)
        finally:
            load_model_module.hf_constants.HF_HUB_DISABLE_SYMLINKS = original_flag
            if original_env is None:
                os.environ.pop("HF_HUB_DISABLE_SYMLINKS", None)
            else:
                os.environ["HF_HUB_DISABLE_SYMLINKS"] = original_env


class GenerationServiceContractTests(TestCase):
    def test_service_defaults_text_encoder_to_cpu_and_reports_actual_model_device(self) -> None:
        service = generation_module.ArdyGenerationService(model_name="core")
        self.assertEqual(service.text_encoder_device, "cpu")
        service.device = "cpu"
        statuses: list[str] = []
        fake_encoder = _FakeEncoder()
        fake_model = _FakeModel()

        with mock.patch.object(generation_module, "load_text_encoder", return_value=fake_encoder) as load_encoder, mock.patch.object(
            generation_module, "load_model", return_value=fake_model
        ), mock.patch.object(generation_module, "resolve_model_name", return_value="ARDY-Core-RP-20FPS-Horizon40"), mock.patch.object(
            generation_module, "post_process_motion", return_value={}
        ), mock.patch.object(
            generation_module, "to_numpy", side_effect=lambda output: output
        ), mock.patch.object(generation_module, "seed_everything"):
            output, fps, model_name = service.generate(
                "A person sprints forward.",
                duration=0.5,
                diffusion_steps=1,
                seed=7,
                heading_degrees=90.0,
                callback=statuses.append,
            )

        load_encoder.assert_called_once_with(mode=None, device="cpu")
        self.assertEqual(fps, 20.0)
        self.assertEqual(model_name, "ARDY-Core-RP-20FPS-Horizon40")
        self.assertIn("posed_joints", output)
        self.assertEqual(output["posed_joints"].shape, (10, 27, 3))
        self.assertTrue(torch.allclose(fake_model.last_kwargs["first_heading_angle"], torch.tensor([math.pi / 2])))
        self.assertTrue(any("Loading ARDY Core on CPU" in status for status in statuses))
        self.assertIn("Generation complete.", statuses)


class HistoryContractTests(TestCase):
    def test_history_entry_is_reloadable_from_npz_and_manifest(self) -> None:
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            history_root = root / "outputs" / "ardy_history"
            manifest = history_root / "history.json"
            output = {"posed_joints": np.zeros((6, 27, 3), dtype=np.float32)}

            with mock.patch.object(visualize_module, "LOCAL_MOTION_ROOT", root), mock.patch.object(
                visualize_module, "HISTORY_ROOT", history_root
            ), mock.patch.object(visualize_module, "HISTORY_MANIFEST", manifest):
                entry = visualize_module.create_history_entry(
                    output,
                    fps=20.0,
                    prompt="A person sprints forward.",
                    model_name="ARDY-Core-RP-20FPS-Horizon40",
                    seed=7,
                    duration=0.3,
                    diffusion_steps=1,
                    cfg_text=2.0,
                    heading_degrees=90.0,
                )
                visualize_module.save_history_entries([entry])
                loaded = visualize_module.load_history_entries()

            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["id"], entry["id"])
            self.assertEqual(loaded[0]["frames"], 6)
            self.assertEqual(loaded[0]["heading_degrees"], 90.0)
            self.assertTrue((root / entry["path"]).exists())
            self.assertTrue((root / entry["path"]).with_name("session.json").exists())
            self.assertTrue(manifest.exists())


class ViewerDtypeContractTests(TestCase):
    def test_skinning_accepts_bfloat16_model_pose_with_float32_rig(self) -> None:
        skeleton = CoreSkeleton27()
        skin = CoreSkin(skeleton)
        rotations = torch.eye(3, dtype=torch.bfloat16).expand(1, 27, 3, 3).clone()
        positions = torch.zeros((1, 27, 3), dtype=torch.bfloat16)

        previous_default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            vertices = skin.skin(rotations, positions, rot_is_global=True)
        finally:
            torch.set_default_dtype(previous_default_dtype)

        self.assertEqual(vertices.dtype, torch.float32)
        self.assertEqual(vertices.shape[0], 1)


if __name__ == "__main__":
    import unittest

    unittest.main()
