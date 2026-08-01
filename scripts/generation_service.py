# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small in-process generation service for the local ARDY motion viewer.

The official command-line generator is intentionally kept as the source of truth
for the actual model call.  This module mirrors that bounded inference path but
keeps the text encoder and ARDY model alive so a browser Generate button does
not reload the 8B encoder for every request.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import os
import threading

import numpy as np
import torch

from ardy.model.load_model import load_model, load_text_encoder
from ardy.model.registry import resolve_model_name
from ardy.motion_rep.tools import length_to_mask
from ardy.postprocess import post_process_motion
from ardy.skeleton import SOMASkeleton30
from ardy.tools import seed_everything, to_numpy

from generate import _default_history_frames, _select_sample


StatusCallback = Callable[[str], None]


class ArdyGenerationService:
    """Lazy, single-worker ARDY generator shared by the browser viewer."""

    def __init__(self, model_name: str = "core") -> None:
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        # Keep the large text encoder off the motion-model device by default.
        # TEXT_ENCODER_DEVICE remains an explicit local override for machines
        # that intentionally want the encoder on CUDA.
        self.text_encoder_device = os.environ.get("TEXT_ENCODER_DEVICE", "cpu")
        self.model_name = model_name
        self._model = None
        self._text_encoder = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _status(self, callback: StatusCallback | None, message: str) -> None:
        if callback is not None:
            callback(message)

    def _ensure_model(self, callback: StatusCallback | None) -> None:
        if self._model is not None:
            return

        encoder_label = self.text_encoder_device.split(":", 1)[0].upper()
        model_label = self.device.split(":", 1)[0].upper()
        self._status(callback, f"Loading official LLM2Vec on {encoder_label}…")
        self._text_encoder = load_text_encoder(mode=None, device=self.text_encoder_device)
        self._status(callback, f"Loading ARDY Core on {model_label}…")
        resolved_model = resolve_model_name(self.model_name)
        self._model = load_model(
            resolved_model,
            device=self.device,
            text_encoder=self._text_encoder,
        )
        self._status(callback, f"Model ready: {resolved_model}")

    def generate(
        self,
        prompt: str,
        duration: float,
        diffusion_steps: int | None = None,
        seed: int | None = None,
        cfg_text: float = 2.0,
        callback: StatusCallback | None = None,
        heading_degrees: float = 0.0,
    ) -> tuple[dict, float, str]:
        """Generate one Core motion and return ``(output, fps, model_name)``."""
        text = prompt.strip()
        if not text:
            raise ValueError("Prompt cannot be empty.")
        if duration <= 0:
            raise ValueError("Duration must be greater than zero.")
        heading_degrees = float(heading_degrees)
        if not math.isfinite(heading_degrees):
            raise ValueError("Heading must be a finite number of degrees.")

        with self._lock:
            self._ensure_model(callback)
            assert self._model is not None

            model = self._model
            resolved_model = resolve_model_name(self.model_name)
            fps = float(model.motion_rep.fps)
            num_frames = max(1, int(round(duration * fps)))
            num_base_steps = int(model.diffusion.num_base_steps)
            steps = num_base_steps if diffusion_steps is None else int(diffusion_steps)
            if not 1 <= steps <= num_base_steps:
                raise ValueError(f"Denoising steps must be between 1 and {num_base_steps}.")

            if seed is not None:
                seed_everything(int(seed))

            patch = model.num_frames_per_token
            history_frames = _default_history_frames(fps, model.gen_horizon_len, patch)
            self._status(
                callback,
                f"Preparing {num_frames} frames at {fps:g} FPS · heading {heading_degrees:g}°…",
            )

            lengths = torch.tensor([num_frames], device=self.device)
            pad_mask = length_to_mask(lengths)
            first_heading_angle = torch.tensor(
                [math.radians(heading_degrees)],
                device=self.device,
                dtype=torch.float32,
            )

            self._status(callback, f"Diffusion running · {steps} steps · CFG {cfg_text:g}…")
            with torch.no_grad():
                motion = model(
                    [text],
                    num_frames,
                    num_denoising_steps=steps,
                    pad_mask=pad_mask,
                    first_heading_angle=first_heading_angle,
                    motion_mask=None,
                    observed_motion=None,
                    cfg_weight=(float(cfg_text), 2.0),
                    crop_history_length=history_frames,
                )
                self._status(callback, "Decoding joint positions…")
                output = model.motion_rep.inverse(motion, is_normalized=True)

            if "g1" not in resolved_model.lower():
                self._status(callback, "Post-processing foot contacts…")
                corrected = post_process_motion(
                    output["local_rot_mats"],
                    output["root_positions"],
                    output["foot_contacts"],
                    model.skeleton,
                    constraint_lst=None,
                )
                output.update(corrected)

            if isinstance(model.skeleton, SOMASkeleton30):
                output = model.skeleton.output_to_SOMASkeleton77(output)

            self._status(callback, "Generation complete.")
            # The service always sends one prompt to the model, but the model
            # still returns a batch-shaped output: [1, T, J, ...].  Keep the
            # Viewer/NPZ contract identical to the official CLI by selecting
            # that single sample before history persistence and visualization.
            output = _select_sample(to_numpy(output), 0, 1)
            return output, fps, resolved_model
