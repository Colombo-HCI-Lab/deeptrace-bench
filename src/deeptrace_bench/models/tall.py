"""TALL-Swin (Xu et al., ICCV 2023) as the MAVOS-DD authors fine-tuned it on their dataset
(CroitoruAlin/MAVOS-DD, no licence stated; its DeepfakeBench folder is CC BY-NC 4.0).

TALL tiles four frames of a face into one 2 x 2 thumbnail and gives it to a Swin-B image
transformer, so the picture network sees motion as layout. TALL's own authors released no
weights; these are the MAVOS-DD paper's baseline.

The detector file comes from the checkout's copy of DeepfakeBench, imported with the same
stand-ins as the other DeepfakeBench detectors. ``patches/MAVOS-DD`` replaces its two hard-coded
``.cuda()`` calls with the input's device. Every key of the checkpoint has to match.

Input: 32 evenly spaced aligned face crops (256 px), cut into runs of four that do not overlap,
each crop resized to 224 with cubic interpolation and normalised with ImageNet's mean and std. A
video with fewer than 20 faced frames spaces its runs slightly differently upstream. Output:
softmax at index 1, P(fake), per run.

The crops are those of the fork's ``preprocess.py``, the step its README gives, which cuts the test
split (OpenCV, native-size frames, aligned). Its ``preprocess_gpu.py`` covers the training split too
and saves something else: 160 px box crops, unaligned, from frames shrunk to 512 px high. So the
model was most likely trained on other crops than it was tested on. The two moved a video's score
by up to 0.62 on MAVOS-DD Hindi (checked 2026-12-25), and this adapter keeps to the test path.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .deepfakebench import DeepfakeBenchDetector

_RUNS = 8


class TALLDetector(DeepfakeBenchDetector):
    """The fork's ``tall`` detector on runs of four face crops."""

    @property
    def training_dir(self) -> Path:
        """The fork keeps DeepfakeBench in a subfolder."""
        assert self.upstream_dir is not None
        path = Path(self.upstream_dir) / "DeepfakeBench" / "training"
        if not path.is_dir():
            msg = f"{path} is missing; run scripts/setup_models.py {self.config.id}"
            raise FileNotFoundError(msg)
        return path

    def detector_config(self) -> dict[str, Any]:
        """The fork's yaml, one folder deeper than DeepfakeBench's, with no ImageNet weights."""
        import yaml

        path = self.training_dir / "config" / "config" / "detector" / f"{self.name}.yaml"
        return {**yaml.safe_load(path.read_text()), "pretrained": None, "weights_path": ""}

    def score(self, inputs: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
        """P(fake) per run of four crops, ``[runs, 4, h, w, 3]`` RGB uint8."""
        torch = self._torch
        scores = []
        for start in range(0, len(inputs), _RUNS):
            runs = inputs[start : start + _RUNS]
            batch = np.stack([np.stack([self.preprocess(c) for c in run]) for run in runs])
            # upstream reshapes with ``view``, which needs the transposed crops laid out afresh
            x = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
            with torch.inference_mode():
                prob = self.model({"image": x}, inference=True)["prob"]
            scores.append(prob.float().cpu().numpy())
        return np.concatenate(scores) if scores else np.zeros(0)
