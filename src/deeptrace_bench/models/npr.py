"""NPR (Tan et al., CVPR 2024, chuangchuangtan/NPR-DeepfakeDetection, no licence declared): a
small ResNet on neighbouring pixel relationships, trained on ProGAN images.

Upstream's ``resnet50`` keeps only the first two stages and feeds them the image minus its
half-size nearest-neighbour copy scaled back up, so what it reads is the local pattern a
generator's up-sampling leaves. The network is upstream's own, imported from the checkout.

Input: 256 x 256 face crops from the shared pipeline, the size upstream's ``test.py`` resizes to
(``loadSize``, no crop), with ImageNet's normalisation. The halving needs an even side. Output:
the sigmoid of the one logit, P(fake), per frame (``ImageFolder`` labels ``0_real``, ``1_fake``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ._upstream import load_module
from .base import Detector, resolve_device

log = logging.getLogger(__name__)

_SOURCE = "NPR.pth"
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_BATCH = 32


class NPRDetector(Detector):
    """Upstream's truncated ResNet-50 on neighbouring pixel relationships."""

    def convert_checkpoint(self) -> Path | None:
        """Re-save the network's weights as safetensors."""
        import torch

        if self.converted_is_current(_SOURCE):
            return self.converted_path
        state = torch.load(self.weights_dir / _SOURCE, map_location="cpu", weights_only=True)
        return self.save_converted(state, _SOURCE)

    def load(self, device: str) -> None:
        """Build upstream's network and load the weights, every key matching."""
        import torch

        self.device = resolve_device(device)
        assert self.upstream_dir is not None
        module = load_module(self.upstream_dir / "networks" / "resnet.py", "dtb_upstream_npr")
        model = module.resnet50(num_classes=1)
        self.load_converted(model, _SOURCE)
        self.model = model.eval().to(self.device)
        self._torch = torch
        shape = (1, 3, 1, 1)
        self._mean = torch.tensor(_MEAN).view(shape).to(self.device)
        self._std = torch.tensor(_STD).view(shape).to(self.device)
        log.info("NPR loaded on %s", self.device)

    def score(self, inputs: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
        """P(fake) per 256 x 256 face crop (RGB uint8)."""
        torch = self._torch
        crops = np.asarray(inputs)
        scores = []
        for start in range(0, len(crops), _BATCH):
            batch = torch.from_numpy(crops[start : start + _BATCH]).to(self.device)
            x = batch.permute(0, 3, 1, 2).float().div(255).sub(self._mean).div(self._std)
            with torch.inference_mode():
                scores.append(self.model(x).sigmoid().reshape(-1).cpu().numpy())
        return np.concatenate(scores) if scores else np.zeros(0)
