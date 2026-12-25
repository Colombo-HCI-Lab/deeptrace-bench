"""Forensics Adapter (Cui et al., CVPR 2025, OUC-VAS/ForensicsAdapter, CC BY-NC 4.0): a small ViT
beside a frozen CLIP ViT-L/14 that looks for blending boundaries and steers CLIP's attention.

Upstream's ``DS`` network is imported from the checkout. Its CLIP loader would download OpenAI's
weights, and its trainer imports are for training, so both get stand-ins; the released checkpoint
holds the whole of CLIP, from which upstream's own ``build_model`` builds it. Upstream loads the
checkpoint with ``strict=False``; here every key has to match.

**The released model is random at inference.** ``Adapter.fuse`` makes a new, untrained ``Fusion``
layer on every forward pass and adds 0.01 times its output to the ViT's patches, so upstream's
scores differ from run to run (by at most 0.014 per crop over five seeds, 2026-12-25) and no
checkpoint holds that layer. The adapter seeds CPU's generator
(``input.fusion_seed``) before each batch, which makes a crop's score repeatable and independent of
the batch it is in.

Input: 256 x 256 aligned face crops, DeepfakeBench's, with CLIP's normalisation. Upstream resizes
them to 224 for CLIP itself. Output: the softmax at index 1, P(fake), per frame.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from ._upstream import load_module, load_package, scoped_modules
from .base import Detector, resolve_device, unwrap_state

log = logging.getLogger(__name__)

_SOURCE = "ckpt_best.pth"
_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)
_BATCH = 16
_PATCHES = 256
_CLIP = "clip_model."
# ``RecAttnClip`` holds the same CLIP image encoder again under these names.
_SHARED = {
    "rec_attn_clip.vit.": "clip_model.visual.",
    "rec_attn_clip.resblocks.": "clip_model.visual.transformer.resblocks.",
    "rec_attn_clip.ln_post.": "clip_model.visual.ln_post.",
    "rec_attn_clip.proj": "clip_model.visual.proj",
}
# config/test.yaml
_NETWORK = {
    "clip_name": "ViT-L/14",
    "adapter_vit_name": "vit_tiny_patch16_224",
    "num_quires": 128,
    "fusion_map": {0: 0, 1: 1, 2: 8, 3: 15},
    "mlp_dim": 256,
    "mlp_out_dim": 128,
    "head_num": 16,
}


def without_shared(state: Mapping[str, Any]) -> dict[str, Any]:
    """The checkpoint without its second copy of CLIP's image encoder.

    Raises:
        ValueError: if a copy differs from the original, so dropping it would change the model.
    """
    import torch

    kept = {}
    for key, value in state.items():
        prefix = next((p for p in _SHARED if key.startswith(p)), None)
        if prefix is None:
            kept[key] = value
            continue
        original = state.get(_SHARED[prefix] + key.removeprefix(prefix))
        if original is None or not torch.equal(original, value):
            raise ValueError(f"{_SOURCE}: {key} isn't a copy of CLIP's own weight")
    return kept


class ForensicsAdapterDetector(Detector):
    """Upstream's ``DS`` network, its untrained fusion layer seeded."""

    def convert_checkpoint(self) -> Path | None:
        """Drop the duplicate CLIP encoder and save the rest as safetensors."""
        import torch

        if self.converted_is_current(_SOURCE):
            return self.converted_path
        state = torch.load(self.weights_dir / _SOURCE, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in unwrap_state(state).items()}
        return self.save_converted(without_shared(state), _SOURCE)

    def _build(self, clip_state: dict[str, Any]) -> Any:
        """Upstream's network around a CLIP built from the checkpoint's own weights."""
        assert self.upstream_dir is not None
        root = self.upstream_dir / "model"
        build_clip = load_module(root / "clip" / "model.py", "dtb_upstream_fa_clip").build_model

        clip = ModuleType("model.clip.clip")
        clip.load = lambda *_args, **_kwargs: (build_clip(dict(clip_state)), None)
        metrics = ModuleType("trainer.metrics.base_metrics_class")
        metrics.calculate_metrics_for_train = None
        stubs = {
            "model.clip": ModuleType("model.clip"),
            "model.clip.clip": clip,
            "trainer": ModuleType("trainer"),
            "trainer.metrics": ModuleType("trainer.metrics"),
            "trainer.metrics.base_metrics_class": metrics,
        }
        with scoped_modules(stubs, purge=["model", "trainer"]):
            load_package(root, "model")
            from model.ds import DS

            return DS(**_NETWORK, device="cpu").float()

    def load(self, device: str) -> None:
        """Build the network and load the weights, every key matching."""
        import torch
        from safetensors.torch import load_file

        if not self.converted_path.exists():
            raise RuntimeError(
                f"{self.converted_path} is missing; run scripts/setup_models.py {self.config.id}"
            )
        self.device = resolve_device(device)
        state = load_file(str(self.converted_path))
        model = self._build(
            {k.removeprefix(_CLIP): v for k, v in state.items() if k.startswith(_CLIP)}
        )
        # upstream leaves it a slice of a longer tensor, which safetensors refuses to load into
        vit = model.adapter.vit_model
        vit.pos_embed = torch.nn.Parameter(vit.pos_embed.detach().clone())
        self.load_converted(model, _SOURCE)
        # MPS refuses to convolve the transposed features upstream hands this block; same values
        model.adapter.mask_decoder.register_forward_pre_hook(
            lambda _module, args: tuple(x.contiguous() for x in args)
        )
        self.model = model.eval().to(self.device)
        # upstream moves the untrained layer and its inputs to these
        for part in (model, model.adapter, model.rec_attn_clip):
            part.device = self.device
        self.seed = int(self.config.input["fusion_seed"])
        self._torch = torch
        shape = (1, 3, 1, 1)
        self._mean = torch.tensor(_MEAN).view(shape).to(self.device)
        self._std = torch.tensor(_STD).view(shape).to(self.device)
        log.info("Forensics Adapter loaded on %s (fusion seed %d)", self.device, self.seed)

    def score(self, inputs: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
        """P(fake) per 256 x 256 face crop (RGB uint8)."""
        torch = self._torch
        crops = np.asarray(inputs)
        scores = []
        for start in range(0, len(crops), _BATCH):
            batch = torch.from_numpy(crops[start : start + _BATCH]).to(self.device)
            n = len(batch)
            if n == 1:  # upstream squeezes the batch dimension away
                batch = torch.cat([batch, batch])
            x = batch.permute(0, 3, 1, 2).float().div(255).sub(self._mean).div(self._std)
            data = {
                "image": x,
                "label": torch.zeros(len(x), dtype=torch.long, device=self.device),
                # weights the boundary map, a second output the score doesn't use
                "if_boundary": torch.zeros(len(x), _PATCHES, device=self.device),
            }
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                prob = self.model(data, inference=True)["prob"]
            self.model.prob.clear()  # upstream keeps every batch for its own metrics
            self.model.label.clear()
            scores.append(prob[:n].float().cpu().numpy())
        return np.concatenate(scores) if scores else np.zeros(0)
