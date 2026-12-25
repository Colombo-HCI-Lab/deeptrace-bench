"""AVFF (Oorloff et al., CVPR 2024) as the MAVOS-DD authors fine-tuned it on their dataset
(CroitoruAlin/MAVOS-DD, no licence stated), from OpenAVFF, an unofficial implementation: the
paper's authors released no code.

An audio and a video transformer, each with a small network that predicts the other's features;
a classifier reads the real and the predicted features together. The network, ``VideoCAVMAEFT``,
is imported from the checkout's ``AVFF/src/models``. Upstream's audio encoder overwrites two
classes inside timm when it is built; they are put back afterwards.

Inputs (``preprocess.av.WholeFrameAudioLoader``), as ``src/mavosdd_dataset.py`` in ``eval`` mode:

- 16 whole frames spread over the video, no face crop, squeezed to 224 x 224 (PIL's bilinear) and
  normalised with ImageNet's mean and std;
- the whole audio track at the file's own sample rate, centred, as 128 Kaldi filterbanks of its
  first channel (Hanning window, 10 ms shift, no dither), stretched or squeezed to 1,024 frames
  and normalised with upstream's mean and std. The filterbanks span the file's whole band, so the
  rate matters: resampling to 16 kHz first would feed the model something it never saw.

Output: two logits trained with binary cross-entropy against ``[fake, real]``, so P(fake) is the
softmax at **index 0**, one score per video. Upstream runs in half precision, this in fp32.
Upstream feeds blanks for a track it can't read; here such a video fails with its reason.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..preprocess import PreprocessError
from ._upstream import load_package
from .base import Detector, resolve_device

log = logging.getLogger(__name__)

_PACKAGE = "dtb_upstream_avff_models"
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_FBANK_MEAN, _FBANK_STD = -5.081, 4.4849
_FBANK_FRAMES = 1024
_SIZE = 224


class AVFFDetector(Detector):
    """OpenAVFF's fine-tuning network with the MAVOS-DD checkpoint."""

    @property
    def source(self) -> str:
        return self.config.weights[0].name

    def convert_checkpoint(self) -> Path | None:
        """Re-save the state dict as safetensors."""
        import torch

        if self.converted_is_current(self.source):
            return self.converted_path
        state = torch.load(self.weights_dir / self.source, map_location="cpu", weights_only=True)
        return self.save_converted(state, self.source)

    def _build(self) -> Any:
        import timm.models.vision_transformer as vit

        assert self.upstream_dir is not None
        load_package(Path(self.upstream_dir) / "AVFF" / "src" / "models", _PACKAGE)
        kept = vit.PatchEmbed, vit.Block
        try:
            return importlib.import_module(f"{_PACKAGE}.video_cav_mae").VideoCAVMAEFT()
        finally:
            vit.PatchEmbed, vit.Block = kept

    def load(self, device: str) -> None:
        """Build the network and load the weights, every key matching."""
        import torch

        self.device = resolve_device(device)
        model = self._build()
        self.load_converted(model, self.source)
        self.model = model.eval().to(self.device)
        self._torch = torch
        log.info("AVFF loaded on %s", self.device)

    def video(self, frames: np.ndarray) -> Any:
        """``[3, 16, 224, 224]`` from whole RGB uint8 frames."""
        from PIL import Image

        small = [Image.fromarray(f).resize((_SIZE, _SIZE), Image.BILINEAR) for f in frames]
        x = np.stack([np.asarray(f) for f in small]).astype(np.float32) / 255.0
        x = (x - np.float32(_MEAN)) / np.float32(_STD)
        return self._torch.from_numpy(x).permute(3, 0, 1, 2)

    def filterbanks(self, wave: np.ndarray, sample_rate: int) -> Any:
        """``[1024, 128]`` normalised filterbanks of a ``[channels, samples]`` track."""
        import torchaudio

        torch = self._torch
        if wave.shape[1] < 0.025 * sample_rate:  # one analysis window
            raise PreprocessError("too_short", f"{wave.shape[1]} audio samples at {sample_rate} Hz")
        waveform = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))
        fbank = torchaudio.compliance.kaldi.fbank(
            waveform - waveform.mean(),
            htk_compat=True,
            sample_frequency=sample_rate,
            use_energy=False,
            window_type="hanning",
            num_mel_bins=128,
            dither=0.0,
            frame_shift=10,
        )
        fbank = torch.nn.functional.interpolate(
            fbank.T[None], size=(_FBANK_FRAMES,), mode="linear", align_corners=False
        )[0].T
        return (fbank - _FBANK_MEAN) / _FBANK_STD

    def score(self, inputs: dict[str, Any]) -> np.ndarray:  # type: ignore[override]
        """P(fake), one score per video."""
        torch = self._torch
        audio = self.filterbanks(np.asarray(inputs["audio"]), int(inputs["sample_rate"]))
        video = self.video(np.asarray(inputs["frames"]))
        with torch.inference_mode():
            logits = self.model(audio[None].to(self.device), video[None].to(self.device))
        return logits.float().softmax(dim=-1)[:, 0].cpu().numpy()
