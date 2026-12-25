"""MRDF (Zou et al., ICASSP 2024, Vincent-ZHQ/MRDF, Apache-2.0) as the MAVOS-DD authors fine-tuned
it on their dataset (CroitoruAlin/MAVOS-DD, no licence stated): an audio-visual detector on
AV-HuBERT's architecture.

**Licence.** The network follows AV-HuBERT, whose licence (Meta) is discussed in ``avh_align.py``.
As there, no AV-HuBERT code is imported: ``avh_align.build_encoder`` rebuilds the same network
from standard parts, and parity against the real code shows it computes the same thing. MRDF's own
class, ``MRDF_CE``, is imported from the checkout and runs on it, with stand-ins for fairseq,
PyTorch Lightning and torchmetrics.

**The released model has no transformer layers.** The paper describes a 12-layer audio-visual
transformer. In the code, ``AVHubertModel`` gets its settings as a class rather than an object, so
the ``deepcopy`` meant to give the two small encoders their own zero-layer settings returns the
same class, and the main encoder is built with zero layers too. The checkpoint confirms it: under
``encoder`` it holds only the position convolution and a layer norm. This adapter runs what was
trained.

Inputs (``preprocess.av.WholeFrameAudioLoader``), as ``MAVOSDDDataset``:

- 30 whole colour frames spread over the video (all of them if it has fewer), no face crop,
  squeezed to 224 x 224 without antialiasing, scaled to [0, 1] and normalised with mean 0.421 and
  std 0.165;
- 26 log filterbanks of the 16 kHz mono audio, stacked four at a time (25 per second),
  layer-normalised, then cut to as many steps as there are frames. So 30 frames of the whole video
  meet the first 1.2 seconds of its sound, as upstream has it. Upstream resamples with an FFT over
  the track, our loader with soxr.

Output: two logits with real as class 1, so P(fake) is the softmax at **index 0**, one per video.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from . import _fairseq
from ._upstream import load_module, scoped_modules
from .avh_align import audio_features, build_encoder
from .base import Detector, resolve_device, unwrap_state, without_copies

log = logging.getLogger(__name__)

_MEAN, _STD = 0.421, 0.165
_SIZE = 224
# AVHubertConfig's defaults, with the zero layers the released model was trained with
_HPARAMS = {
    "encoder_embed_dim": 768,
    "encoder_layers": 0,
    "encoder_attention_heads": 12,
    "encoder_ffn_embed_dim": 3072,
    "audio_feat_dim": 104,
    "layer_norm_first": False,
}
# MRDF_CE holds AV-HuBERT's parts twice: in ``model``, and under the names its ``forward`` uses
_COPIES = {
    "model.feature_extractor_audio.": "feature_extractor_audio_hubert.",
    "model.feature_extractor_video.": "feature_extractor_video_hubert.",
    "model.layer_norm.": "project_hubert.0.",
    "model.post_extract_proj.": "project_hubert.1.",
    "model.encoder.": "fusion_encoder_hubert.",
}
_UNUSED = ("model.mask_emb", "model.final_proj.", "final_proj_")  # AV-HuBERT's pretraining
_ENCODER = "fusion_encoder_hubert."


def mrdf_state(state: Mapping[str, Any], source: str) -> dict[str, Any]:
    """The checkpoint's weights once each, with the encoder's fairseq names renamed.

    Raises:
        KeyError: for an encoder weight with no known counterpart.
        ValueError: if a duplicate differs from its original.
    """
    out = {}
    for key, value in without_copies(state, _COPIES, source).items():
        if key.startswith(_UNUSED):
            continue
        if key.startswith(_ENCODER):
            name = _fairseq.hf_name("encoder." + key.removeprefix(_ENCODER))
            key = _ENCODER + "hf." + str(name).removeprefix("encoder.")
        out[key] = value
    return out


def build_network(mrdf_ce: Path) -> Any:
    """Upstream's ``MRDF_CE`` on the rebuilt AV-HuBERT."""
    import torch.nn as nn

    class FairseqEncoder(nn.Module):
        """Answers fairseq's ``encoder(x, padding_mask=...)`` with transformers' encoder."""

        def __init__(self, hf: nn.Module) -> None:
            super().__init__()
            self.hf = hf

        def forward(self, x: Any, padding_mask: Any = None) -> tuple[Any, None]:
            assert padding_mask is None or not padding_mask.any(), "one video at a time, unpadded"
            return self.hf(x).last_hidden_state, None

    def av_hubert(**_kwargs: Any) -> nn.Module:
        model = build_encoder(_HPARAMS, in_channels=3)
        model.encoder = FairseqEncoder(model.encoder)
        model.dropout_input = nn.Identity()
        model.final_proj = nn.Identity()
        return model

    class Unused:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    def module(name: str, **attrs: Any) -> ModuleType:
        made = ModuleType(name)
        made.__dict__.update(attrs)
        return made

    metrics = ["Accuracy", "AUROC", "F1Score", "Recall", "Precision"]
    classification = module(
        "torchmetrics.classification", **{f"Binary{m}": Unused for m in metrics}
    )
    stubs = [
        module("pytorch_lightning", LightningModule=nn.Module),
        module("torchmetrics", classification=classification),
        module("src"),
        module("src.loss", ContrastLoss=Unused, MarginLoss=Unused),
        module("fairseq"),
        module("fairseq.modules", LayerNorm=nn.LayerNorm),
        module("fairseq.data"),
        module("fairseq.data.dictionary", Dictionary=Unused),
        module("model"),
        module("model.avhubert"),
        module("model.avhubert.hubert", AVHubertModel=av_hubert, AVHubertConfig=None),
        module(
            "model.avhubert.hubert_pretraining",
            AVHubertPretrainingConfig=None,
            AVHubertPretrainingTask=None,
        ),
    ]
    with scoped_modules({m.__name__: m for m in stubs}):
        network = load_module(mrdf_ce, "dtb_upstream_mrdf_ce").MRDF_CE()
    network.model = None  # its parts stay under the names ``forward`` uses
    return network


class MRDFDetector(Detector):
    """``MRDF_CE`` with the MAVOS-DD checkpoint."""

    @property
    def source(self) -> str:
        return self.config.weights[0].name

    def convert_checkpoint(self) -> Path | None:
        """Save the network's weights, without duplicates or the optimizer, as safetensors."""
        import torch

        if self.converted_is_current(self.source):
            return self.converted_path
        saved = torch.load(self.weights_dir / self.source, map_location="cpu", weights_only=True)
        return self.save_converted(mrdf_state(unwrap_state(saved), self.source), self.source)

    def load(self, device: str) -> None:
        """Build the network and load the weights, every key matching."""
        import torch

        assert self.upstream_dir is not None
        self.device = resolve_device(device)
        if self.device == "mps":
            self.device = "cpu"  # torch has no 3D max pooling on MPS
        model = build_network(Path(self.upstream_dir) / "MRDF" / "model" / "mrdf_ce.py")
        self.load_converted(model, self.source)
        self.model = model.eval().to(self.device)
        self._torch = torch
        log.info("MRDF loaded on %s", self.device)

    def score(self, inputs: dict[str, Any]) -> np.ndarray:  # type: ignore[override]
        """P(fake), one score per video."""
        torch = self._torch
        frames = torch.from_numpy(np.asarray(inputs["frames"])).permute(0, 3, 1, 2).float()
        frames = torch.nn.functional.interpolate(
            frames, size=(_SIZE, _SIZE), mode="bilinear", align_corners=False
        )
        video = ((frames / 255.0 - _MEAN) / _STD).permute(1, 0, 2, 3)[None]
        steps = video.shape[2]
        features = audio_features(np.asarray(inputs["audio"]), int(inputs["sample_rate"]))[:steps]
        audio = torch.zeros(1, features.shape[1], steps)
        audio[0, :, : len(features)] = torch.from_numpy(features).T
        mask = torch.zeros(1, steps, dtype=torch.bool)
        with torch.inference_mode():
            logits = self.model(video.to(self.device), audio.to(self.device), mask.to(self.device))
        return logits[0].float().softmax(dim=-1)[:, 0].cpu().numpy()
