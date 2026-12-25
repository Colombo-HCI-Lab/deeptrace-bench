"""Reference scores for MRDF (MAVOS-DD), on the real AV-HuBERT code and fairseq.

Runs in the ``fairseq`` virtualenv (Python 3.9, torch 1.13.1, fairseq 0.12.2;
docs/src/content/docs/adding_a_model.md) with python_speech_features, scipy, opencv, pillow and tqdm
added, not in this repo's environment, and doesn't import this package. It imports the checkout's
``MRDF_CE`` with its own ``model/avhubert`` and loads ``MRDF_CE.ckpt`` strictly, after checking its
pinned sha256. From the exported whole frames and 16 kHz audio on, each video goes through the
bodies of ``custom_utils.load_video`` and ``MAVOSDDDataset``'s ``load_feature``, ``__getitem__`` and
``collater`` for a batch of one. P(fake) is the softmax at index 0 (upstream's class 1 is real).

PyTorch Lightning, torchmetrics, decord and the losses are training or file-reading code, so
stand-ins take their names. The adapter rebuilds AV-HuBERT without fairseq, so agreement here is
what shows the rebuild is right.

Usage: <fairseq venv>/bin/python scripts/parity_reference/mrdf.py <run dir>
"""

import hashlib
import json
import platform
import sys
import types
from pathlib import Path

import fairseq
import numpy as np
import torch
import torch.nn.functional as F
from python_speech_features import logfbank

run = Path(sys.argv[1]).resolve()
spec = json.loads((run / "parity.json").read_text())
checkpoint = Path(spec["weights_dir"]) / "MRDF_CE.ckpt"
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != spec["weights"][checkpoint.name]:
    sys.exit(f"{checkpoint} doesn't match its pinned sha256")


class Unused:
    def __init__(self, *args, **kwargs):
        pass


def stub(name, **attrs):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__dict__.update(attrs)
    return sys.modules[name]


root = Path(spec["checkout"]) / "MRDF"
stub("pytorch_lightning", LightningModule=torch.nn.Module)
metrics = ("Accuracy", "AUROC", "F1Score", "Recall", "Precision")
stub(
    "torchmetrics",
    classification=types.SimpleNamespace(**{f"Binary{m}": Unused for m in metrics}),
)
stub("decord", VideoReader=None, cpu=None)
stub("src")
stub("src.loss", ContrastLoss=Unused, MarginLoss=Unused)
stub("model").__path__ = [str(root / "model")]  # skip __init__.py, which imports every variant
stub("model.avhubert").__path__ = [str(root / "model" / "avhubert")]
import model.avhubert.utils as custom_utils  # noqa: E402
from model.mrdf_ce import MRDF_CE  # noqa: E402

network = MRDF_CE()
# torch 1.13's weights_only can't read Lightning's callback state; the bytes are checked above
state = torch.load(checkpoint, map_location="cpu")["state_dict"]
network.load_state_dict(state, strict=True)
network.eval()
layers = len(network.model.encoder.layers)

transform = custom_utils.Compose(
    [custom_utils.Normalize(0.0, 255.0), custom_utils.Normalize(0.421, 0.165)]
)


def load_video(frames):
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    frames = F.interpolate(frames, size=224, mode="bilinear", align_corners=False)
    return transform(frames.permute(0, 2, 3, 1).numpy())


def load_audio(wav_data, video_feats, stack_order=4):
    feats = logfbank(wav_data, samplerate=16_000).astype(np.float32)
    if len(feats) % stack_order != 0:
        res = stack_order - len(feats) % stack_order
        feats = np.concatenate([feats, np.zeros([res, feats.shape[1]]).astype(feats.dtype)], axis=0)
    feats = feats.reshape(-1, stack_order * feats.shape[1])
    diff = len(feats) - len(video_feats)
    if diff < 0:
        feats = np.concatenate([feats, np.zeros([-diff, feats.shape[-1]], dtype=feats.dtype)])
    elif diff > 0:
        feats = feats[:-diff]
    return feats


data = np.load(run / "inputs.npz")
scores = []
with torch.no_grad():
    for i in range(len(spec["items"])):
        assert int(data[f"{i}__sample_rate"]) == 16_000
        video = load_video(data[f"{i}__frames"])
        audio = torch.from_numpy(load_audio(data[f"{i}__audio"], video).astype(np.float32))
        audio = F.layer_norm(audio, audio.shape[1:])[None].transpose(1, 2)
        video = torch.from_numpy(video.astype(np.float32))[None].permute((0, 4, 1, 2, 3))
        mask = torch.zeros(1, video.shape[2], dtype=torch.bool)
        logits = network(video.contiguous(), audio, mask)[0]
        scores.append(float(torch.softmax(logits, dim=1)[0, 0]))
np.save(run / "reference.npy", np.asarray(scores, dtype=np.float64))
(run / "reference.json").write_text(
    json.dumps(
        {
            "method": "upstream MRDF_CE on its own AV-HuBERT and fairseq, MRDF_CE.ckpt strict, "
            f"MAVOSDDDataset's transforms; {layers} transformer layers, as the checkpoint has",
            "env": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "fairseq": fairseq.__version__,
            },
        },
        indent=2,
    )
)
print(f"reference scores for {len(scores)} videos in {run}; {layers} transformer layers")
