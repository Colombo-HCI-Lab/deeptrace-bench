"""Reference scores for AVFF (OpenAVFF, MAVOS-DD), in upstream's own environment.

Runs in a virtualenv with OpenAVFF's versions (Python 3.10, torch, torchaudio 2.3.1, torchvision
0.18.1, timm 0.4.5, einops, numpy<2, pillow), not in this repo's environment, and doesn't import
this package. From the exported whole frames and audio on, it does what ``AVFF/inference.py`` and
``src/mavosdd_dataset.py`` (``eval`` mode) do: ``VideoCAVMAEFT`` with ``avff_mavos.pth``, which must
match every key, after a check of its pinned sha256; each frame through torchvision's ``Resize``,
``ToTensor`` and ``Normalize``; the body of ``_wav2fbank``. P(fake) is the softmax of upstream's two
logits at index 0 (its labels are ``[fake, real]``). Upstream runs under autocast on a GPU; this is
fp32 on CPU.

Usage: <avff venv>/bin/python scripts/parity_reference/avff.py <run dir>
"""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import torchaudio
import torchvision.transforms as T

run = Path(sys.argv[1]).resolve()
spec = json.loads((run / "parity.json").read_text())
checkpoint = Path(spec["weights_dir"]) / "avff_mavos.pth"
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != spec["weights"][checkpoint.name]:
    sys.exit(f"{checkpoint} doesn't match its pinned sha256")
sys.path.insert(0, str(Path(spec["checkout"]) / "AVFF"))
from src.models.video_cav_mae import VideoCAVMAEFT  # noqa: E402

model = torch.nn.DataParallel(VideoCAVMAEFT())
model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
model = model.module.eval()
preprocess = T.Compose(
    [
        T.ToPILImage(),
        T.Resize(size=(224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.4850, 0.4560, 0.4060], std=[0.2290, 0.2240, 0.2250]),
    ]
)


def wav2fbank(waveform, sr, target_length=1024):
    waveform = waveform - waveform.mean()
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform, htk_compat=True, sample_frequency=sr, use_energy=False,
        window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10,
    )  # fmt: skip
    return torch.nn.functional.interpolate(
        fbank.unsqueeze(0).transpose(1, 2),
        size=(target_length,), mode="linear", align_corners=False,
    ).transpose(1, 2).squeeze(0)  # fmt: skip


data = np.load(run / "inputs.npz")
scores = []
with torch.no_grad():
    for i in range(len(spec["items"])):
        fbank = wav2fbank(torch.from_numpy(data[f"{i}__audio"]), int(data[f"{i}__sample_rate"]))
        fbank = (fbank - -5.081) / 4.4849
        frames = torch.stack([preprocess(f) for f in data[f"{i}__frames"]]).permute(1, 0, 2, 3)
        logits = model(fbank[None], frames[None])
        scores.append(float(torch.softmax(logits, dim=-1)[0, 0]))
np.save(run / "reference.npy", np.asarray(scores, dtype=np.float64))
(run / "reference.json").write_text(
    json.dumps(
        {
            "method": "upstream VideoCAVMAEFT and avff_mavos.pth strict, mavosdd_dataset.py's eval "
            "transforms on the exported frames and audio",
            "env": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torchaudio": torchaudio.__version__,
                "timm": timm.__version__,
            },
        },
        indent=2,
    )
)
print(f"reference scores for {len(scores)} videos in {run}")
