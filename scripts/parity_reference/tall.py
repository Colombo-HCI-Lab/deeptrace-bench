"""Reference scores for TALL-Swin (MAVOS-DD), in DeepfakeBench's own PyTorch generation.

Runs in the ``dfb`` virtualenv with einops added (Python 3.9, torch 1.13.1, timm 0.6;
docs/src/content/docs/adding_a_model.md says how to make it), not in this repo's environment, and
doesn't import this package: only the standard-library import helper (``models/_upstream.py``),
loaded by path. It builds the fork's ``TALLDetector`` from its yaml and loads the original
``TALL_best.pth`` strictly, after checking its pinned sha256. Upstream's two ``.cuda()`` calls run
as no-ops on CPU, from a copy of the file without the adapter's patch. Each exported run of four
crops goes through the test transform (cubic resize to 224, ``ToTensor``, the yaml's
``Normalize``); the score is upstream's own ``prob``.

The crops come from the adapter's face pipeline, so this checks the network, weights and
transform, not the fork's dlib crops.

Usage: <dfb venv>/bin/python scripts/parity_reference/tall.py <run dir>
"""

import hashlib
import importlib
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torchvision.transforms as T
import yaml

run = Path(sys.argv[1]).resolve()
spec = json.loads((run / "parity.json").read_text())
helper_spec = importlib.util.spec_from_file_location("dtb_parity_helper", spec["helper"])
helper = importlib.util.module_from_spec(helper_spec)
helper_spec.loader.exec_module(helper)

checkpoint = Path(spec["weights_dir"]) / "TALL_best.pth"
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != spec["weights"][checkpoint.name]:
    sys.exit(f"{checkpoint} doesn't match its pinned sha256")

training = Path(spec["checkout"]) / "DeepfakeBench" / "training"
config = yaml.safe_load((training / "config/config/detector/tall.yaml").read_text())
config.update(pretrained=None, weights_path="")


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


class AnyLoss:
    def __getitem__(self, key):
        return lambda *args, **kwargs: None


torch.Tensor.cuda = lambda self, *args, **kwargs: self
with tempfile.TemporaryDirectory() as folder:
    for name in ("tall_detector.py", "base_detector.py"):  # as committed, not as patched
        source = subprocess.run(
            [
                "git",
                "-C",
                spec["checkout"],
                "show",
                f"HEAD:DeepfakeBench/training/detectors/{name}",
            ],
            check=True,
            capture_output=True,
        ).stdout
        (Path(folder) / name).write_bytes(source)
    with helper.scoped_modules(
        {"loss": stub("loss", LOSSFUNC=AnyLoss())}, purge=["metrics", "detectors", "loss"]
    ):
        helper.load_package(training / "metrics", "metrics")
        registry = importlib.import_module("metrics.registry")
        sys.modules["metrics.base_metrics_class"] = stub(
            "metrics.base_metrics_class", calculate_metrics_for_train=None
        )
        helper.load_package(Path(folder), "detectors").DETECTOR = registry.DETECTOR
        importlib.import_module("detectors.tall_detector")
        model = registry.DETECTOR["tall"](config)
model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
model.eval()

size = config["resolution"]
transform = T.Compose([T.ToTensor(), T.Normalize(mean=config["mean"], std=config["std"])])
units = np.load(run / "inputs.npz")["units"]
scores = []
with torch.no_grad():
    for start in range(0, len(units), 8):
        batch = [
            torch.stack(
                [
                    transform(cv2.resize(c, (size, size), interpolation=cv2.INTER_CUBIC))
                    for c in clip
                ]
            )
            for clip in units[start : start + 8]
        ]
        scores.append(model({"image": torch.stack(batch)}, inference=True)["prob"].numpy())
np.save(run / "reference.npy", np.concatenate(scores).astype(np.float64))
(run / "reference.json").write_text(
    json.dumps(
        {
            "method": "the fork's TALLDetector and TALL_best.pth strict, its test transform",
            "env": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "timm": timm.__version__,
            },
        },
        indent=2,
    )
)
print(f"reference scores for {len(units)} runs of four crops in {run}")
