"""Reference scores for Forensics Adapter, with upstream's own code and checkpoint.

Runs in the ``dfb`` virtualenv (Python 3.9, torch 1.13.1, timm 0.6.12 or 0.6.13, plus ftfy and
regex; docs/src/content/docs/adding_a_model.md says how to make it), not in this repo's
environment, and doesn't import this package. It builds ``DS`` from ``config/test.yaml`` and loads
``ckpt_best.pth`` after checking its pinned sha256. In place of downloading OpenAI's CLIP,
upstream's ``build_model`` builds it from the copy in that checkpoint, which replaces those weights
anyway.

Upstream makes an untrained fusion layer on every forward pass, so its scores are random. Both
sides seed torch's CPU generator with ``input.fusion_seed`` before each batch; without that nothing
could match. ``--seeds N`` instead scores the crops under N seeds and prints how far that layer
moves them.

Usage: <dfb venv>/bin/python scripts/parity_reference/forensics_adapter.py <run dir> [--seeds N]
"""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision.transforms as transforms
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--seeds", type=int, default=0)
args = parser.parse_args()
run = args.run.resolve()
spec = json.loads((run / "parity.json").read_text())
checkout = Path(spec["checkout"])
sys.path.insert(0, str(checkout))
import model.ds as ds  # noqa: E402  (the checkout's network)
from model.clip.model import build_model  # noqa: E402

checkpoint = Path(spec["weights_dir"]) / "ckpt_best.pth"
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != spec["weights"][checkpoint.name]:
    sys.exit(f"{checkpoint} doesn't match its pinned sha256")
state = torch.load(checkpoint, map_location="cpu", weights_only=True)
config = yaml.safe_load((checkout / "config" / "test.yaml").read_text())
prefix = "clip_model."
clip = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
ds.load = lambda *_args, **_kwargs: (build_model(clip).float(), None)
model = ds.DS(
    clip_name=config["clip_model_name"],
    adapter_vit_name=config["vit_name"],
    num_quires=config["num_quires"],
    fusion_map=config["fusion_map"],
    mlp_dim=config["mlp_dim"],
    mlp_out_dim=config["mlp_out_dim"],
    head_num=config["head_num"],
    device="cpu",
)
missing, unexpected = model.load_state_dict(state, strict=False)
if missing or unexpected:
    sys.exit(f"missing {missing}, unexpected {unexpected}")
model.float().eval()

normalise = transforms.Normalize(mean=config["mean"], std=config["std"])
to_tensor = transforms.ToTensor()
units = np.load(run / "inputs.npz")["units"]


def score(seed):
    out = []
    for start in range(0, len(units), 16):
        images = torch.stack([normalise(to_tensor(u)) for u in units[start : start + 16]])
        n = len(images)
        if n == 1:
            images = torch.cat([images, images])
        data = {
            "image": images,
            "label": torch.zeros(len(images), dtype=torch.long),
            "if_boundary": torch.zeros(len(images), 256),
        }
        torch.manual_seed(seed)
        with torch.no_grad():
            out.append(model(data, inference=True)["prob"][:n].numpy())
    return np.concatenate(out).astype(np.float64)


if args.seeds:
    runs = np.stack([score(seed) for seed in range(args.seeds)])
    spread = runs.max(axis=0) - runs.min(axis=0)
    print(f"{args.seeds} seeds, {len(units)} crops: P(fake) moves by a median of")
    print(f"{np.median(spread):.2e} per crop, at most {spread.max():.2e}")
    sys.exit()
np.save(run / "reference.npy", score(int(spec["input"]["fusion_seed"])))
(run / "reference.json").write_text(
    json.dumps(
        {
            "method": "upstream DS from config/test.yaml and ckpt_best.pth with every key matching,"
            " its untrained fusion layer seeded as the adapter's",
            "env": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "timm": timm.__version__,
            },
        },
        indent=2,
    )
)
print(f"reference scores for {len(units)} crops in {run}")
