"""Reference scores for NPR, with upstream's own network, checkpoint and test transform.

Runs in the ``dfb`` virtualenv (Python 3.9, torch 1.13.1, torchvision 0.14.1;
docs/src/content/docs/adding_a_model.md says how to make it), not in this repo's environment, and
doesn't import this package. It builds ``resnet50(num_classes=1)`` and loads the original
``NPR.pth``'s ``model`` entry strictly (``DataParallel``'s ``module.`` prefix stripped), after
checking its pinned sha256.
Each exported crop goes through ``binary_dataset``'s test transform with ``test.py``'s options
(resize to 256 x 256, no crop, ``ToTensor``, ImageNet's normalisation) and the sigmoid.

Usage: <dfb venv>/bin/python scripts/parity_reference/npr.py <run dir>
"""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

run = Path(sys.argv[1]).resolve()
spec = json.loads((run / "parity.json").read_text())
sys.path.insert(0, spec["checkout"])
from networks.resnet import resnet50  # noqa: E402  (the checkout's network)

checkpoint = Path(spec["weights_dir"]) / "NPR.pth"
if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != spec["weights"][checkpoint.name]:
    sys.exit(f"{checkpoint} doesn't match its pinned sha256")
model = resnet50(num_classes=1)
# torch 1.13's weights_only can't read the optimiser's floats in this file; the adapter's
# conversion reads the same bytes (checked above) with torch 2.8's
state = torch.load(checkpoint, map_location="cpu")["model"]
model.load_state_dict({k[len("module.") :]: v for k, v in state.items()}, strict=True)
model.eval()

transform = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)
units = np.load(run / "inputs.npz")["units"]
scores = []
with torch.no_grad():
    for start in range(0, len(units), 32):
        batch = torch.stack([transform(Image.fromarray(u)) for u in units[start : start + 32]])
        scores.extend(model(batch).sigmoid().flatten().tolist())
np.save(run / "reference.npy", np.asarray(scores, dtype=np.float64))
(run / "reference.json").write_text(
    json.dumps(
        {
            "method": "upstream resnet50 and NPR.pth strict, test.py's transform",
            "env": {"python": platform.python_version(), "torch": torch.__version__},
        },
        indent=2,
    )
)
print(f"reference scores for {len(units)} crops in {run}")
