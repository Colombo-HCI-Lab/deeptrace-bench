"""FaceForensics++ c23. Use only the official test pairs, in both directions.

Place dataset/splits/test.json from ondyari/FaceForensics at revision
b952e41cba017eb37593c39e12bd884a934791e1 under splits/ beside original_sequences/
and manipulated_sequences/. The separate actor and DeepFakeDetection sets are excluded.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

TEST_SHA256 = "886f5a0da623c25820692e0d8dc33d197ddb1db527a7f1cfcb9bcbca60fe4f40"
METHODS = {
    "Deepfakes": "face_swap",
    "Face2Face": "reenactment",
    "FaceShifter": "face_swap",
    "FaceSwap": "face_swap",
    "NeuralTextures": "reenactment",
}


def build_manifest(root: Path) -> pd.DataFrame:
    """Require all 140 originals and all five matching sets of 140 manipulations."""
    raw = (root / "splits/test.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEST_SHA256:
        raise ValueError("Expected the pinned FaceForensics++ test split")
    rows = []
    for a, b in json.loads(raw):
        for target, source in [(a, b), (b, a)]:
            if not all(re.fullmatch(r"[0-9]{3}", key) for key in (target, source)):
                raise ValueError("Invalid FaceForensics++ identifier")
            for method in [None, *METHODS]:
                folder = (
                    f"manipulated_sequences/{method}" if method else "original_sequences/youtube"
                )
                stem = f"{target}_{source}" if method else target
                rel = f"{folder}/c23/videos/{stem}.mp4"
                if not (root / rel).is_file() or not (root / rel).stat().st_size:
                    raise FileNotFoundError(f"Missing or empty FF++ test video: {rel}")
                rows.append(
                    {
                        "item_id": f"ffpp/{method or 'youtube'}/{stem}",
                        "dataset": "ffpp",
                        "rel_path": rel,
                        "modality": "video",
                        "label": "fake" if method else "real",
                        "method": method,
                        "method_family": METHODS[method] if method else None,
                        "subject_id": target,
                        "source_subject_id": source if method else None,
                        "split": "test",
                    }
                )
    return pd.DataFrame(rows)
