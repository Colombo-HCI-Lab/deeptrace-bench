"""Deepfake-Eval-2024 audio. The CSV without source links matches the pinned audio tree.

Use the audio labels even for files in video containers. The authors' fine-tuning
split has no bearing on frozen evaluation and the access agreement forbids training.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

DATASET = "deepfake_eval_2024"
META = "audio-metadata-publish.csv"
METADATA_FILES = [META]


def labels_from_metadata(files: dict[str, bytes]) -> dict[str, str]:
    """Read the same file-to-label mapping for remote samples and full builds."""
    labels = {}
    for row in csv.DictReader(io.StringIO(files[META].decode("utf-8-sig"))):
        name = row["Filename"]
        rel = f"audio-data/{name}"
        if not name or Path(name).name != name or name == ".." or rel in labels:
            raise ValueError("Invalid or duplicate audio filename")
        labels[rel] = {"Real": "real", "Fake": "fake"}[row["Ground Truth"]]
    return labels


def build_manifest(root: Path) -> pd.DataFrame:
    """Keep only files present in the local tree, which may be a smoke sample."""
    labels = labels_from_metadata({META: (root / META).read_bytes()})
    return pd.DataFrame(
        {
            "item_id": f"{DATASET}/{Path(rel).name}",
            "dataset": DATASET,
            "rel_path": rel,
            "modality": "audio",
            "label": label,
        }
        for rel, label in labels.items()
        if (root / rel).is_file()
    )
