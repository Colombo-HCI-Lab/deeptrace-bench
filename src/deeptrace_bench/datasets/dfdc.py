"""DFDC (Dolhansky et al., 2020), from the Kaggle competition's training zips.

Layout: ``dfdc_train_part_<n>/<name>.mp4`` with a ``metadata.json`` in each part giving every
file's ``label`` (REAL or FAKE) and, for a fake, its ``original``. Reals are about one in six.
Any number of parts may be present; the evalset names the parts it was scored on.

A FAKE may have had its face, its voice or both swapped and the metadata doesn't say which, so
``label_video`` and ``label_audio`` stay null. ``subject_id`` is the original video, which a fake
shares with its source.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATASET = "dfdc"
LABELS = {"REAL": "real", "FAKE": "fake"}


def build_manifest(root: Path) -> pd.DataFrame:
    """One row per video listed in a part's metadata and present on disk."""
    rows = []
    for meta in sorted(root.rglob("dfdc_train_part_*/metadata.json")):
        part = meta.parent.name
        for name, entry in sorted(json.loads(meta.read_text()).items()):
            path = meta.parent / name
            if not path.is_file():
                continue
            rows.append(
                {
                    "item_id": f"{DATASET}/{part}/{path.stem}",
                    "dataset": DATASET,
                    "rel_path": path.relative_to(root).as_posix(),
                    "modality": "audio_video",
                    "label": LABELS[entry["label"]],
                    "subject_id": Path(entry.get("original") or name).stem,
                    "split": part,
                }
            )
    return pd.DataFrame(rows)
