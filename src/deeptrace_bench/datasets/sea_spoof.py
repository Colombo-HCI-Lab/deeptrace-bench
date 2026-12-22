"""SEA-Spoof, pooled Hindi and Tamil across train, validation and evaluation.

The benchmark evaluates frozen detectors. It never uses these clips for training.
Keep the release's source_model values, which distinguish corpora as well as generators.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from ._parquet import iter_rows, write_audio

ROW_COLUMNS = ["language", "label"]
LABELS = {"bonafide": "real", "spoof": "fake"}


def label_from_row(row: dict[str, Any]) -> str | None:
    """Select only the two benchmark languages, rejecting unexpected labels."""
    if row["language"] not in {"hi", "ta"}:
        return None
    return LABELS[row["label"]]


def row_stratum(row: dict[str, Any]) -> str:
    return row["language"]


def build_manifest(root: Path) -> pd.DataFrame:
    """Extract selected embedded audio once, retaining the release split and source row."""
    rows = []
    columns = [*ROW_COLUMNS, "split", "source_model", "speaker_or_voice", "audio"]
    for shard, number, row in iter_rows(root, "data/*/*.parquet", columns):
        label = label_from_row(row)
        if label is None:
            continue
        path = PurePosixPath(shard)
        split = path.parent.name
        if split != row["split"] or split not in {"train", "validation", "evaluation"}:
            raise ValueError("Inconsistent SEA-Spoof split")
        if not (row["audio"] or {}).get("bytes"):
            raise ValueError("Missing SEA-Spoof audio")
        key = f"{split}/{path.stem}/{number:06d}"
        rel = write_audio(root, f"wav/{key}", row["audio"])
        rows.append(
            {
                "item_id": f"sea_spoof/{key}",
                "dataset": "sea_spoof",
                "rel_path": rel,
                "modality": "audio",
                "label": label,
                "method": row["source_model"] if label == "fake" else None,
                "language": row["language"],
                "subject_id": row["speaker_or_voice"] or None,
                "split": split,
            }
        )
    return pd.DataFrame(rows)
