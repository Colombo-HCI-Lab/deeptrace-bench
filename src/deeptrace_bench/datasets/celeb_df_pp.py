"""Celeb-DF++ (Li et al., 2025): Celeb-DF v2's real videos with fakes from 22 newer methods.

Layout (the authors' zip, listed 2026-12-25), under ``Celeb-DF-v3/``: ``Celeb-real/``,
``YouTube-real/``, ``Celeb-synthesis/<scenario>/<method>/`` and ``List_of_testing_videos.txt``,
one ``<label> <path>`` line per test video (1 real, 0 fake): 178 real videos, the same as Celeb-DF
v2's test list, and 5,240 fakes. Celeb-DF v2's own 340 test fakes are among them, as the method
``Celeb-DF-v2``. Only listed videos become items, so nothing else needs unpacking.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pandas as pd

DATASET = "celeb_df_pp"
FOLDER = "Celeb-DF-v3"
TEST_LIST = f"{FOLDER}/List_of_testing_videos.txt"
LABELS = {"1": "real", "0": "fake"}
FAMILIES = {
    "FaceSwap": "face_swap",
    "FaceReenact": "reenactment",
    "TalkingFace": "talking_head",
}


def build_manifest(root: Path) -> pd.DataFrame:
    """One row per video of the official test list that is present under ``root``."""
    rows = []
    for line in (root / TEST_LIST).read_text().splitlines():
        if not line.strip():
            continue
        flag, listed = line.split(maxsplit=1)
        rel = f"{FOLDER}/{listed.strip()}"
        if not (root / rel).is_file():
            continue
        parts = PurePosixPath(listed.strip()).parts
        fake = LABELS[flag] == "fake"
        rows.append(
            {
                "item_id": f"{DATASET}/{PurePosixPath(listed.strip()).with_suffix('')}",
                "dataset": DATASET,
                "rel_path": rel,
                "modality": "video",
                "label": LABELS[flag],
                "method": parts[2] if fake else None,
                "method_family": FAMILIES[parts[1]] if fake else None,
                "split": "test",
            }
        )
    return pd.DataFrame(rows)
