"""INDIFACE (Kuckreja et al., FG 2024), face swaps on videos of Indian people.

Layout (the archive's own listing at revision ``2c9d87b``, read 2026-12-24), under
``drive/MyDrive/deepfakes_dataset_10sec/``:

- ``Fold<1-5>/real/video<target>_<clip>.mp4``: 117 ten-second clips cut from 39 YouTube videos.
- ``Fold<1-5>/fake/sim_out<source>_<target>_<clip>.mp4``: 1,008 SimSwap fakes.
- ``Fold<1-5>/fake/results_ghost<source>_<target>_<clip>.mp4``: 828 Ghost fakes.

Every fake's ``<target>_<clip>`` is a real clip of the same fold, so ``subject_id`` is the target
video and ``source_subject_id`` the number of the source face. Some numbers carry a ``b``
(``24b``), kept as a video of its own. SimSwap and Ghost mostly swap onto different videos, so a
gap between the two methods is also a gap between videos.

Each real clip also comes blurred, with salt and pepper noise and with its brightness shifted
(``gaussian_blurred_``, ``sp_``, ``vb_``). No fake was altered that way, so a detector could tell
real from fake by the alteration: those 351 copies are not items. ``Fold2/real/video15_1.mp4``
is an empty file and is skipped, which leaves 116 real clips.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import pandas as pd

from . import iter_files

DATASET = "indiface"
METHODS = {"sim_out": "simswap", "results_ghost": "ghost"}
_REAL = re.compile(r"video(?P<target>\d+b?)_(?P<clip>\d+)")
_FAKE = re.compile(
    r"(?P<method>sim_out|results_ghost)(?P<source>\d+b?)_(?P<target>\d+b?)_(?P<clip>\d+)"
)


def _parse(rel_path: str) -> dict[str, str] | None:
    """The numbers in a file name, or None for anything that isn't an item."""
    path = PurePosixPath(rel_path)
    if path.suffix != ".mp4" or len(path.parts) < 3 or not path.parts[-3].startswith("Fold"):
        return None
    pattern = {"real": _REAL, "fake": _FAKE}.get(path.parts[-2])
    match = pattern.fullmatch(path.stem) if pattern else None
    return match.groupdict() if match else None


def label_from_path(rel_path: str) -> str | None:
    """The folder's label, for unaltered real clips and the two methods' fakes."""
    return PurePosixPath(rel_path).parts[-2] if _parse(rel_path) else None


def sample_stratum(rel_path: str) -> str:
    """Sample per method, so both show up."""
    return (_parse(rel_path) or {}).get("method", "real")


def build_manifest(root: Path) -> pd.DataFrame:
    """One row per playable video under ``root``."""
    rows = []
    for rel in iter_files(root):
        parsed = _parse(rel)
        if parsed is None or (root / rel).stat().st_size == 0:
            continue
        method = METHODS.get(parsed.get("method", ""))
        rows.append(
            {
                "item_id": f"{DATASET}/{PurePosixPath(rel).with_suffix('')}",
                "dataset": DATASET,
                "rel_path": rel,
                "modality": "video",
                "label": "fake" if method else "real",
                "method": method,
                "method_family": "face_swap" if method else None,
                "subject_id": parsed["target"],
                "source_subject_id": parsed.get("source"),
            }
        )
    return pd.DataFrame(rows)
