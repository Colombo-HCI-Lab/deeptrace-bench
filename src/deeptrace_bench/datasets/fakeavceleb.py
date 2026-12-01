"""FakeAVCeleb v1.2 (Khalid et al., NeurIPS 2021 Datasets and Benchmarks).

Layout (the zip the authors shared on 2026-11-30, checked 2026-12-01): ``<category>/<ethnicity>/
<gender>/<id>/<name>.mp4`` with categories ``RealVideo-RealAudio`` (500 VoxCeleb2 videos, 100
per ethnicity), ``RealVideo-FakeAudio`` (500, cloned voice), ``FakeVideo-RealAudio`` (9,709)
and ``FakeVideo-FakeAudio`` (10,835); ethnicities ``African``, ``Asian (East)``, ``Asian
(South)``, ``Caucasian (American)`` and ``Caucasian (European)``; genders ``men`` and ``women``.
``meta_data.csv`` gives each video's method (faceswap, fsgan, wav2lip, faceswap-wav2lip,
fsgan-wav2lip, rtvc) and target identity. Its header is shifted: the column named ``path``
holds the file name and the unnamed last one the folder, prefixed ``FakeAVCeleb/``; 22 rows
repeat. Filenames don't encode the method reliably, so it comes from the metadata only.

``label_video`` and ``label_audio`` come from the category, ``label`` is fake when either is.
``g_ethnicity`` and ``g_gender`` come from the folders (source ``dataset``); ``south_asian`` is
the South Asian group. Fakes swap within one ethnicity and gender. ``subject_id`` is the id
folder (the source video's person), ``source_subject_id`` the target face or voice.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pandas as pd

from . import iter_files

DATASET = "fakeavceleb"
METADATA = "meta_data.csv"
# category -> (label_video, label_audio)
CATEGORIES = {
    "RealVideo-RealAudio": ("real", "real"),
    "RealVideo-FakeAudio": ("real", "fake"),
    "FakeVideo-RealAudio": ("fake", "real"),
    "FakeVideo-FakeAudio": ("fake", "fake"),
}
ETHNICITIES = {
    "African": "african",
    "Asian (East)": "east_asian",
    "Asian (South)": "south_asian",
    "Caucasian (American)": "caucasian_american",
    "Caucasian (European)": "caucasian_european",
}
GENDERS = {"men": "male", "women": "female"}
FAMILIES = {
    "faceswap": "face_swap",
    "fsgan": "face_swap",
    "wav2lip": "lip_sync",
    # swapped, then lip-synced to the cloned voice; the swap is the visual manipulation
    "faceswap-wav2lip": "face_swap",
    "fsgan-wav2lip": "face_swap",
    "rtvc": "tts",
}


def label_from_path(rel_path: str) -> str | None:
    """``real`` for RealVideo-RealAudio, ``fake`` for the other three categories."""
    path = PurePosixPath(rel_path)
    if len(path.parts) != 5 or path.suffix.lower() != ".mp4" or path.parts[0] not in CATEGORIES:
        return None
    if path.parts[1] not in ETHNICITIES or path.parts[2] not in GENDERS:
        return None
    return "real" if path.parts[0] == "RealVideo-RealAudio" else "fake"


def sample_stratum(rel_path: str) -> str:
    """Sample per category and ethnicity, so each track combination keeps every group."""
    parts = PurePosixPath(rel_path).parts
    return f"{parts[0]}/{parts[1]}" if len(parts) == 5 else "other"


def _metadata(root: Path) -> dict[str, tuple[str, str]]:
    """``rel_path`` -> (method, target id) from ``meta_data.csv``, first row of any repeat."""
    path = root / METADATA
    if not path.exists():
        return {}
    meta = pd.read_csv(path, dtype=str, keep_default_na=False)
    folder = meta.iloc[:, -1].str.split("/", n=1).str[1]  # drop the "FakeAVCeleb/" prefix
    rel = folder + "/" + meta["path"]
    out: dict[str, tuple[str, str]] = {}
    for key, method, target in zip(rel, meta["method"], meta["target1"], strict=True):
        out.setdefault(key, (method, target))
    return out


def build_manifest(root: Path) -> pd.DataFrame:
    """One row per video under ``root``, labelled per track, with ethnicity and gender."""
    meta = _metadata(root)
    rows = []
    for rel in iter_files(root):
        label = label_from_path(rel)
        if label is None:
            continue
        category, ethnicity, gender, subject, name = PurePosixPath(rel).parts
        video, audio = CATEGORIES[category]
        method, target = meta.get(rel, (None, None))
        if method == "real":
            method = None
        rows.append(
            {
                "item_id": f"{DATASET}/{category}/{subject}/{PurePosixPath(name).stem}",
                "dataset": DATASET,
                "rel_path": rel,
                "modality": "audio_video",
                "label": label,
                "label_video": video,
                "label_audio": audio,
                "method": method,
                "method_family": FAMILIES.get(method) if method else None,
                "language": "en",
                "subject_id": subject,
                "source_subject_id": target if target and target != "-" else None,
                "g_ethnicity": ETHNICITIES[ethnicity],
                "g_ethnicity_src": "dataset",
                "g_gender": GENDERS[gender],
                "g_gender_src": "dataset",
            }
        )
    return pd.DataFrame(rows)
