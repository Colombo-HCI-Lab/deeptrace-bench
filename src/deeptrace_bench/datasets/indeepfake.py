"""InDeepFake (Das et al., Pattern Recognition Letters 2025).

Layout (``InDeepFake.zip`` from the authors, 2026-12-02, md5 ``6b1c121f7be4f037df3af5445121bb3a``;
the private mirror keeps the same paths without the ``InDeepFake/`` prefix, checked 2026-12-03):

- ``Real/<collection>/[<age>/]<gender>/[miscellaneous/]<name>.mp4``: 407 videos.
- ``Fake/<method>/<collection>/[<age>/]<gender>/<name>.mp4``: 4,680 videos, six methods.

``collection`` is ``Proprietary`` (recorded for the dataset, people ``idNNN``) or ``Public``
(collected, people ``PR_<gender>_NNN``, foldered by age ``20-40`` or ``40-60``). The Public
numbering restarts in each age folder, so a person is the number within its age folder. Folder
case varies (``Female``, ``FEMALE``, ``female``). A fake's name joins two people's names
(``id001_F_ah_id002_F_ah``); which one is the face shown and which the source isn't
documented, so ``subject_id`` is the first and ``source_subject_id`` the second, unchecked.
FaceSwap's fakes name one person only (``id001_F_ah_converted``), so their source is null.
Proprietary real names sometimes carry a person's name, which is one reason item names never
leave the store.

Face swaps (DeepFaceLab, FaceSwap, FSGAN) change the video; whether they keep the original
audio isn't documented, so ``label_audio`` is null there. The TTS-plus-Wav2Lip methods (E2 TTS,
F5-TTS, SV2TTS) put a synthetic voice on lip-synced video, so both tracks are fake. The paper
names seven Indian languages, but no file records which, so ``language`` stays null.
``g_gender`` comes from the folders, ``g_age`` from the Public age folders (null for
Proprietary).
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import pandas as pd

from . import iter_files

DATASET = "indeepfake"
# method folder -> (method, method_family, label_audio)
METHODS: dict[str, tuple[str, str, str | None]] = {
    "DeepFaceLab": ("deepfacelab", "face_swap", None),
    "FaceSwap": ("faceswap", "face_swap", None),
    "FSGAN": ("fsgan", "face_swap", None),
    "E2TTS+Wav2LIP": ("e2tts_wav2lip", "lip_sync", "fake"),
    "F5TTS+Wav2LIP": ("f5tts_wav2lip", "lip_sync", "fake"),
    "Wav2LIP+SV2TTS": ("sv2tts_wav2lip", "lip_sync", "fake"),
}
COLLECTIONS = {"Proprietary", "Public"}
AGES = {"20-40": "20_40", "40-60": "40_60"}
GENDERS = {"female": "female", "male": "male"}
PEOPLE = re.compile(r"id\d{3}|PR_(?:fe)?male_\d{3}")


def _parse(rel_path: str) -> dict | None:
    """The labelled parts of a path, or None for anything that isn't an item."""
    path = PurePosixPath(rel_path)
    if path.suffix.lower() != ".mp4" or path.name.startswith("._"):
        return None
    parts = list(path.parts[:-1])
    if parts[:1] == ["Real"]:
        method, rest = None, parts[1:]
    elif parts[:1] == ["Fake"] and len(parts) > 1 and parts[1] in METHODS:
        method, rest = parts[1], parts[2:]
    else:
        return None
    if rest[-1:] == ["miscellaneous"] and method is None:
        rest = rest[:-1]
    if not rest or rest[0] not in COLLECTIONS:
        return None
    collection, rest = rest[0], rest[1:]
    age = None
    if collection == "Public":
        if len(rest) != 2 or rest[0] not in AGES:
            return None
        age, rest = rest[0], rest[1:]
    if len(rest) != 1 or rest[0].lower() not in GENDERS:
        return None
    return {"method": method, "collection": collection, "age": age, "gender": rest[0].lower()}


def label_from_path(rel_path: str) -> str | None:
    """``real`` under ``Real/``, ``fake`` under one of the six method folders."""
    parsed = _parse(rel_path)
    if parsed is None:
        return None
    return "real" if parsed["method"] is None else "fake"


def sample_stratum(rel_path: str) -> str:
    """Sample per method and collection, so every generator and both collections show up."""
    parsed = _parse(rel_path)
    if parsed is None:
        return "other"
    return f"{parsed['method'] or 'real'}/{parsed['collection']}"


def _people(name: str, collection: str, age: str | None) -> list[str]:
    """The people a file names, as ids unique across the dataset."""
    prefix = "prop" if collection == "Proprietary" else f"public_{AGES[age]}"
    return [f"{prefix}_{p}" for p in PEOPLE.findall(name)]


def build_manifest(root: Path) -> pd.DataFrame:
    """One row per video under ``root``, labelled per track, with gender and age group."""
    rows = []
    for rel in iter_files(root):
        parsed = _parse(rel)
        if parsed is None:
            continue
        folder = parsed["method"]
        method, family, audio = METHODS[folder] if folder else (None, None, "real")
        people = _people(PurePosixPath(rel).stem, parsed["collection"], parsed["age"])
        age = AGES.get(parsed["age"]) if parsed["age"] else None
        rows.append(
            {
                "item_id": f"{DATASET}/{PurePosixPath(rel).with_suffix('')}",
                "dataset": DATASET,
                "rel_path": rel,
                "modality": "audio_video",
                "label": "fake" if folder else "real",
                "label_video": "fake" if folder else "real",
                "label_audio": audio,
                "method": method,
                "method_family": family,
                "language": None,
                "subject_id": people[0] if people else None,
                "source_subject_id": people[1] if folder and len(people) > 1 else None,
                "g_gender": GENDERS[parsed["gender"]],
                "g_gender_src": "dataset",
                "g_age": age,
                "g_age_src": "dataset" if age else None,
            }
        )
    return pd.DataFrame(rows)
