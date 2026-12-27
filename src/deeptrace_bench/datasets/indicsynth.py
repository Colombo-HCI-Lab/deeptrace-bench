"""IndicSynth (Sharma et al., ACL 2025), synthetic speech in 12 Indian languages.

Layout (checked on Hugging Face at revision ``c0a1038``, 2026-10-05):
``<Language>/train-NNNNN-of-MMMMM.parquet`` per language (``Hindi``: 107 shards, 205,938
rows, 56 GB), rows of 100 per row group, the WAV bytes embedded in an ``audio`` struct.
Columns: ``Generative Model`` (``xtts_v2``, ``vits``: TTS; ``freevc24``: voice conversion),
``Target Speaker ID`` (int), ``Source Speaker_ID`` (float, null for TTS), ``Gender`` (Male or
Female), ``Source Reference Audio``, ``Target Reference Audio`` and ``TTS Transcript``. Shards
are sorted by generator, so a small sample covers whichever generators its shards hold.

Every row is fake, generated from IndicSUPERB (Kathbath) speakers: the reference file names
follow Kathbath's ``<utterance>-<speaker>-<m|f>`` scheme, so ``subject_id`` is the target
speaker id and ``source_subject_id`` the source speaker of a voice conversion, both as
Kathbath numbers. ``g_gender`` from ``Gender`` (source ``dataset``). A sampled row's audio is
written out once to ``<Language>/wav/<shard>-<row>.wav``, the rest only named there, since the
whole set would double its size on disk; ``item_id`` is ``indicsynth/<Language>/<shard>/<row>``.

The fakes outnumber their real side about 40 to 1 (Hindi: 205,938 rows against IndicSUPERB's
5,059 test clips), so scoring every row costs a day per large model and adds nothing to AUC or
EER. The builder draws a seeded sample of ``SAMPLE_PER_GENERATOR`` rows per language and
generator and marks it ``split`` "sample" (the rest keep the Hub's "train"); evalsets filter on
it, as DF-Platter's does.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from ._parquet import iter_rows, write_audio

DATASET = "indicsynth"
ROW_COLUMNS = ["Generative Model"]
_LANGUAGES = {
    "Hindi": "hi",
    "Bengali": "bn",
    "Urdu": "ur",
    "Tamil": "ta",
    "Marathi": "mr",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Gujarati": "gu",
    "Punjabi": "pa",
    "Telugu": "te",
    "Odia": "or",
    "Sanskrit": "sa",
}
_FAMILIES = {"xtts_v2": "tts", "vits": "tts", "freevc24": "vc"}
_COLUMNS = ["Generative Model", "Target Speaker ID", "Source Speaker_ID", "Gender"]
SAMPLE_PER_GENERATOR = 5000
SAMPLE_SEED = 0


def label_from_row(row: dict[str, Any]) -> str | None:
    """Every IndicSynth row is fake."""
    return "fake" if row.get("Generative Model") else None


def row_stratum(row: dict[str, Any]) -> str:
    """Sample per generator where the sampled shards hold more than one."""
    return str(row.get("Generative Model"))


def _speaker(value: Any) -> str | None:
    if value is None or value != value:  # None or NaN
        return None
    return str(int(value))


def build_manifest(root: Path) -> pd.DataFrame:
    """One row per parquet row under ``root``, the sampled ones' audio written out as WAV files."""
    rows = []
    for shard, number, row in iter_rows(root, "*/*.parquet", _COLUMNS):
        folder = PurePosixPath(shard).parts[0]
        method = row["Generative Model"]
        gender = (row.get("Gender") or "").lower() or None
        rows.append(
            {
                "item_id": f"{DATASET}/{folder}/{PurePosixPath(shard).stem}/{number}",
                "dataset": DATASET,
                "modality": "audio",
                "label": "fake",
                "method": method,
                "method_family": _FAMILIES.get(method),
                "language": _LANGUAGES.get(folder),
                "subject_id": _speaker(row.get("Target Speaker ID")),
                "source_subject_id": _speaker(row.get("Source Speaker_ID")),
                "g_gender": gender,
                "g_gender_src": "dataset" if gender else None,
                "split": "train",
            }
        )
    df = mark_sample(pd.DataFrame(rows))
    if df.empty:
        return df
    paths = []
    audio = iter_rows(root, "*/*.parquet", ["audio"])
    for (shard, number, row), split in zip(audio, df["split"], strict=True):
        stem = f"{PurePosixPath(shard).parts[0]}/wav/{PurePosixPath(shard).stem}-{number:06d}"
        paths.append(write_audio(root, stem, row["audio"], write=split == "sample"))
    df["rel_path"] = paths
    return df


def mark_sample(df: pd.DataFrame, per_generator: int = SAMPLE_PER_GENERATOR) -> pd.DataFrame:
    """Mark a seeded sample of rows per language and generator with ``split`` "sample"."""
    if df.empty:
        return df
    ordered = df.sort_values("item_id")
    picked = ordered.groupby(["language", "method"], dropna=False, group_keys=False).apply(
        lambda g: g.sample(n=min(per_generator, len(g)), random_state=SAMPLE_SEED)
    )
    df = df.copy()
    df.loc[picked.index, "split"] = "sample"
    return df
