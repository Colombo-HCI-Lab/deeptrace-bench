"""AV-Deepfake1M (Cai et al., ACM MM 2024): short lip-sync and voice edits inside real videos.

Only the validation split is used: the test split's labels aren't released, and AVH-Align
trained on the training split's real videos. Layout, from the authors' ``val_metadata.json``
(read 2026-12-25): ``val/<speaker>/<video>/<clip>/<name>.mp4``, where the name is ``real``,
``fake_video_real_audio``, ``real_video_fake_audio`` or ``fake_video_fake_audio``. The metadata's
``modify_type`` says which track was edited and ``audio_model`` which system voiced it.

A fake differs from its real clip for a fraction of a second, so a score averaged over the whole
clip has little to go on. ``subject_id`` is the VoxCeleb2 speaker.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

import pandas as pd

DATASET = "av_deepfake1m"
METADATA = "val_metadata.json"
# modify_type -> (label_video, label_audio)
TRACKS = {
    "real": ("real", "real"),
    "visual_modified": ("fake", "real"),
    "audio_modified": ("real", "fake"),
    "both_modified": ("fake", "fake"),
}


def build_manifest(root: Path) -> pd.DataFrame:
    """One row per validation video that is present under ``root``."""
    rows = []
    for entry in json.loads((root / METADATA).read_text()):
        rel = f"val/{entry['file']}"
        if not (root / rel).is_file():
            continue
        video, audio = TRACKS[entry["modify_type"]]
        fake = "fake" in (video, audio)
        rows.append(
            {
                "item_id": f"{DATASET}/{PurePosixPath(rel).with_suffix('')}",
                "dataset": DATASET,
                "rel_path": rel,
                "modality": "audio_video",
                "label": "fake" if fake else "real",
                "label_video": video,
                "label_audio": audio,
                "method": entry["modify_type"] if fake else None,
                "method_family": ("lip_sync" if video == "fake" else "tts") if fake else None,
                "language": "en",
                "subject_id": PurePosixPath(entry["file"]).parts[0],
                "split": "val",
            }
        )
    return pd.DataFrame(rows)
