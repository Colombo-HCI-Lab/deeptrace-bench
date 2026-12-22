"""Synthetic fixtures for the two access-controlled releases."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from deeptrace_bench.datasets import ffpp, sea_spoof
from deeptrace_bench.manifest import validate_manifest


def test_official_pair_in_both_directions(tmp_path, monkeypatch):
    raw = json.dumps([["015", "043"]]).encode()
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits/test.json").write_bytes(raw)
    with pytest.raises(ValueError, match="pinned"):
        ffpp.build_manifest(tmp_path)
    monkeypatch.setattr(ffpp, "TEST_SHA256", hashlib.sha256(raw).hexdigest())
    for method in ("youtube", *ffpp.METHODS):
        original = method == "youtube"
        root = "original_sequences" if original else "manipulated_sequences"
        directory = tmp_path / root / method / "c23/videos"
        directory.mkdir(parents=True)
        for stem in ("015", "043", "999") if original else ("015_043", "043_015", "999_999"):
            (directory / f"{stem}.mp4").write_bytes(b"video")
    df = ffpp.build_manifest(tmp_path)
    validate_manifest(df, "ffpp")
    assert df.label.value_counts().to_dict() == {"real": 2, "fake": 10}
    assert df.method.value_counts().to_dict() == dict.fromkeys(ffpp.METHODS, 2)
    assert set(df.subject_id) == {"015", "043"}
    assert set(df.split) == {"test"}
    (directory / "015_043.mp4").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        ffpp.build_manifest(tmp_path)


def test_sea_spoof_selected_rows(tmp_path):
    folder = tmp_path / "data/evaluation"
    folder.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "language": ["hi", "vi", "ta"],
                "label": ["bonafide", "spoof", "spoof"],
                "source_model": ["bonafide", "unused", "model_a"],
                "speaker_or_voice": ["A", "B", "C"],
                "split": ["evaluation"] * 3,
                "audio": [{"bytes": b"fLaC1"}, None, {"bytes": b"fLaC2"}],
                "__source_row": [14, 15, 16],
            }
        ),
        folder / "sample.parquet",
    )
    df = sea_spoof.build_manifest(tmp_path)
    validate_manifest(df, "sea_spoof")
    assert df.language.tolist() == ["hi", "ta"]
    assert df.label.tolist() == ["real", "fake"]
    assert df.method.isna().tolist() == [True, False]
    assert df.method.iloc[1] == "model_a"
    assert df.item_id.iloc[1].endswith("/000016")
    assert [(tmp_path / p).read_bytes() for p in df.rel_path] == [b"fLaC1", b"fLaC2"]
    assert len(list(tmp_path.rglob("*.flac"))) == 2
    assert sea_spoof.build_manifest(tmp_path).equals(df)
