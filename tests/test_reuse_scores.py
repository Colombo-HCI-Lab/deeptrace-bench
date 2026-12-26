"""Scores move to another evalset of the same clips, and nowhere else."""

from __future__ import annotations

import importlib.util

import pandas as pd
import pytest

from deeptrace_bench.manifest import write_manifest
from deeptrace_bench.paths import REPO_ROOT, run_dir
from deeptrace_bench.runs import config_hash, load_record, start_run
from deeptrace_bench.score import read_scores

from .conftest import make_manifest

SOURCE, TARGET = "av_deepfake1m_audio_quick", "av_deepfake1m_av_quick"


@pytest.fixture
def reuse():
    path = REPO_ROOT / "scripts/reuse_scores.py"
    spec = importlib.util.spec_from_file_location("reuse_scores_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reuse


def _scored(registry, root, monkeypatch, skip=0):
    monkeypatch.setenv("DTB_ROOT", str(root))
    tracks = [("real", "real"), ("fake", "real"), ("real", "fake"), ("fake", "fake")]
    rows = [
        {
            "local": f"{v}_{a}",
            "label": "real" if (v, a) == ("real", "real") else "fake",
            "label_video": v,
            "label_audio": a,
            "modality": "audio_video",
        }
        for v, a in tracks
    ]
    manifest = make_manifest("av_deepfake1m", rows)
    write_manifest(manifest, "av_deepfake1m")
    record, directory = start_run(
        "aasist",
        SOURCE,
        "abc",
        {"w": "1"},
        {
            "model": config_hash(registry.model("aasist")),
            "evalset": config_hash(registry.evalset(SOURCE)),
            "eval": config_hash(registry.eval),
        },
    )
    scores = pd.DataFrame({"item_id": manifest["item_id"], "score": [0.1, 0.2, 0.8, 0.9]})
    scores.iloc[skip:].to_parquet(directory / "part-000of001-00000.parquet", index=False)
    return record


def test_scores_move_unchanged_and_name_their_source(registry, tmp_path, monkeypatch, reuse):
    source = _scored(registry, tmp_path, monkeypatch)
    run_id = reuse(registry, "aasist", TARGET, SOURCE)
    before, after = (read_scores(run_dir(r)).set_index("item_id") for r in (source.run_id, run_id))
    pd.testing.assert_frame_equal(before, after)
    record = load_record(run_dir(run_id) / "run.json")
    assert record.sessions[-1]["scores_from"] == source.run_id
    assert (record.evalset_id, record.weights_sha256) == (TARGET, {"w": "1"})
    with pytest.raises(ValueError, match="already has scores"):
        reuse(registry, "aasist", TARGET, SOURCE)


def test_a_clip_the_source_never_scored_is_refused(registry, tmp_path, monkeypatch, reuse):
    _scored(registry, tmp_path, monkeypatch, skip=1)
    with pytest.raises(ValueError, match="lacks 1 of 4"):
        reuse(registry, "aasist", TARGET, SOURCE)
