"""Score-only checks using invented clips and controlled window sequences."""

import numpy as np
import pandas as pd
import pytest

from scripts.wild_audio import align, mixtures, pool, positives


def test_pooling_short_and_long():
    assert pool(np.array([0.25])) == dict(mean=0.25, max=0.25, top2=0.25)
    peaks = pool(np.array([[1, 0, 0, 0], [0, 0.5, 0.5, 0]]))
    np.testing.assert_allclose(peaks["mean"], [0.25, 0.25])
    np.testing.assert_allclose(peaks["max"], [1, 0.5])
    np.testing.assert_allclose(peaks["top2"], [0.5, 0.5])
    with pytest.raises(ValueError):
        pool(np.array([0.5, np.nan]))


def test_tied_genuine_scores_never_breach_budget():
    genuine = np.array([0.1] * 18 + [0.9] * 2)
    assert positives(genuine, np.array([0.9, 1.0])).tolist() == [False, True]
    assert positives(np.arange(20), np.arange(20)).sum() == 1
    assert positives(np.arange(19), np.arange(19)).sum() == 0


def test_replacements_are_within_speaker_and_single_window():
    data = pd.DataFrame(
        [
            (f"s{speaker}", label, 1 + i // 16, 100 * speaker + 20 * j + i)
            for speaker in [0, 1]
            for j, label in enumerate(["real", "fake"])
            for i in range(24)
        ],
        columns=["subject_id", "label", "n_windows", "score"],
    )
    real, fake, speakers = mixtures(data, 42)
    assert speakers == 2
    assert len(np.unique(real)) == len(np.unique(fake)) == 32
    assert (real // 100 == fake // 100).all()
    assert (real % 100 < 16).all() and (fake % 100 < 36).all()
    np.testing.assert_array_equal(real, mixtures(data.iloc[::-1], 42)[0])


def test_scores_must_match_every_manifest_row():
    scores = pd.DataFrame(dict(item_id=["a", "b"], label=["fake", "real"]))
    items = scores.set_index("item_id")
    for wrong in [scores.iloc[:1], scores.iloc[[1, 1]], scores.assign(label="real")]:
        with pytest.raises(ValueError):
            align(items, wrong)


def test_chunk_supports_shared_loader_indexing():
    from scripts.wild_windows import process_chunk

    frame = pd.DataFrame([dict(item_id="example", dataset="test", rel_path="fixture.wav")])
    rows = process_chunk(frame, lambda row: dict(path=row["dataset"] + "/" + row["rel_path"]))
    assert rows == [{"item_id": "example", "path": "test/fixture.wav"}]
