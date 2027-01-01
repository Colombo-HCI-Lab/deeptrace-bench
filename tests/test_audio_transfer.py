"""Frozen thresholds on invented, speaker-labelled speech."""

import numpy as np
import pandas as pd
import pytest

from scripts.audio_transfer import (
    cutoffs,
    matrix,
    partition,
    partitions,
    rates,
    resamples,
    verify_metrics,
)


def test_first_excluded_tie_and_small_samples():
    group = pd.DataFrame({"score": [0] * 94 + [1] * 5 + [2], "subject_id": None})
    cuts = cutoffs(group, np.random.default_rng(0), 20)
    np.testing.assert_array_equal(cuts[0], [1, 1])
    hits, point, *_ = rates(group, cuts, np.random.default_rng(1))
    np.testing.assert_array_equal(hits, [1, 1])
    np.testing.assert_allclose(point, [0.01, 0.01])
    tiny = group.tail(19)
    np.testing.assert_array_equal(cutoffs(tiny, np.random.default_rng(2), 1)[0], [2, 2])


def test_clusters_stay_together_and_calibration_is_refit():
    group = pd.DataFrame({"score": [0, 0, 1, 1], "subject_id": ["a", "a", "b", "b"]})
    counts = next(resamples(group, np.random.default_rng(0), 40))
    multiplicities = np.diff(counts, axis=1, prepend=0)
    np.testing.assert_array_equal(multiplicities[:, ::2], multiplicities[:, 1::2])
    cuts = cutoffs(group, np.random.default_rng(0), 40)
    assert set(cuts[:, 0]) == {0, 1}
    # Every test clip is identical. The interval can only widen through calibration.
    constant = group.assign(score=0.5)
    _, point, lo, hi = rates(constant, cuts, np.random.default_rng(1))
    assert (point == 0).all() and (lo == 0).all() and (hi == 1).all()


def test_bootstrap_matches_literal_repetition_with_unequal_speakers():
    rng = np.random.default_rng(123)
    group = pd.DataFrame(
        {"score": np.sort(rng.integers(0, 80, 230)), "subject_id": rng.integers(0, 7, 230)}
    )
    draws = 100
    cuts = cutoffs(group, np.random.default_rng(0), draws)

    def samples(seed):
        for block in resamples(group, np.random.default_rng(seed), draws):
            for weights in np.diff(block, axis=1, prepend=0):
                yield np.repeat(group.score.to_numpy(), weights)

    expected = [[x[-1 - len(x) // 100], x[-1 - len(x) // 20]] for x in samples(0)]
    np.testing.assert_array_equal(cuts[1:], expected)
    literal = [(x[:, None] > c).mean(axis=0) for x, c in zip(samples(1), cuts[1:], strict=True)]
    _, _, lo, hi = rates(group, cuts, np.random.default_rng(1))
    np.testing.assert_allclose([lo, hi], np.quantile(literal, [0.025, 0.975], axis=0))


def test_disjoint_across_languages_and_both_voice_roles():
    a = pd.DataFrame(
        dict(
            label=["real"] * 4 + ["fake"],
            split=["test"] * 3 + ["test_known", "sample"],
            subject_id=["a", "b", "c", "d", "e"],
            source_subject_id=[None] * 4 + ["a"],
        )
    )
    b = a.assign(subject_id=["f", "g", "h", "i", "b"], source_subject_id=None).set_axis(
        range(5, 10)
    )
    pairs, audit = partitions({"indicsynth_a": a, "indicsynth_b": b})
    assert list(pairs["indicsynth_a"][0].subject_id) == ["c"]
    assert list(audit.excluded_calibration_speakers) == [2, 0]
    with pytest.raises(ValueError, match="overlapping items"):
        partitions({"indicsynth_a": a.set_axis([0, 1, 2, 0, 4])})


def test_unsplit_fakes_follow_their_speaker():
    data = pd.DataFrame(dict(label=["real", "fake"] * 6, subject_id=np.repeat(list("abcdef"), 2)))
    cal, test = partition("urdu_csalt", data)
    assert cal.label.eq("real").all()
    assert len(cal) == 3 and len(test) == 6
    assert set(cal.subject_id).isdisjoint(test.subject_id)


def test_no_training_or_validation_fakes_and_no_target_retuning():
    frame = pd.DataFrame(
        dict(
            label=["real", "fake", "real", "real", "real", "fake", "fake"],
            split=["train", "validation", "validation", "validation"] + ["evaluation"] * 3,
            subject_id=None,
            score=[1, 1, 0.3, np.nan, 0.6, 0.8, np.nan],
            status=["ok"] * 3 + ["too_short", "ok", "ok", "too_short"],
        )
    )
    other = frame.copy().set_axis(range(10, 17))
    other.loc[12, "score"] = 0.7
    parts = {"sea_spoof_hi": frame, "sea_spoof_ta": other}
    pairs, _ = partitions(parts)
    runs = {("m", ev): (d, {"verdict": "clean"}) for ev, d in parts.items()}
    table = pd.DataFrame(matrix("m", runs, pairs, 20))
    assert len(table) == 8
    assert table.cal_n.eq(1).all() and table.cal_failed.eq(1).all()
    assert table.fake_n.eq(1).all() and table.fake_failed.eq(1).all()
    assert table.tp.eq(1).all() and table.fp.eq(table.source == "sea_spoof_hi").all()
    assert table.cutoff.eq(np.where(table.source == "sea_spoof_hi", 0.3, 0.7)).all()


def test_reject_mismatched_archives():
    data = pd.DataFrame(dict(item_id=["x", "y"], score=[0, 1], label=["real", "fake"], status="ok"))
    with pytest.raises(ValueError, match="invalid archived"):
        verify_metrics(data.assign(item_id="duplicate"), {})
    with pytest.raises(ValueError, match="pooled n"):
        verify_metrics(data, {"n": 3})
