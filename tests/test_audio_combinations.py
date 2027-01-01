"""Invented scores for development selection and frozen comparisons."""

import numpy as np
import pandas as pd
import pytest

from scripts.audio_combinations import compare, cutoff, paired, partition, rules, select


def fixture():
    stages = ["train"] * 4 + ["validation"] * 3 + ["evaluation"] * 5
    index = [f"sea_spoof/{stage}/part/{i}" for i, stage in enumerate(stages)]
    y = pd.Series(
        [
            "real",
            "real",
            "fake",
            "fake",
            "real",
            "real",
            "fake",
            "real",
            "real",
            "fake",
            "fake",
            "fake",
        ],
        index=index,
    )
    scores = pd.DataFrame(
        [
            [0, 0, 0, 0],
            [0.2, 0.4, 0.2, 0.2],
            [0.1, 0.7, 0.8, 0.7],
            [0.1, 0.9, 0.1, 0.1],
            [0.2, 0.3, 0.1, 0.3],
            [0.1, 0.6, 0.2, 0.2],
            [0.9, 0.9, 0.9, 0.9],
            [0.1, 0.2, 0.1, 0.1],
            [0.1, 0.8, 0.4, 0.3],
            [0.1, 0.8, 0, 0],
            [0.1, 0.1, 0.9, 0.9],
            [np.nan, 1, 1, 1],
        ],
        index=index,
        columns=list("dabc"),
    )
    meta = pd.DataFrame(dict(label=y.iloc[7:], subject_id=None, method=["", "", "x", "y", "x"]))
    return y, scores, meta


@pytest.mark.parametrize("budget", [1, 5])
def test_selection_and_calibration_exclude_evaluation_and_validation_fakes(budget):
    y, scores, meta = fixture()
    costs = pd.Series(dict(a=1, b=2, c=3, d=4))
    groups, audit = partition(y, scores)
    ranking, summary, methods = compare(groups, meta, budget, costs, draws=20)
    assert ranking.model.tolist() == list("abcd")
    assert audit["fake_failed"] == 1 and audit["fake_n"] == 2
    assert summary.extra_infer_ms.tolist() == [0, 5, 5]
    assert summary.cal_fp.eq(0).all()
    vote = summary.set_index("rule").loc["vote"]
    assert vote.recovered == vote.newly_missed == 1
    assert methods.loc[methods.rule == "vote", "fake_failed"].sum() == 1
    # Replace every evaluation score and the ignored validation fake.
    scores.iloc[6:] = 0
    changed, _ = partition(y, scores)
    after, result, _ = compare(changed, meta, budget, costs, draws=20)
    pd.testing.assert_frame_equal(ranking, after)
    pd.testing.assert_series_equal(summary.cutoff, result.cutoff)
    assert result.tp.eq(0).all() and summary.tp.gt(0).any()
    # Changing genuine calibration scores moves cutoffs but cannot select members.
    scores.iloc[4:6] = 0.9
    changed, _ = partition(y, scores)
    after, result, _ = compare(changed, meta, budget, costs, draws=20)
    pd.testing.assert_frame_equal(ranking, after)
    assert (result.cutoff > summary.cutoff).all()


def test_normalization_median_vote_and_boundary_ties():
    real = pd.DataFrame(dict(c=[2, 6], a=[0, 2], b=[0, 4]))
    ranking = select(real, real, 5)
    assert ranking.index.tolist() == ["a", "b", "c"]
    scores = rules(pd.DataFrame(dict(a=[2, 2], b=[4, 2], c=[0, 4])), ranking)
    np.testing.assert_allclose(scores.vote, [1, 0])
    np.testing.assert_allclose(scores["mean"], [0, 1 / 3])
    tied = pd.DataFrame(dict(vote=[0] * 94 + [1] * 5 + [2]))
    for budget in (1, 5):
        assert tied.gt(cutoff(tied, budget)).vote.sum() == 1


def test_paired_draws_keep_voices_and_identical_decisions_together():
    flags = pd.DataFrame(dict(single=[True, False, True], vote=[False, True, True]))
    stats = paired(flags, pd.Series(["voice", "voice", None]), 100)
    assert stats.eq(0).all().all()


def test_refuse_unrelated_sets_and_misalignment():
    labels, scores, _ = fixture()
    with pytest.raises(ValueError, match="misaligned"):
        partition(labels, scores.iloc[::-1])
    index = labels.index.str.replace("sea_spoof", "other")
    with pytest.raises(ValueError, match="SEA-Spoof"):
        partition(labels.set_axis(index), scores.set_axis(index))
