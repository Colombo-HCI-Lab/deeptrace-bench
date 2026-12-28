"""Source composition and within-source differences are distinct quantities."""

import numpy as np
import pandas as pd
import pytest

from deeptrace_bench.eval.gap_drivers import (
    adjustments,
    driver_bands,
    driver_check,
    standardized_gap,
)
from deeptrace_bench.eval.metrics import eer


def test_mix_alone_explains_a_gap():
    # Equal rates inside each family. The second group is mostly from family 2.
    cells = np.array([0, 1, 2, 3])
    raw, adjusted, removed = adjustments(
        cells, np.array([0, 0, 1, 1]), np.array([80, 20, 20, 80]), 2, True
    )
    np.testing.assert_allclose(raw, [-0.6, 0.6])
    np.testing.assert_allclose(adjusted, 0)
    np.testing.assert_allclose(removed, raw)
    with pytest.raises(ValueError, match="empty group"):
        adjustments(cells, np.ones(4), np.array([0, 20, 20, 80]), 2, True)


def test_original_tracks_only_keep_their_own_denominators():
    # One flagged original out of two in one group, none of three in the other.
    raw, adjusted, removed = adjustments(
        np.array([0, 0, 1, 2, 3]), np.array([1, 0, 0, 0, 1]), np.array([1, 1, 3, 2, 3]), 2, False
    )
    np.testing.assert_allclose(raw, [-0.25, 0.25])
    np.testing.assert_allclose(adjusted, [0.5, -0.5])
    np.testing.assert_allclose(removed, [-0.75, 0.75])


def test_standardize_to_focal_mix_and_count_unmatched_clips():
    frame = pd.DataFrame(
        {
            "family": ["c", "c", "c", "f", "f", "other"],
            "focus": [True, True, False, True, False, True],
            "flag": [True, True, False, False, True, True],
        }
    )
    count, gap = standardized_gap(frame, ["family"])
    assert count == 3
    assert gap == pytest.approx(1 / 3)


def test_adjustment_and_change_get_separate_bands():
    rows = [
        dict(evalset="e", gap=0.2, adjusted=0.1, removed=0.1, errors=np.array([[0.3, 0.1, 0.2]])),
        dict(evalset="e", gap=0.4, adjusted=0.3, removed=0.1, errors=np.array([[0.1, 0.5, 0.1]])),
    ]
    result = driver_bands(rows)
    assert result.gap_lo.tolist() == pytest.approx([-0.1, 0.1])
    assert result.adjusted_lo.tolist() == pytest.approx([-0.4, -0.2])
    assert result.removed_hi.tolist() == pytest.approx([0.3, 0.3])
    assert "errors" not in result


@pytest.mark.parametrize("hidf", [True, False])
def test_full_run_groups_and_stricter_threshold(hidf):
    rng = np.random.default_rng(30)
    rows = []
    for group in ["a", "b", "c", "d", "indian" if hidf else "south_asian"]:
        for family in "cf":
            for i in range(20):
                for label in ["real", "fake"]:
                    rows.append(
                        dict(
                            subject_id=f"{family}{group}{i}",
                            label=label,
                            score=rng.random() + 0.3 * (label == "fake"),
                            g_race=group,
                            g_ethnicity=group,
                            g_gender=str(i % 2),
                            g_age="adult",
                            label_audio="real" if family == "c" else "fake",
                            status="ok",
                        )
                    )
    items = pd.DataFrame(rows)
    items.loc[0, "status"] = "no_face"
    ok = items[items.status == "ok"]
    threshold = eer(ok.label, ok.score)[1]
    real = ok[ok.label == "real"].copy()
    real["flag"] = real.score >= threshold
    attr = "g_race" if hidf else "g_ethnicity"
    leader = real.groupby(attr).flag.mean().idxmax()
    mask = real[attr] == leader
    report = pd.DataFrame(
        [
            dict(
                run_id="r",
                model="m",
                evalset="hidf_video" if hidf else "fakeavceleb",
                threshold=threshold,
                attribute=attr,
                group=leader,
                gap=real.flag[mask].mean() - real.flag[~mask].mean(),
            )
        ]
    )
    row = driver_check(items, report, draws=12, seed=0)
    assert row["failed_real"] == 1
    assert row["fpr05"] == pytest.approx(9 / 199)
    assert row["demographic_n"] == row["combined_n"] == 40
    assert row["errors"].shape == (12, 3)
    assert row["gap"] - row["adjusted"] == pytest.approx(row["removed"])
    with pytest.raises(ValueError, match="gap mismatch"):
        driver_check(items, report.assign(gap=2), draws=1, seed=0)
