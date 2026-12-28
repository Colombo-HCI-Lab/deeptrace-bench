"""False alarms are measured on scored real clips at one threshold per run."""

import json

import numpy as np
import pandas as pd
import pytest

from deeptrace_bench.eval.fairness import bootstrap_gaps, published_gaps, simultaneous_bands
from deeptrace_bench.eval.metrics import eer, group_gap, per_group


def test_gap_uses_pooled_scored_counts_and_excludes_missing_and_small_groups():
    rows = []
    for group, real, fp, failed in [
        ("a", 4, 2, 0),
        ("b", 3, 1, 1),
        ("c", 7, 0, 0),
        ("d", 2, 2, 1),  # enough before preprocessing only
        (None, 8, 8, 0),
    ]:
        rows.extend((group, "real", 0.5 if i < fp else 0.1, "ok") for i in range(real))
        rows.extend((group, "real", np.nan, "no_face") for _ in range(failed))
        rows.extend((group, "fake", 0.9, "ok") for _ in range(3))
    df = pd.DataFrame(rows, columns=["g_age", "label", "score", "status"])
    table = per_group(df, "g_age", threshold=0.5, min_n=3, n_boot=2)
    (result,) = group_gap(table, min_n=3)
    assert result.pop("fixed_lo") < 0
    assert 0.4 < result.pop("fixed_hi") <= 1
    assert [result] == [
        {
            "group": "a",
            "eligible_groups": 3,
            "false_positives": 2,
            "n_real_scored": 4,
            "rest_false_positives": 1,
            "rest_real_scored": 10,
            "fpr": 0.5,
            "rest_fpr": 0.1,
            "gap": 0.4,
        }
    ]
    assert group_gap(table[table.group.isin(["a", "<null>"])], min_n=3) == []
    assert group_gap(table, min_n=4) == []  # too few scored fakes
    table.loc[table.group == "a", "threshold"] = 0.7
    with pytest.raises(ValueError, match="threshold"):
        group_gap(table, min_n=3)


def test_tied_leaders_each_have_their_own_complement():
    table = pd.DataFrame(
        {
            "group": ["x", "y", "z"],
            "n": [100, 150, 100],
            "n_failed": 0,
            "n_real_scored": [50, 100, 50],
            "false_positives": [25, 50, 0],
            "threshold": 0.4,
            "small": False,
        }
    )
    x, y = group_gap(table)
    assert (x["group"], y["group"]) == ("x", "y")
    assert x["gap"] == pytest.approx(0.5 - 50 / 150)
    assert y["gap"] == 0.25


def test_legacy_counts_require_a_unique_solution_and_exclude_subjects(tmp_path):
    run = dict(run_id="example", model="m", evalset="e", pairing="same_corpus", verdict="clean")
    directory = tmp_path / run["run_id"]
    directory.mkdir()
    # Group x has no errors. Only the overall FPR tells which class lost a clip.
    table = pd.DataFrame(
        {
            "group": ["x", "y"],
            "n": 100,
            "n_real": 50,
            "n_fake": 50,
            "n_failed": [1, 0],
            "fpr": [0.0, 0.2],
            "fnr": 0.0,
            "acc": [1.0, 0.9],
            "threshold": 0.5,
            "small": False,
        }
    )
    table.to_csv(directory / "by_g_gender.csv", index=False)
    table.to_csv(directory / "by_subject_id.csv", index=False)
    overall = dict(
        n_real=100, n_fake=100, n_failed=1, fpr=10 / 99, fnr=0.0, acc=189 / 199, threshold=0.5
    )
    summary = directory / "summary.json"
    summary.write_text(json.dumps({"overall": overall}))
    report = published_gaps([run], tmp_path, min_n=30)
    assert report.attribute.tolist() == ["g_gender"]
    assert report.rest_real_scored.tolist() == [49]
    assert report.gap.tolist() == [0.2]
    table.assign(n_real_scored=[49, 50], false_positives=[0, 10]).to_csv(
        directory / "by_g_gender.csv", index=False
    )
    pd.testing.assert_frame_equal(report, published_gaps([run], tmp_path, min_n=30))
    table.assign(fpr=0.0, acc=1.0).to_csv(directory / "by_g_gender.csv", index=False)
    summary.write_text(json.dumps({"overall": dict(overall, fpr=0.0, acc=1.0)}))
    with pytest.raises(ValueError, match="cannot recover"):
        published_gaps([run], tmp_path, min_n=30)


def test_fixed_limits_at_boundaries_include_bonferroni_correction():
    table = pd.DataFrame(
        {
            "group": ["x", "y"],
            "n": 100,
            "n_failed": 0,
            "n_real_scored": 50,
            "false_positives": [50, 0],
            "threshold": 0.4,
            "small": False,
        }
    )
    (gap,) = group_gap(table)
    # For all successes, P(X=n)=p**n. Split alpha between two tails and two groups.
    assert gap["fixed_lo"] == pytest.approx(2 * (0.05 / 4) ** (1 / 50) - 1)
    assert gap["fixed_hi"] == 1
    for gap in group_gap(table.assign(false_positives=0)):
        assert gap["fixed_lo"] < 0 < gap["fixed_hi"]


def test_paired_bootstrap_matches_resampling_whole_sources():
    n = 60
    rng = np.random.default_rng(33)
    group = np.repeat(["a", "b", "c"], n // 3)
    items = pd.DataFrame(
        {
            "subject_id": np.repeat(np.arange(n), 3),
            "g_race": np.repeat(group, 3),
            "label": ["real", "real", "fake"] * n,
            "score": rng.random(n * 3) + np.tile([0, 0, 0.25], n),
            "status": "ok",
        }
    )

    def measure(df):
        cut = eer(df.label, df.score)[1]
        real = df[df.label == "real"]
        flags = real.score >= cut
        return cut, np.array(
            [flags[real.g_race == g].mean() - flags[real.g_race != g].mean() for g in "abc"]
        )

    threshold, observed = measure(items)
    leader = int(observed.argmax())
    report = pd.DataFrame(
        [
            dict(
                model="m",
                run_id="r",
                evalset="e",
                attribute="g_race",
                eligible_groups=3,
                threshold=threshold,
                group="abc"[leader],
                gap=observed[leader],
            )
        ]
    )
    (row,) = bootstrap_gaps(items, report, draws=30, seed=7)
    rng = np.random.default_rng(7)
    expected = []
    for _ in range(30):
        bases = rng.integers(n, size=n)
        sample = items.iloc[(bases[:, None] * 3 + np.arange(3)).ravel()]
        _, deviations = measure(sample)
        expected.append(max(abs(deviations - observed)))
    np.testing.assert_allclose(row["errors"], expected)
    assert row["sources"] == n
    with pytest.raises(ValueError, match="threshold"):
        bootstrap_gaps(items, report.assign(threshold=2), draws=1, seed=7)


def test_joint_band_uses_aligned_maxima_within_one_attribute_only():
    rows = [
        dict(
            run_id="one",
            evalset="e",
            attribute="age",
            gap=0.1,
            errors=np.array([0.2] * 4 + [0.0] * 96),
        ),
        dict(
            run_id="two",
            evalset="e",
            attribute="age",
            gap=0.3,
            errors=np.array([0.0] * 96 + [0.2] * 4),
        ),
        dict(run_id="one", evalset="e", attribute="gender", gap=0.5, errors=np.full(100, 0.6)),
    ]
    table = simultaneous_bands(rows)
    assert "errors" not in table
    assert table.detectors.tolist() == [2, 2, 1]
    assert table.joint_lo.tolist() == pytest.approx([-0.1, 0.1, -0.1])
    assert table.joint_hi.tolist() == pytest.approx([0.3, 0.5, 1.0])
