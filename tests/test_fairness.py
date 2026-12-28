"""False alarms are measured on scored real clips at one threshold per run."""

import json

import numpy as np
import pandas as pd
import pytest

from deeptrace_bench.eval.fairness import published_gaps
from deeptrace_bench.eval.metrics import group_gap, per_group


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
    assert group_gap(table, min_n=3) == [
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
