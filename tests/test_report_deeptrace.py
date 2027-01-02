"""Exercise E7 on invented track decisions and scores, without any recordings."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from deeptrace_bench.runs import start_run
from scripts import report_deeptrace as e7


def cohort(n=40):
    rows = []
    for i in range(n):
        for kind in ("cal", "control", "case"):
            source = f"cal-{i}" if kind == "cal" else f"pair-{i}"
            rows.append(
                dict(
                    item_id=f"{kind}-{i}",
                    file_hash_sha256=f"{len(rows):064x}",
                    subject_id=f"person-{source}",
                    source_group=source,
                    split="val" if kind == "cal" else "test",
                    language="si",
                    label_audio="fake" if kind == "case" else "real",
                    label_video="real",
                    control_id=f"control-{i}" if kind == "case" else "",
                    method_family="vc" if kind == "case" else "",
                )
            )
    return pd.DataFrame(rows)


def scores(frame):
    # Genuine scores 0..39 give cutoff 37. Half the cases tie it.
    n = len(frame) // 3
    values = np.column_stack((np.arange(n), np.arange(n), 37 + np.arange(n) % 2))
    return pd.DataFrame(
        dict(item_id=frame.item_id, score=values.ravel().astype(float), status="ok")
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_group", "cal-0"),
        ("source_subject_id", "person-cal-0"),
        ("pair_id", "cal-0"),
        ("file_hash_sha256", "0" * 64),
        ("label_audio", "unsure"),
        ("control_id", "cal-0"),
        ("language", "ta"),
        ("subject_id", ""),
    ],
)
def test_cohort_rejects_unresolved_or_leaking_comparisons(field, value):
    frame = cohort(2)
    frame.loc[2, field] = value
    with pytest.raises(ValueError):
        e7.prepare(frame, "audio")


def test_track_specific_labels_and_unique_controls():
    frame = cohort(2)
    frame.loc[5, ["control_id", "method_family", "label_video"]] = ["control-0", "tts", "unsure"]
    frame = frame.drop(index=4)
    with pytest.raises(ValueError, match="unresolved"):
        e7.prepare(frame, "joint")
    frame.loc[5, "label_video"] = "real"
    data = e7.prepare(frame, "joint")
    cells = e7.report(data)["comparisons"]
    assert cells[0]["real"]["clips"] == cells[0]["reused_controls"] == 1
    assert cells[0]["fake"]["clips"] == 2
    assert len(cells) == 6 and all(c["real"]["clips"] == 1 for c in cells)
    with pytest.raises(ValueError, match="held-out"):
        e7.prepare(frame, "video")


def test_strict_cutoff_and_shared_group_bootstrap():
    frame = cohort()
    raw = scores(frame)
    data = e7.prepare(frame, "audio")
    result = e7.report(data, raw)
    assert result["calibration"]["cutoff"] == 37
    assert result["calibration"]["flagged"] == 2
    cell = result["comparisons"][0]
    assert cell["fake"]["flagged"] == 20 and cell["real"]["flagged"] == 2
    assert cell["fake"]["ci95"] == [0, 1]  # recalibration moves above and below the ties
    assert cell["real"]["valid_draws"] == 2000
    assert result == e7.report(e7.prepare(frame.iloc[::-1], "audio"), raw.iloc[::-1])
    test = data[data.split == "test"].assign(score=0)
    cal = data[data.split == "val"].assign(score=np.arange(40))
    _, weights = next(e7.bootstrap(cal, test))
    assert np.array_equal(weights[:40], weights[40:])  # both members of every pair travel together


def test_failures_and_shared_identities_reduce_support():
    frame = cohort(31)
    frame.loc[frame.subject_id == "person-pair-1", "subject_id"] = "person-pair-0"
    data = e7.prepare(frame, "audio")
    before = e7.report(data)["comparisons"][0]
    assert before["supported"] and before["fake"] == dict(clips=31, sources=31, groups=30)
    raw = scores(frame)
    raw.loc[raw.item_id == "case-2", ["score", "status"]] = [np.nan, "unreadable"]
    cell = e7.report(data, raw)["comparisons"][0]
    assert cell["fake"]["scored_groups"] == 29 and cell["fake"]["failed"] == 1
    assert not cell["supported"] and "rate" not in cell["real"] and "flagged" not in cell["fake"]
    with pytest.raises(ValueError, match="exactly"):
        e7.report(data, raw.iloc[1:])
    raw.loc[raw.score.isna(), "status"] = "ok"
    with pytest.raises(ValueError, match="inconsistent"):
        e7.report(data, raw)


def test_private_preflight_and_pinned_analysis(tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    directory = tmp_path / "e7" / "fixture"
    directory.mkdir(parents=True)
    cohort_path = directory / "cohort.parquet"
    frame = cohort()
    frame.to_parquet(cohort_path)
    record, run = start_run("model", "fixture", None, {"weights": "abc"}, {"eval": "123"})
    plan = dict(
        cohort_sha256=hashlib.sha256(cohort_path.read_bytes()).hexdigest(),
        task="audio",
        runs=[record.run_id],
    )
    (directory / "plan.json").write_text(json.dumps(plan))
    e7.analyze("fixture")
    assert "cutoff" not in (directory / "coverage.json").read_text()
    with pytest.raises(ValueError, match="outside"):
        e7.analyze("fixture", "other__fixture__00000000")
    scores(frame).to_parquet(run / "part-000.parquet")
    e7.analyze("fixture", record.run_id)
    text = (directory / f"{record.run_id}.json").read_text()
    assert json.loads(text)["calibration"]["cutoff"] == 37
    assert "case-0" not in text and "person-" not in text
    record.weights_sha256["weights"] = "changed"
    record.save(run)
    with pytest.raises(ValueError, match="inputs"):
        e7.analyze("fixture", record.run_id)
    frame.iloc[:-1].to_parquet(cohort_path)
    with pytest.raises(ValueError, match="cohort differs"):
        e7.analyze("fixture")


def test_only_scored_rows_count_and_groups_share_one_cutoff():
    frame = cohort(80)
    frame.loc[:119, "language"] = "ta"
    frame.loc[0:2, "language"] = "und"
    raw = scores(frame)
    raw.loc[raw.item_id.isin(["cal-79", "control-10", "case-60"]), ["score", "status"]] = [
        np.nan,
        "unreadable",
    ]
    summary = e7.report(e7.prepare(frame, "audio"), raw)
    assert summary["calibration"]["cutoff"] == 75
    assert summary["calibration"]["failed"] == 1
    cells = summary["comparisons"]
    assert cells[0]["fake"]["scored"] == cells[0]["real"]["scored"] == 79
    assert all(cell["filters"].get("language") != "und" for cell in cells)
    tamil = next(cell for cell in cells if cell["filters"] == {"language": "ta"})
    assert tamil["real"]["scored"] == 38 and tamil["real"]["flagged"] == 0
    assert tamil["fake"]["flagged"] == 0
    assert cells[0]["real"]["flagged"] == 4


def test_insufficient_calibration_and_duplicate_scores():
    frame = cohort(30)
    data = e7.prepare(frame, "audio")
    raw = scores(frame)
    raw.loc[0, ["score", "status"]] = [np.nan, "unreadable"]
    result = e7.report(data, raw)
    assert "cutoff" not in result["calibration"]
    assert not any(c["supported"] for c in result["comparisons"])
    with pytest.raises(ValueError, match="exactly"):
        e7.report(data, pd.concat([raw, raw.iloc[:1]]))
