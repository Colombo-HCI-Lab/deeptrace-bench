"""The status page counts only current, real runs, and flags what needs a caveat."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime

import pandas as pd
import pytest

from deeptrace_bench import status
from deeptrace_bench.eval.contamination import Check, Verdict
from deeptrace_bench.runs import config_hash
from deeptrace_bench.status import (
    collect,
    evalset_size,
    fetch_citations,
    load_catalog,
    run_flags,
    run_timing,
    scored_runs,
    settles_direction,
    write_data,
)


def _summary(model: str, evalset: str, run_id: str, auc: float, verdict: str = "clean") -> dict:
    overall = {k: 0 for k in ("n", "n_real", "n_fake", "n_failed")}
    overall.update(auc=auc, auc_lo=auc, auc_hi=auc, eer=0.1, eer_lo=0.1, eer_hi=0.1)
    return {
        "run_id": run_id,
        "model": model,
        "evalset": evalset,
        "namespace": None,
        "verdict": verdict,
        "verdict_reasons": [],
        "overall": overall,
        "unscored_items": 0,
    }


def _store_run(root, registry, run_id, started, stale=False, **kw):
    model, evalset = "aasist", "urdu_csalt"
    hashes = {
        "model": "0" * 64 if stale else config_hash(registry.model(model)),
        "evalset": config_hash(registry.evalset(evalset)),
        "eval": "whatever",
    }
    (root / "scores" / run_id).mkdir(parents=True)
    (root / "scores" / run_id / "run.json").write_text(
        json.dumps({"config_hashes": hashes, "sessions": [{"started_utc": started}]})
    )
    (root / "results" / run_id).mkdir(parents=True)
    summary = _summary(model, evalset, run_id, **kw)
    (root / "results" / run_id / "summary.json").write_text(json.dumps(summary))


def test_latest_current_run_wins(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    monkeypatch.setattr(status, "PUBLISHED_RESULTS_DIR", tmp_path / "published")
    _store_run(tmp_path, registry, "aasist__urdu_csalt__old", "2026-10-01T00:00:00", auc=0.7)
    _store_run(tmp_path, registry, "aasist__urdu_csalt__new", "2026-10-02T00:00:00", auc=0.8)
    _store_run(tmp_path, registry, "aasist__urdu_csalt__x", "2026-10-03", auc=0.9, stale=True)
    [row] = scored_runs(registry)
    assert row["run_id"] == "aasist__urdu_csalt__new"


def test_runs_hashed_before_the_subset_field_still_count(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    monkeypatch.setattr(status, "PUBLISHED_RESULTS_DIR", tmp_path / "published")
    _store_run(tmp_path, registry, "aasist__urdu_csalt__old", "2026-10-01", auc=0.7)
    before = registry.evalset("urdu_csalt").model_dump(mode="json")
    del before["subset"], before["voice_untouched"]
    record = tmp_path / "scores" / "aasist__urdu_csalt__old" / "run.json"
    data = json.loads(record.read_text())
    data["config_hashes"]["evalset"] = config_hash(before)
    record.write_text(json.dumps(data))
    [row] = scored_runs(registry)
    assert row["run_id"] == "aasist__urdu_csalt__old"


def test_runs_from_before_a_notes_edit_still_count(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    monkeypatch.setattr(status, "PUBLISHED_RESULTS_DIR", tmp_path / "published")
    now = registry.model("aasist").model_dump(mode="json")
    new_notes = {**now, "notes": "written before the run"}
    new_weights = {**now, "weights": []}
    monkeypatch.setattr(status, "_committed_model_configs", lambda _: [new_notes, new_weights])
    # The weights run is later, so it would win if a scoring change were let through.
    for run_id, started, config in [
        ("aasist__urdu_csalt__notes", "2026-10-01", new_notes),
        ("aasist__urdu_csalt__weights", "2026-10-02", new_weights),
    ]:
        _store_run(tmp_path, registry, run_id, started, auc=0.7)
        record = tmp_path / "scores" / run_id / "run.json"
        data = json.loads(record.read_text())
        data["config_hashes"]["model"] = config_hash(config)
        record.write_text(json.dumps(data))
    [row] = scored_runs(registry)
    assert row["run_id"] == "aasist__urdu_csalt__notes"


def test_runs_from_before_a_weight_moved_host_still_count(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    monkeypatch.setattr(status, "PUBLISHED_RESULTS_DIR", tmp_path / "published")
    now = registry.model("aasist").model_dump(mode="json")
    moved = {
        **now,
        "weights": [{**w, "url": f"https://example.org/{w['name']}"} for w in now["weights"]],
    }
    monkeypatch.setattr(status, "_committed_model_configs", lambda _: [moved])
    _store_run(tmp_path, registry, "aasist__urdu_csalt__moved", "2026-10-01", auc=0.7)
    record = tmp_path / "scores" / "aasist__urdu_csalt__moved" / "run.json"
    data = json.loads(record.read_text())
    data["config_hashes"]["model"] = config_hash(moved)
    record.write_text(json.dumps(data))
    [row] = scored_runs(registry)
    assert row["run_id"] == "aasist__urdu_csalt__moved"


def test_training_data_edits_keep_runs_unless_the_guard_refuses(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    monkeypatch.setattr(status, "PUBLISHED_RESULTS_DIR", tmp_path / "published")
    now = registry.model("aasist").model_dump(mode="json")
    older = {**now, "training_data": now["training_data"][:-1]}
    monkeypatch.setattr(status, "_committed_model_configs", lambda _: [older])
    _store_run(tmp_path, registry, "aasist__urdu_csalt__old", "2026-10-01", auc=0.7)
    record = tmp_path / "scores" / "aasist__urdu_csalt__old" / "run.json"
    data = json.loads(record.read_text())
    data["config_hashes"]["model"] = config_hash(older)
    record.write_text(json.dumps(data))
    [row] = scored_runs(registry)
    assert row["run_id"] == "aasist__urdu_csalt__old"
    warning = Check(verdict=Verdict.SOURCE_OVERLAP, reasons=["shared corpus"])
    monkeypatch.setattr(status, "check", lambda *_: warning)
    [row] = scored_runs(registry)
    assert row["verdict"] == "source_overlap"
    assert row["reasons"] == warning.reasons
    assert "source overlap" in row["flags"]
    refused = Check(verdict=Verdict.CONTAMINATED)
    monkeypatch.setattr(status, "check", lambda *_: refused)
    assert scored_runs(registry) == []


def test_published_runs_count_when_the_store_lacks_them(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path / "store"))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    published = tmp_path / "published"
    monkeypatch.setattr(status, "PUBLISHED_RESULTS_DIR", published)
    _store_run(tmp_path / "store", registry, "aasist__urdu_csalt__old", "2026-10-01", auc=0.7)
    run = published / "aasist__urdu_csalt__spark"
    run.mkdir(parents=True)
    summary = _summary("aasist", "urdu_csalt", run.name, auc=0.86)
    summary["compute"] = {"measured": True, "wall_s": 90.0, "windows": 12, "energy_wh": 2.5}
    summary["compute"]["env"] = {"gpu": "NVIDIA GeForce RTX 3090"}
    (run / "summary.json").write_text(json.dumps(summary))
    hashes = {
        "model": config_hash(registry.model("aasist")),
        "evalset": config_hash(registry.evalset("urdu_csalt")),
    }
    provenance = {"config_hashes": hashes, "last_started_utc": "2026-10-27T00:00:00+00:00"}
    (run / "provenance.json").write_text(json.dumps(provenance))
    [row] = scored_runs(registry)
    assert row["run_id"] == run.name and row["wall_s"] == 90.0
    assert row["compute"]["energy_wh"] == 2.5 and row["compute"]["gpu"].endswith("3090")


def test_flags(registry):
    summary = _summary("df_arena_1b", "banglafake", "x", auc=0.4, verdict="source_overlap")
    assert run_flags(summary, registry.evalset("banglafake")) == ["source overlap", "below chance"]
    clean = _summary("aasist", "mlaad_hi", "x", auc=0.9)
    assert run_flags(clean, registry.evalset("mlaad_hi")) == ["cross-corpus"]
    unchecked = _summary("gend", "hidf_video", "x", auc=0.9)
    assert run_flags(
        unchecked, registry.evalset("hidf_video"), parity_checked=False, direction_checked=False
    ) == ["no parity check", "score direction unchecked"]


def test_page_shows_no_pipeline_tests_and_marks_the_guard(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    data = collect(registry)
    assert all(e["role"] != "pipeline_test" for e in data["evalsets"])
    assert data["cells"]["aasist3|mlaad_hi"] == "guard"
    assert data["cells"]["aasist|hidf_video"] == "na"


def test_evalsets_carry_their_shortcut_probe(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    probes = {e["id"]: e["probe"] for e in collect(registry)["evalsets"]}
    assert probes["urdu_csalt"]["audible"] < probes["urdu_csalt"]["all"]
    assert probes["mlaad_hi"]["audible"] is None  # probed before the audible score existed
    assert probes["hidf_video"] is None


def test_write_data_round_trips(tmp_path):
    path = tmp_path / "status.json"
    write_data(path, {"a": "</script>", "b": [1, None]})
    assert json.loads(path.read_text()) == {"a": "</script>", "b": [1, None]}


def test_run_timing_spans_first_start_to_last_part(tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    run = tmp_path / "scores" / "r"
    run.mkdir(parents=True)
    start = datetime(2026, 10, 5, tzinfo=UTC)
    (run / "run.json").write_text(json.dumps({"sessions": [{"started_utc": start.isoformat()}]}))
    for i, windows in enumerate([[1, 2], [3]]):
        part = run / f"part-000of001-0000{i}.parquet"
        pd.DataFrame({"n_windows": windows}).to_parquet(part)
        os.utime(part, (start.timestamp() + 60 * (i + 1),) * 2)
    assert run_timing("r") == {"wall_s": 120, "windows": 6}


def test_catalog_ids_must_exist(registry, tmp_path, monkeypatch):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text("models:\n  not_a_model: {summary: x}\n")
    monkeypatch.setattr(status, "CATALOG", catalog)
    with pytest.raises(ValueError, match="not_a_model"):
        load_catalog(registry)


def test_fake_types_must_be_defined(registry, tmp_path, monkeypatch):
    model_id = next(iter(registry.models))
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        f"fake_types:\n  tts: {{label: TTS}}\nmodels:\n  {model_id}: {{catches: [tts, deepfake]}}\n"
    )
    monkeypatch.setattr(status, "CATALOG", catalog)
    with pytest.raises(ValueError, match="deepfake"):
        load_catalog(registry)


def test_citations_are_keyed_by_catalog_id(tmp_path, monkeypatch):
    found = {"title": "T", "year": 2022, "citationCount": 7}

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return [found, None]

    monkeypatch.setattr(status.requests, "post", lambda *a, **k: Response())
    monkeypatch.setattr(status, "CITATIONS", tmp_path / "citations.json")
    catalog = {"models": {"a": {"s2_id": "ARXIV:1"}}, "datasets": {"b": {"s2_id": "DOI:2"}}}
    data = fetch_citations(catalog)
    assert data["papers"] == {"ARXIV:1": {"title": "T", "year": 2022, "citations": 7}}


def test_evalset_size_is_unknown_while_one_side_is_missing(registry, monkeypatch):
    def one_sided(evalset):
        raise status.evalsets.EvalsetError(f"{evalset.id}: needs real and fake items")

    monkeypatch.setattr(status.evalsets, "load_items", one_sided)
    assert evalset_size(registry.evalset("indicsynth_bn"), []) is None


def test_a_coin_flip_on_a_reproduction_set_settles_no_direction(registry):
    celeb, hidf = registry.evalset("celeb_df_v2_test"), registry.evalset("hidf_video")
    low, high = {"overall": {"auc_lo": 0.449}}, {"overall": {"auc_lo": 0.9}}
    assert not settles_direction(celeb, low)
    assert settles_direction(celeb, high)
    assert not settles_direction(hidf, high)
