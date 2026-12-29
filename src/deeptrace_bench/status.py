"""The status page's data: which models were scored on which evalsets, and how far each got.

Reads aggregates only: the configs, parity summaries in ``results/parity/``, shortcut probes in
``results/shortcut/``, compute profiles
in ``results/profile/``, citation counts in ``results/citations.json``, the plain-language
catalog in ``docs/src/reference/catalog.yaml``, and the run summaries, score files (for
timing) and manifests (for evalset sizes). Runs come from the store and from the repo's
published ``results/<run_id>/`` (summary plus ``provenance.json``), so a machine whose store
lacks a round, such as one scored on SPARK, still shows it. Smoke runs and pipeline tests
never count, by the same rule as ``--publish``. A run counts only while its model and evalset
configs are unchanged, and the latest such run wins when a pair has several.
"""

from __future__ import annotations

import functools
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml
from pydantic import ValidationError

from . import evalset as evalsets
from .eval.contamination import Verdict, check
from .eval.publish import publish_refusal
from .paths import PUBLISHED_RESULTS_DIR, REPO_ROOT, run_dir, store_root
from .reference import held_languages, how_to_get, model_input, recorded_features
from .registry import EvalsetConfig, ModelConfig, Registry, accepts
from .runs import config_hash

CATALOG = REPO_ROOT / "docs" / "src" / "reference" / "catalog.yaml"
CITATIONS = PUBLISHED_RESULTS_DIR / "citations.json"
S2_BATCH = "https://api.semanticscholar.org/graph/v1/paper/batch"

_METRICS = ("n", "n_real", "n_fake", "n_failed")
_METRICS += ("auc", "auc_lo", "auc_hi", "eer", "eer_lo", "eer_hi")
# Added 2026-10-27; older summaries lack them and show null.
_METRICS += ("acc", "bal_acc", "ap", "tpr_at_fpr01", "tpr_at_fpr05")
_COMPUTE = ("items_per_s", "windows_per_s", "realtime_factor", "cuda_max_allocated_gb")
_COMPUTE += ("gpu_util_mean", "energy_wh", "energy_wh_per_1k_items")


def settles_direction(evalset: EvalsetConfig, summary: dict[str, Any]) -> bool:
    """Whether a run shows the model's score isn't inverted: a coin-flip AUC of 0.501 doesn't."""
    return evalset.role == "reproduction" and summary["overall"]["auc_lo"] > 0.5


def run_flags(
    summary: dict[str, Any],
    evalset: EvalsetConfig,
    *,
    parity_checked: bool = True,
    direction_checked: bool = True,
) -> list[str]:
    """What a reader must know before quoting a run's numbers, worst first.

    ``parity_checked``: the model's adapter has passed its parity check against upstream.
    ``direction_checked``: the model has scored above chance on a reproduction evalset, so its
    score can't be silently inverted.
    """
    flags = []
    if summary["verdict"] != "clean":
        flags.append(summary["verdict"].replace("_", " "))
    if evalset.pairing == "cross_corpus":
        flags.append("cross-corpus")
    if not parity_checked:
        flags.append("no parity check")
    if not direction_checked:
        flags.append("score direction unchecked")
    # Below chance on a reproduction set means a flipped score; elsewhere it is a finding.
    if summary["overall"]["auc"] < 0.5:
        flags.append("below chance")
    if summary.get("unscored_items"):
        flags.append(f"{summary['unscored_items']} unscored")
    return flags


# Evalset fields added after runs were hashed. Left unset they change nothing a run measured, so a
# run from before the field existed still counts (``subset`` arrived on 2026-10-27).
_ADDED_EVALSET_FIELDS = ("subset",)


def _evalset_hashes(evalset: EvalsetConfig) -> set[str]:
    now = evalset.model_dump(mode="json")
    # who may score the set, not what is in it (added 2026-12-26)
    data = {k: v for k, v in now.items() if k != "voice_untouched"}
    older = {k: v for k, v in data.items() if not (k in _ADDED_EVALSET_FIELDS and v is None)}
    return {config_hash(now), config_hash(data), config_hash(older)}


# Model fields that describe a detector without changing what its runs measure. An edit to one of
# them keeps earlier runs current (the notes rewritten on 2026-10-19 had dropped ten of them).
_DESCRIPTIVE_MODEL_FIELDS = ("name", "status", "wave", "licence", "paper", "notes")


@functools.cache
def _committed_model_configs(model_id: str) -> list[dict[str, Any]]:
    """Every committed version of the model's config, newest first; none without git history."""
    path = f"configs/models/{model_id}.yaml"

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args], check=True, capture_output=True, text=True
        ).stdout

    try:
        commits = git("log", "--format=%H", "--", path).split()
    except (OSError, subprocess.CalledProcessError):
        return []
    versions = []
    for commit in commits:
        try:
            versions.append(yaml.safe_load(git("show", f"{commit}:{path}")))
        except subprocess.CalledProcessError:
            continue  # the commit that deleted or renamed it
    return versions


def _model_hashes(model: ModelConfig) -> set[str]:
    """Today's hash, and that of every committed version differing only in descriptive fields."""
    now = model.model_dump(mode="json")

    def measured(config: dict[str, Any]) -> dict[str, Any]:
        kept = {k: v for k, v in config.items() if k not in _DESCRIPTIVE_MODEL_FIELDS}
        # weights.lock.yaml pins each file's sha256 regardless of where it was fetched
        kept["weights"] = [w["name"] for w in config.get("weights") or []]
        # training data changes the guard's verdict, not the scores; scored_runs drops refused pairs
        kept.pop("training_data", None)
        return kept

    hashes = {config_hash(now)}
    for raw in _committed_model_configs(model.id):
        try:
            older = ModelConfig.model_validate(raw).model_dump(mode="json")
        except ValidationError:
            continue  # written for an older schema
        if measured(older) == measured(now):
            hashes.add(config_hash(older))
    return hashes


def is_current(record: dict[str, Any], model: ModelConfig, evalset: EvalsetConfig) -> bool:
    """Whether a run's model and evalset configs still measure what they did when it ran."""
    hashes = record["config_hashes"]
    model_ok = hashes["model"] == config_hash(model) or hashes["model"] in _model_hashes(model)
    return model_ok and hashes["evalset"] in _evalset_hashes(evalset)


def _run_sources() -> dict[str, tuple[dict[str, Any], dict[str, Any], bool]]:
    """Every run's ``(summary, inputs, in_store)``, from the store first, then published.

    ``inputs`` carries ``config_hashes`` and ``started``: from the store's ``run.json``, or
    from a published run's ``provenance.json``.
    """
    found: dict[str, tuple[dict[str, Any], dict[str, Any], bool]] = {}
    for path in sorted((store_root() / "results").glob("*/summary.json")):
        summary = json.loads(path.read_text())
        record_path = run_dir(summary["run_id"]) / "run.json"
        if not record_path.exists():
            continue
        record = json.loads(record_path.read_text())
        inputs = {
            "config_hashes": record["config_hashes"],
            "started": record["sessions"][-1]["started_utc"],
        }
        found[summary["run_id"]] = (summary, inputs, True)
    for path in sorted(PUBLISHED_RESULTS_DIR.glob("*/summary.json")):
        provenance = _json(path.parent / "provenance.json")
        summary = json.loads(path.read_text())
        if summary["run_id"] in found or provenance is None:
            continue
        inputs = {
            "config_hashes": provenance["config_hashes"],
            "started": provenance["last_started_utc"],
        }
        found[summary["run_id"]] = (summary, inputs, False)
    return found


def scored_runs(registry: Registry) -> list[dict[str, Any]]:
    """The latest countable run per (model, evalset) pair, as page rows."""
    best: dict[tuple[str, str], tuple[str, dict[str, Any], bool]] = {}
    for summary, inputs, in_store in _run_sources().values():
        model = registry.models.get(summary["model"])
        evalset = registry.evalsets.get(summary["evalset"])
        if model is None or evalset is None:
            continue
        if publish_refusal(evalset, summary["namespace"]):
            continue
        if not is_current(inputs, model, evalset):
            continue
        current = check(model, evalset, registry)
        if current.verdict == Verdict.CONTAMINATED:
            continue  # the guard refuses the pair now, say after a training set came to light
        if current.verdict == Verdict.SOURCE_OVERLAP and summary["verdict"] == "clean":
            # New lineage can also turn an archived clean run into a warning.
            summary = {
                **summary,
                "verdict": current.verdict.label,
                "verdict_reasons": current.reasons,
            }
        key = (model.id, evalset.id)
        if key not in best or inputs["started"] > best[key][0]:
            best[key] = (inputs["started"], summary, in_store)
    directed = {
        model_id
        for (model_id, evalset_id), (_, summary, _) in best.items()
        if settles_direction(registry.evalset(evalset_id), summary)
    }
    rows = []
    for (model_id, evalset_id), (_, summary, in_store) in sorted(best.items()):
        evalset = registry.evalset(evalset_id)
        parity = _json(PUBLISHED_RESULTS_DIR / "parity" / f"{model_id}.json")
        rows.append(
            {
                "model": model_id,
                "evalset": evalset_id,
                "run_id": summary["run_id"],
                "pairing": evalset.pairing,
                **{k: summary["overall"].get(k) for k in _METRICS},
                "verdict": summary["verdict"],
                "reasons": summary["verdict_reasons"] if summary["verdict"] != "clean" else [],
                "flags": run_flags(
                    summary,
                    evalset,
                    parity_checked=bool(parity and parity["passed"]),
                    direction_checked=model_id in directed,
                ),
                **(run_timing(summary["run_id"]) if in_store else published_timing(summary)),
                "compute": measured_compute(summary),
            }
        )
    return rows


def run_timing(run_id: str) -> dict[str, Any]:
    """Wall time from the first session's start to the last score part, and inputs scored.

    Includes reading the data and preprocessing, so it measures the whole run, not the model.
    """
    directory = run_dir(run_id)
    parts = list(directory.glob("*.parquet"))
    if not parts:
        return {"wall_s": None, "windows": None}
    record = json.loads((directory / "run.json").read_text())
    start = min(datetime.fromisoformat(s["started_utc"]).timestamp() for s in record["sessions"])
    end = max(p.stat().st_mtime for p in parts)
    windows = sum(int(pd.read_parquet(p, columns=["n_windows"])["n_windows"].sum()) for p in parts)
    return {"wall_s": round(end - start), "windows": windows}


def published_timing(summary: dict[str, Any]) -> dict[str, Any]:
    """``run_timing``'s fields for a run known only from its published summary."""
    compute = summary.get("compute") or {}
    return {"wall_s": compute.get("wall_s"), "windows": compute.get("windows")}


def measured_compute(summary: dict[str, Any]) -> dict[str, Any] | None:
    """What scoring measured on the machine that ran it, or None for runs before telemetry."""
    compute = summary.get("compute")
    if not compute or not compute.get("measured"):
        return None
    env = compute.get("env") or {}
    return {**{k: compute.get(k) for k in _COMPUTE}, "gpu": env.get("gpu")}


def evalset_size(evalset: EvalsetConfig, runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Items, and 4 s windows if a run has counted them, or None until the evalset can load.

    It can't before its manifests exist, nor while a dataset is fetched only in part (one
    language of several, so one side of an evalset is missing). Every audio model cuts the same
    windows, so any run's count holds for all of them.
    """
    try:
        size: dict[str, Any] = {"items": len(evalsets.load_items(evalset))}
    except (FileNotFoundError, evalsets.EvalsetError):
        return None
    windows = [r["windows"] for r in runs if r["evalset"] == evalset.id and r["windows"]]
    if windows:
        size["windows"] = windows[0]
    return size


def shortcut_probe(evalset_id: str) -> dict[str, float | None] | None:
    """The published probe's AUCs: ``all`` its features, and the ``audible`` ones if it ran."""
    probe = _json(PUBLISHED_RESULTS_DIR / "shortcut" / f"{evalset_id}.json")
    return probe and {"all": probe["probe_auc"], "audible": probe.get("audible_auc")}


def load_catalog(registry: Registry) -> dict[str, dict[str, Any]]:
    """The hand-written catalog: plain summaries, short venues and paper ids, checked by id."""
    catalog = yaml.safe_load(CATALOG.read_text()) if CATALOG.exists() else {}
    for kind, known in (("models", registry.models), ("datasets", registry.datasets)):
        unknown = set(catalog.get(kind) or {}) - set(known)
        if unknown:
            raise ValueError(f"{CATALOG.name}: unknown {kind} {sorted(unknown)}")
    kinds = set(catalog.get("fake_types") or {})
    for kind, field in (("models", "catches"), ("datasets", "fakes")):
        for entry_id, entry in (catalog.get(kind) or {}).items():
            unknown = set(entry.get(field) or []) - kinds
            if unknown:
                kinds_list = sorted(unknown)
                raise ValueError(f"{CATALOG.name}: {entry_id}: unknown fake types {kinds_list}")
    for model_id, entry in (catalog.get("models") or {}).items():
        for row in entry.get("published") or []:
            if row.get("evalset") and row["evalset"] not in registry.evalsets:
                raise ValueError(f"{CATALOG.name}: {model_id}: unknown evalset {row['evalset']}")
    return catalog


def fetch_citations(catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Look up every catalog paper on Semantic Scholar and write ``results/citations.json``."""
    ids = sorted(
        {
            e["s2_id"]
            for kind in ("models", "datasets")
            for e in (catalog.get(kind) or {}).values()
            if e.get("s2_id")
        }
    )
    # Without an API key requests share one rate-limited pool, so 429s are routine; back off.
    for attempt in range(8):
        response = requests.post(
            S2_BATCH,
            params={"fields": "title,year,citationCount"},
            json={"ids": ids},
            timeout=60,
        )
        if response.status_code != 429:
            break
        time.sleep(2 + 2**attempt)
    response.raise_for_status()
    papers = {
        s2_id: {"title": p["title"], "year": p["year"], "citations": p["citationCount"]}
        for s2_id, p in zip(ids, response.json(), strict=True)
        if p
    }
    data = {"source": "Semantic Scholar", "checked": datetime.now(UTC).date().isoformat()}
    data["papers"] = papers
    CITATIONS.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return data


def paper_url(s2_id: str) -> str:
    """The paper itself where possible (arXiv, DOI), else its Semantic Scholar page."""
    kind, _, value = s2_id.partition(":")
    if kind == "ARXIV":
        return f"https://arxiv.org/abs/{value}"
    if kind == "DOI":
        return f"https://doi.org/{value}"
    return f"https://www.semanticscholar.org/paper/{s2_id}"


def _paper(entry: dict[str, Any], citations: dict[str, Any]) -> dict[str, Any] | None:
    s2_id = entry.get("s2_id")
    if not s2_id:
        return None
    found = citations.get("papers", {}).get(s2_id, {})
    return {
        "title": found.get("title") or entry.get("paper_title"),
        "year": found.get("year"),
        "citations": found.get("citations"),
        "venue": entry.get("venue"),
        "url": paper_url(s2_id),
    }


def _display_names(models: list[ModelConfig]) -> dict[str, str]:
    """Names without their parenthetical, unless that would make two models look the same."""
    base = {m.id: m.name.split(" (")[0] for m in models}
    taken = list(base.values())
    return {m.id: base[m.id] if taken.count(base[m.id]) == 1 else m.name for m in models}


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def _source_name(source: str, registry: Registry) -> str:
    entry = registry.datasets.get(source) or registry.corpora.get(source)
    return entry.name.split(" (")[0] if entry else source


def collect(registry: Registry) -> dict[str, Any]:
    """Everything the page shows, as one JSON-ready dict."""
    models = [m for m in registry.models.values() if m.status != "test"]
    evalset_list = [e for e in registry.evalsets.values() if e.role != "pipeline_test"]
    names = _display_names(models)
    catalog = load_catalog(registry)
    citations = _json(CITATIONS) or {}
    model_rows = []
    for m in models:
        parity = _json(PUBLISHED_RESULTS_DIR / "parity" / f"{m.id}.json")
        profile = _json(PUBLISHED_RESULTS_DIR / "profile" / f"{m.id}.json")
        entry = (catalog.get("models") or {}).get(m.id, {})
        model_rows.append(
            {
                "id": m.id,
                "name": names[m.id],
                "modality": m.modality.value,
                "adapter": m.adapter is not None,
                "blocked": m.status == "blocked",
                "licence": m.licence,
                "summary": entry.get("summary"),
                "why": entry.get("why"),
                "catches": entry.get("catches") or [],
                "cue": entry.get("cue"),
                "architecture": entry.get("architecture"),
                "description": entry.get("description"),
                "input": model_input(m),
                "training": [
                    {"name": _source_name(t.dataset, registry), "level": t.level, "split": t.split}
                    for t in m.training_data
                ],
                "paper": _paper(entry, citations),
                # What the authors report for the released weights, to set beside our runs.
                "published": entry.get("published") or [],
                "trained_on": sorted(
                    {
                        _source_name(t.dataset, registry)
                        for t in m.training_data
                        if t.level != "pretrain"
                    }
                ),
                "parity": (
                    {k: parity[k] for k in ("evalset", "items", "max_abs_diff")}
                    if parity and parity["passed"]
                    else None
                ),
                "profile": (
                    {
                        k: profile[k]
                        for k in (
                            "params",
                            "gflops_per_unit",
                            "ms_per_unit",
                            "ms_per_item",
                            "units_per_item",
                            "unit",
                            "peak_memory_gb",
                            "gpu",
                            "precision",
                        )
                    }
                    if profile
                    else None
                ),
            }
        )
    dataset_rows = []
    for d in registry.datasets.values():
        entry = (catalog.get("datasets") or {}).get(d.id, {})
        dataset_rows.append(
            {
                "id": d.id,
                "name": d.name,
                "modality": d.modality.value,
                "role": d.role,
                "status": d.status,
                "access": how_to_get(d),
                "languages": d.languages,
                "licence": d.licence,
                "summary": entry.get("summary"),
                "why": entry.get("why"),
                "scale": entry.get("scale"),
                "contains": d.contains,
                "fakes": entry.get("fakes"),
                "generators": entry.get("generators"),
                "annotations": entry.get("annotations"),
                "format": entry.get("format"),
                "notes": entry.get("notes"),
                "recorded": recorded_features(d.id),
                "languages_held": held_languages(d.id),
                "paper": _paper(entry, citations),
                "evalsets": sorted(
                    e.id for e in evalset_list if any(c.dataset == d.id for c in e.components)
                ),
            }
        )
    runs = scored_runs(registry)
    # Pairs a model can't read, and pairs the contamination guard refuses outright.
    cells = {}
    for m in models:
        for e in evalset_list:
            if not accepts(m, e):
                cells[f"{m.id}|{e.id}"] = "na"
            elif check(m, e, registry).verdict == Verdict.CONTAMINATED:
                cells[f"{m.id}|{e.id}"] = "guard"
    return {
        "built": datetime.now(UTC).date().isoformat(),
        "eval_status": registry.eval.status,
        "citations_checked": citations.get("checked"),
        "fake_types": [{"id": k, **v} for k, v in (catalog.get("fake_types") or {}).items()],
        "models": model_rows,
        "datasets": dataset_rows,
        "gaps": catalog.get("gaps") or [],
        "not_added": catalog.get("not_added") or [],
        "evalsets": [
            {
                "id": e.id,
                "modality": e.modality.value,
                "role": e.role,
                "pairing": e.pairing,
                "status": e.status,
                "size": evalset_size(e, runs),
                "probe": shortcut_probe(e.id),
            }
            for e in evalset_list
        ],
        "cells": cells,
        "runs": runs,
    }


def write_data(path: Path, data: dict[str, Any]) -> None:
    """Write the status data the site renders at build time."""
    path.write_text(json.dumps(data, indent=1) + "\n")
