"""Transfer genuine-only audio cutoffs, using archived scores and private manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deeptrace_bench.eval.contamination import Verdict, check
from deeptrace_bench.eval.metrics import auc, eer, tpr_at_fpr
from deeptrace_bench.manifest import content_hash, read_manifest
from deeptrace_bench.paths import PUBLISHED_RESULTS_DIR as RESULTS
from deeptrace_bench.paths import store_root
from deeptrace_bench.registry import Registry
from deeptrace_bench.runs import config_hash
from deeptrace_bench.status import is_current

SEA = ["sea_spoof_hi", "sea_spoof_ta"]
BUDGETS = np.array([1, 5])
DRAWS = 2000


def verify_metrics(frame: pd.DataFrame, expected: dict) -> None:
    """Reproduce pooled estimates before excluding anything for transfer."""
    if (
        frame.item_id.isna().any()
        or frame.item_id.duplicated().any()
        or not frame.label.isin(["real", "fake"]).all()
        or frame.status.isna().any()
    ):
        raise ValueError("invalid archived items")
    ok = frame.loc[frame.status == "ok"]
    y, x = ok.label, ok.score.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite score")
    actual = dict(
        n=len(frame),
        n_real=frame.label.eq("real").sum(),
        n_fake=frame.label.eq("fake").sum(),
        n_failed=len(frame) - len(ok),
        auc=auc(y, x),
        eer=eer(y, x)[0],
        tpr_at_fpr01=tpr_at_fpr(y, x, 0.01),
        tpr_at_fpr05=tpr_at_fpr(y, x, 0.05),
    )
    for key, value in actual.items():
        if not np.isclose(value, expected[key], rtol=0, atol=1e-10):
            raise ValueError(f"failed to reproduce pooled {key}")


def frozen(record: dict) -> tuple:
    """Settings that must stay fixed across languages for one detector."""
    return (
        record["model_id"],
        record["weights_sha256"],
        record["upstream_commit"],
        record["config_hashes"]["eval"],
        record["preprocessing"],
    )


def load_run(archive: Path, reg: Registry, model: str, ev: str, reference: dict):
    """Use the latest published pair. Accept older names only after compatibility checks."""
    m, e = reg.model(model), reg.evalset(ev)
    verdict = check(m, e, reg).verdict
    if verdict > Verdict.SOURCE_OVERLAP or e.role != "south_asian":
        raise ValueError("ineligible comparison")
    prefix = f"{model}__{ev}__"
    pub = max(
        (json.loads(f.read_text()) for f in RESULTS.glob(prefix + "*/provenance.json")),
        key=lambda r: r["last_started_utc"],
    )
    summary = json.loads((RESULTS / pub["run_id"] / "summary.json").read_text())
    if (
        pub["model_id"] != model
        or pub["evalset_id"] != ev
        or frozen(pub) != frozen(reference)
        or not is_current(pub, m, e)
        or pub["config_hashes"]["model"] != reference["config_hashes"]["model"]
        or pub["config_hashes"]["eval"] != config_hash(reg.eval)
        or summary["namespace"] is not None
        or summary["run_id"] != pub["run_id"]
        or summary["unscored_items"]
        or summary["verdict"] not in ("clean", "source_overlap")
    ):
        raise ValueError(f"incompatible published run: {model} {ev}")
    folder = archive / "runs" / pub["run_id"]
    if not (folder / "items.parquet").exists():
        if ev not in ("indicsynth_hi", "banglafake"):
            raise FileNotFoundError(pub["run_id"])
        candidates = list((archive / "runs").glob(prefix + "*/items.parquet"))
        if not candidates:
            return None
        (candidate,) = candidates
        folder = candidate.parent
    record = json.loads((folder / "run.json").read_text())
    if ev == "banglafake" and record["config_hashes"]["eval"] != pub["config_hashes"]["eval"]:
        return None
    if (
        record["run_id"] != folder.name
        or record["evalset_id"] != ev
        or frozen(record) != frozen(pub)
        or not is_current(record, m, e)
        or record["config_hashes"]["evalset"] != pub["config_hashes"]["evalset"]
    ):
        raise ValueError(f"incompatible archive: {model} {ev}")
    data = pd.read_parquet(folder / "items.parquet")
    verify_metrics(data, summary["overall"])
    return data.set_index("item_id").sort_index(), dict(
        model=model,
        evalset=ev,
        published=pub["run_id"],
        archive=folder.name,
        verdict=max(verdict, Verdict[summary["verdict"].upper()]).label,
    )


def verified_scores(archive: Path, include_bangla: bool, *, sea_only: bool = False):
    """Check each run once and require an identical item and label roster per set."""
    reg = Registry.load()
    models = sorted(p.name.split("__")[0] for p in RESULTS.glob("*__sea_spoof_hi__*"))
    indic = sorted(k for k in reg.evalsets if k.startswith("indicsynth_"))
    if len(models) != 11 or len(set(models)) != 11 or (not sea_only and len(indic) != 12):
        raise ValueError("unexpected roster")
    sets = (
        SEA
        if sea_only
        else SEA + indic + ["urdu_csalt"] + (["banglafake"] if include_bangla else [])
    )
    runs = {}
    labels = {}
    for model in models:
        if not json.loads((RESULTS / "parity" / f"{model}.json").read_text())["passed"]:
            raise ValueError("unverified model")
        (ref,) = RESULTS.glob(f"{model}__sea_spoof_hi__*/provenance.json")
        reference = json.loads(ref.read_text())
        for ev in sets:
            result = load_run(archive, reg, model, ev, reference)
            if result is None:
                print("Excluded", model, ev, flush=True)
                continue
            frame, info = result
            if not labels.setdefault(ev, frame.label).equals(frame.label):
                raise ValueError(f"item or label mismatch: {ev}")
            runs[model, ev] = frame, info
        print("Verified", model, flush=True)
    verify_manifest("sea_spoof", pd.concat([labels[k] for k in SEA]).reset_index())
    return runs, labels


def verify_manifest(name: str, data: pd.DataFrame) -> None:
    """Check the content hash against the public manifest summary."""
    expected = json.loads((RESULTS / "manifests" / f"{name}.json").read_text())
    if data.item_id.duplicated().any() or content_hash(data) != expected["content_hash"]:
        raise ValueError(f"manifest mismatch: {name}")


def metadata(labels: dict[str, pd.Series]) -> dict[str, pd.DataFrame]:
    """Allow metadata-only projections of the two large releases under the private root."""
    frames = {}
    for name in ("sea_spoof", "indicsynth", "indicsuperb", "urdu_csalt", "banglafake"):
        if name == "banglafake" and name not in labels:
            continue
        path = store_root() / "quality" / "audio_transfer" / f"{name}.parquet"
        if name in ("sea_spoof", "indicsynth") and path.exists():
            data = pd.read_parquet(path)
        else:
            data = read_manifest(name)
        if name not in ("sea_spoof", "indicsynth"):
            verify_manifest(name, data)
        frames[name] = data.set_index("item_id")
        if not frames[name].index.is_unique:
            raise ValueError(f"duplicate manifest keys: {name}")
    indic = pd.concat([frames["indicsuperb"], frames["indicsynth"]])
    parts = {}
    for ev, y in labels.items():
        if ev in SEA:
            # The released shard path encodes the split. No training metadata is needed.
            split = y.index.str.split("/").str[1]
            if not split.isin(["validation", "evaluation", "train"]).all():
                raise ValueError("unknown SEA-Spoof split")
            y = y[split != "train"]
            part = frames["sea_spoof"].loc[y.index].copy()
            if not (part.split == split[split != "train"]).all():
                raise ValueError("release split mismatch")
        elif ev.startswith("indicsynth_"):
            part = indic.loc[y.index].copy()
            if not part.loc[part.label == "fake", "split"].eq("sample").all():
                raise ValueError("unexpected IndicSynth split")
            if part.loc[part.method == "freevc24", "source_subject_id"].isna().any():
                raise ValueError("missing conversion source")
        else:
            part = frames[ev].loc[y.index].copy()
        language_set = ev in SEA or ev.startswith("indicsynth_")
        if not part.label.equals(y) or (language_set and not part.language.eq(ev[-2:]).all()):
            raise ValueError(f"manifest does not match archived scores: {ev}")
        part["subject_id"] = part.subject_id.replace("", None)
        if ev not in SEA and ev != "banglafake" and part.subject_id.isna().any():
            raise ValueError("missing speaker")
        parts[ev] = part
    return parts


def partition(ev: str, part: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign whole speakers on unsplit sets and preserve official SEA-Spoof splits."""
    real = part.label == "real"
    if ev in SEA:
        cal = part.loc[real & part.split.eq("validation")]
        test = part.loc[part.split == "evaluation"]
    elif ev.startswith("indicsynth_"):
        cal = part.loc[real & part.split.eq("test")]
        test = part.loc[(real & part.split.eq("test_known")) | (~real & part.split.eq("sample"))]
    else:
        if ev == "banglafake":
            part = part.loc[part.g_subcorpus == "mozilla"]
        speakers = sorted(part.subject_id.dropna().unique())
        selected = np.random.default_rng(0).permutation(speakers)[: len(speakers) // 2]
        held = part.subject_id.isin(selected)
        cal = part.loc[held & part.label.eq("real")]
        test = part.loc[~held]
    return cal, test


def partitions(parts: dict) -> tuple[dict, pd.DataFrame]:
    """Exclude any calibration speaker also used in evaluation, including conversion sources."""
    pairs = {ev: partition(ev, part) for ev, part in parts.items()}
    cal = pd.concat([a for a, _ in pairs.values()], verify_integrity=True)
    test = pd.concat([b for _, b in pairs.values()], verify_integrity=True)
    if not cal.index.intersection(test.index).empty or not cal.label.eq("real").all():
        raise ValueError("overlapping items or fake calibration data")
    # All IndicSynth languages and their Kathbath controls share a speaker namespace.
    used = {}
    for ev, (_, b) in pairs.items():
        ids = used.setdefault(ev.split("_")[0], set())
        ids.update(b.subject_id.dropna())
        if "source_subject_id" in b:
            ids.update(b.source_subject_id.dropna())
    rows = []
    for ev, (a, b) in pairs.items():
        overlap = a.subject_id.isin(used[ev.split("_")[0]])
        excluded = a.loc[overlap, "subject_id"].nunique()
        a = a.loc[~overlap]
        if a.empty or set(b.label) != {"real", "fake"}:
            raise ValueError("empty partition")
        pairs[ev] = a, b
        row = dict(
            evalset=ev,
            excluded_calibration_speakers=excluded,
            excluded_calibration_clips=overlap.sum(),
        )
        for key, group in [
            ("cal", a),
            ("real", b[b.label == "real"]),
            ("fake", b[b.label == "fake"]),
        ]:
            row[key + "_total"] = len(group)
            row[key + "_speakers"] = group.subject_id.nunique()
            row[key + "_missing_id"] = group.subject_id.isna().sum()
        rows.append(row)
    return pairs, pd.DataFrame(rows)


def scored(part: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Keep speaker labels and return only scorable rows for each denominator."""
    rows = frame.loc[part.index]
    ok = rows.loc[rows.status == "ok", ["score"]].join(part[["subject_id"]])
    if ok.empty or not np.isfinite(ok.score).all():
        raise ValueError("need finite scores")
    return ok


def resamples(group: pd.DataFrame, rng: np.random.Generator, draws: int):
    """Yield cumulative counts in score order. Each unlabelled clip is its own unit."""
    codes, known = pd.factorize(group.subject_id)
    missing = codes == -1
    codes[missing] = len(known) + np.arange(missing.sum())
    n = len(known) + missing.sum()
    for start in range(0, draws, 64):
        size = min(64, draws - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
        yield np.cumsum(weights[:, codes], axis=1, dtype=np.int32)


def cutoffs(group: pd.DataFrame, rng: np.random.Generator, draws: int) -> np.ndarray:
    """First excluded real score for each budget, followed by re-estimates per draw."""
    group = group.sort_values("score", kind="stable")
    x = group.score.to_numpy()
    rows = [x[len(x) - 1 - len(x) * BUDGETS // 100][None, :]]
    for counts in resamples(group, rng, draws):
        n = counts[:, -1:]
        ranks = n - n * BUDGETS // 100
        positions = np.array(
            [np.searchsorted(row, k) for row, k in zip(counts, ranks, strict=True)]
        )
        rows.append(x[positions])
    return np.vstack(rows)


def rates(group: pd.DataFrame, cuts: np.ndarray, rng: np.random.Generator):
    """Test all calibration sources on the same draws. Never split ties at the cutoff."""
    group = group.sort_values("score", kind="stable")
    x = group.score.to_numpy()
    # Number of observations at or below each threshold (before resampling).
    idx = np.searchsorted(x, cuts, side="right")
    hits = len(x) - idx[0]
    samples = []
    offset = 1
    for counts in resamples(group, rng, len(cuts) - 1):
        positions = idx[offset : offset + len(counts)]
        below = np.take_along_axis(np.pad(counts, ((0, 0), (1, 0))), positions, axis=1)
        total = counts[:, -1:]
        samples.append((total - below) / total)
        offset += len(counts)
    lo, hi = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    return hits, hits / len(x), lo, hi


def matrix(model: str, runs: dict, pairs: dict, draws: int = DRAWS) -> list[dict]:
    """Freeze both cutoffs per source and measure every available destination."""
    rng = np.random.default_rng(0)
    sources = []
    all_cuts = []
    available = [ev for ev in pairs if (model, ev) in runs]
    for ev in available:
        frame, info = runs[model, ev]
        cal = pairs[ev][0]
        group = scored(cal, frame)
        cuts = cutoffs(group, rng, draws)
        all_cuts.append(cuts)
        for budget, threshold in zip(BUDGETS, cuts[0], strict=True):
            fp = group.score.gt(threshold).sum()
            sources.append(
                dict(
                    model=model,
                    source=ev,
                    source_verdict=info["verdict"],
                    budget_pct=budget,
                    cutoff=threshold,
                    cal_n=len(group),
                    cal_failed=len(cal) - len(group),
                    cal_fp=fp,
                    cal_fpr=fp / len(group),
                )
            )
    cuts = np.hstack(all_cuts)
    rows = []
    for ev in available:
        frame, info = runs[model, ev]
        test = pairs[ev][1]
        cells = [dict(row, target=ev, target_verdict=info["verdict"]) for row in sources]
        for label, key, metric in [("real", "fp", "fpr"), ("fake", "tp", "tpr")]:
            part = test.loc[test.label == label]
            group = scored(part, frame)
            hits, point, lo, hi = rates(group, cuts, rng)
            for j, row in enumerate(cells):
                row[label + "_n"] = len(group)
                row[label + "_failed"] = len(part) - len(group)
                row[key] = hits[j]
                row[metric] = point[j]
                row[metric + "_lo"] = lo[j]
                row[metric + "_hi"] = hi[j]
        rows.extend(cells)
    return rows


def main():
    """Publish only aggregate comparisons, keeping BanglaFake under the private root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--private-bangla", action="store_true")
    args = parser.parse_args()
    runs, labels = verified_scores(args.archive, args.private_bangla)
    pairs, audit = partitions(metadata(labels))
    models = sorted({m for m, _ in runs})
    rows = []
    for m in models:
        if args.private_bangla and (m, "banglafake") not in runs:
            continue
        rows.extend(matrix(m, runs, pairs))
        print("Estimated", m, flush=True)
    out = store_root() / "quality" / "audio_transfer" if args.private_bangla else RESULTS
    out.mkdir(exist_ok=True, parents=True)
    table = pd.DataFrame(rows)
    if args.private_bangla:
        table = table.loc[(table.source == "banglafake") | (table.target == "banglafake")]
    else:
        missing = {(m, ev) for m in models for ev in pairs if (m, ev) not in runs}
        if missing != {(m, "indicsynth_hi") for m in ("aasist3", "xlsr_mamba", "xlsr_sls")}:
            raise ValueError("coverage changed, review exclusions before replacing results")
    table.to_csv(out / "audio_cutoff_transfer.csv", index=False)
    audit.to_csv(out / "audio_partitions.csv", index=False)
    pd.DataFrame([info for _, info in runs.values()]).to_csv(out / "audio_runs.csv", index=False)


if __name__ == "__main__":
    main()
