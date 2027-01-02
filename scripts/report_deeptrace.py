"""Check an approved E7 cohort or report one predeclared run privately. Never fetch media."""

import argparse
import hashlib
import json
import re

import numpy as np
import pandas as pd

from deeptrace_bench.eval.circulation import source_groups
from deeptrace_bench.paths import run_dir, store_root
from deeptrace_bench.runs import load_record, make_run_id

MIN_GROUPS = 30
DRAWS = 2000


class CohortError(ValueError):
    """Validation message safe to show without revealing private input values."""


def prepare(frame: pd.DataFrame, task: str) -> pd.DataFrame:
    """Derive labels from resolved tracks and reconstruct connected groups before scoring."""
    tracks = {
        "audio": ["label_audio"],
        "video": ["label_video"],
        "joint": ["label_audio", "label_video"],
    }[task]
    required = ["item_id", "file_hash_sha256", "source_group", "subject_id", "split", *tracks]
    optional = [
        "found_url",
        "original_source_url",
        "near_duplicate_group",
        "pair_id",
        "source_subject_id",
        "language",
        "method_family",
        "control_id",
    ]
    data = frame.reindex(columns=required + optional).fillna("").copy()
    if not data.map(lambda x: isinstance(x, str) and x == x.strip()).all().all():
        raise CohortError("expected trimmed strings")
    if data[required].eq("").any().any() or not data[tracks].isin(["real", "fake"]).all().all():
        raise CohortError("missing cohort fields or unresolved track")
    if (
        not data.file_hash_sha256.str.fullmatch("[0-9a-f]{64}").all()
        or data.file_hash_sha256.duplicated().any()
        or data.item_id.duplicated().any()
    ):
        raise CohortError("invalid digest or duplicate clip")
    data["label"] = np.where(data[tracks].eq("fake").any(axis=1), "fake", "real")
    rows = data.to_dict("records")
    data = data.set_index("item_id").sort_index()
    for key, identities in [("source", False), ("cluster", True)]:
        groups = source_groups(rows, identities=identities)
        links = {}
        for group in groups:
            links.update(dict.fromkeys(group, min(group)))
        data[key] = pd.Series(links)
    if data.groupby("cluster").split.nunique().gt(1).any():
        raise CohortError("source or identity crosses splits")
    cal = data.split.eq("val")
    fake = data.label.eq("fake")
    if set(data.split) != {"val", "test"} or (cal & fake).any() or not fake.any():
        raise CohortError("need genuine calibration and held-out comparisons")
    cases, controls = data[fake], data[~cal & ~fake]
    if (
        set(cases.control_id) != set(controls.index)
        or data.loc[~fake, "control_id"].ne("").any()
        or cases.method_family.eq("").any()
    ):
        raise CohortError("each fake needs a manipulation category and a held-out genuine match")
    if not data.language.str.fullmatch("[a-z]{2,3}|").all():
        raise CohortError("expected a single language code, mul or unknown")
    if not cases.language.eq(cases.control_id.map(controls.language)).all():
        raise CohortError("language mismatch in comparison")
    return data


def comparisons(data):
    """Count a reused control only once in each comparison, including the overall total."""
    cases = data[data.label == "fake"]
    yield {}, cases
    spoken = cases[~cases.language.isin(["", "und", "zxx"])]
    for subset, keys in [
        (spoken, ["language"]),
        (cases, ["method_family"]),
        (spoken, ["language", "method_family"]),
    ]:
        for values, group in subset.groupby(keys):
            yield dict(zip(keys, values, strict=True)), group


def coverage(part):
    counts = dict(clips=len(part), sources=part.source.nunique(), groups=part.cluster.nunique())
    if "score" in part:
        ok = part.score.notna()
        counts.update(
            scored=int(ok.sum()),
            failed=int((~ok).sum()),
            scored_groups=part.loc[ok, "cluster"].nunique(),
        )
    return counts


def supported(counts):
    return counts.get("scored_groups", counts["groups"]) >= MIN_GROUPS


def bootstrap(cal, test):
    """Draw whole groups before removing failures. Use the same draws for all detectors."""
    rng = np.random.default_rng(0)
    cal_ids, a = pd.factorize(cal.cluster, sort=True)
    test_ids, b = pd.factorize(test.cluster, sort=True)
    scores = cal.score.to_numpy()
    order = np.argsort(scores)
    order = order[np.isfinite(scores[order])]
    for _ in range(DRAWS):
        ca = np.bincount(rng.integers(len(a), size=len(a)), minlength=len(a))
        te = np.bincount(rng.integers(len(b), size=len(b)), minlength=len(b))
        cumulative = ca[cal_ids[order]].cumsum()
        n = cumulative[-1]
        cut = scores[order[cumulative.searchsorted(n - n // 20)]] if n else np.nan
        yield cut, te[test_ids]


def report(data, scores=None):
    """Coverage only until genuine calibration and both held-out classes have support."""
    if scores is not None:
        scores = scores.set_index("item_id")
        if not scores.index.is_unique or not scores.index.sort_values().equals(data.index):
            raise CohortError("scores must cover exactly the cohort")
        values = scores.score.to_numpy(dtype=float, na_value=np.nan)
        if (
            scores.status.isna().any()
            or scores.status.eq("").any()
            or np.isinf(values).any()
            or not np.array_equal(scores.status.eq("ok"), np.isfinite(values))
        ):
            raise CohortError("inconsistent score and status")
        data = data.assign(score=pd.Series(values, index=scores.index))
    cal, test = data[data.split == "val"], data[data.split == "test"]
    result = {"calibration": coverage(cal), "comparisons": []}
    targets = []
    for filters, cases in comparisons(test):
        controls = test.loc[cases.control_id.unique()]
        cell = dict(
            filters=filters,
            fake=coverage(cases),
            real=coverage(controls),
            reused_controls=int(cases.control_id.value_counts().gt(1).sum()),
        )
        result["comparisons"].append(cell)
        cell["supported"] = all(map(supported, [result["calibration"], cell["fake"], cell["real"]]))
        if scores is not None and cell["supported"]:
            for label, part in [("fake", cases), ("real", controls)]:
                targets.append(
                    (cell[label], test.index.get_indexer(part.dropna(subset=["score"]).index))
                )
    if not targets:
        return result

    genuine = np.sort(cal.score.dropna().to_numpy())
    cutoff = float(genuine[-1 - len(genuine) // 20])
    result["calibration"].update(
        cutoff=cutoff, flagged=int((genuine > cutoff).sum()), rate=float((genuine > cutoff).mean())
    )
    x = test.score.to_numpy()
    samples = np.full((DRAWS, len(targets)), np.nan)
    for i, (cut, weights) in enumerate(bootstrap(cal, test)):
        if np.isfinite(cut):
            flags = weights * (x > cut)
            for j, (_, idx) in enumerate(targets):
                if total := weights[idx].sum():
                    samples[i, j] = flags[idx].sum() / total
    for (counts, idx), draws in zip(targets, samples.T, strict=True):
        flags = x[idx] > cutoff
        valid = int(np.isfinite(draws).sum())
        counts.update(
            flagged=int(flags.sum()),
            rate=float(flags.mean()),
            valid_draws=valid,
            ci95=np.quantile(draws, [0.025, 0.975]).tolist() if valid == DRAWS else None,
        )
    return result


def analyze(freeze, run_id=None):
    """Read the pinned plan and write only inside the private freeze directory."""
    if not re.fullmatch(r"[\w-]+", freeze):
        raise CohortError("invalid freeze name")
    directory = store_root() / "e7" / freeze
    plan = json.loads((directory / "plan.json").read_text())
    cohort = directory / "cohort.parquet"
    if hashlib.sha256(cohort.read_bytes()).hexdigest() != plan["cohort_sha256"]:
        raise CohortError("cohort differs from plan")
    data = prepare(pd.read_parquet(cohort), plan["task"])
    scores = None
    if run_id is not None:
        if (
            not re.fullmatch(r"[\w.-]+__[\w.-]+__[0-9a-f]{8}", run_id)
            or not isinstance(plan["runs"], list)
            or run_id not in plan["runs"]
        ):
            raise CohortError("run outside plan")
        record = load_record(run_dir(run_id) / "run.json")
        inputs = dict(
            upstream_commit=record.upstream_commit,
            weights=record.weights_sha256,
            configs=record.config_hashes,
            preprocessing=record.preprocessing,
        )
        if (
            record.run_id != run_id
            or make_run_id(record.model_id, record.evalset_id, inputs) != run_id
        ):
            raise CohortError("run inputs differ from plan")
        from deeptrace_bench.score import read_scores

        scores = read_scores(run_dir(run_id))
    result = report(data, scores)
    result.update(task=plan["task"], cohort_sha256=plan["cohort_sha256"], run_id=run_id)
    output = directory / f"{run_id or 'coverage'}.json"
    output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", help="name under DTB_ROOT/e7")
    parser.add_argument("--run", help="omit to check coverage without reading scores")
    args = parser.parse_args()
    try:
        analyze(args.freeze, args.run)
    except CohortError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Private E7 analysis failed ({type(exc).__name__})") from None


if __name__ == "__main__":
    main()
