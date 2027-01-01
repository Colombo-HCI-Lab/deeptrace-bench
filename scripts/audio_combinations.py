"""Compare frozen single, two-of-three and equal-weight rules on SEA-Spoof."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .audio_transfer import BUDGETS, DRAWS, RESULTS, SEA, resamples, verified_scores
else:
    from audio_transfer import BUDGETS, DRAWS, RESULTS, SEA, resamples, verified_scores

from deeptrace_bench.manifest import read_manifest
from deeptrace_bench.paths import store_root


def partition(labels: pd.Series, scores: pd.DataFrame):
    """Split by the release keys before any ranking, scaling or calibration."""
    if not labels.index.is_unique or not labels.index.equals(scores.index):
        raise ValueError("misaligned clips")
    parts = labels.index.str.split("/")
    split = parts.str[1]
    if (
        not (parts.str[0] == "sea_spoof").all()
        or not split.isin(["train", "validation", "evaluation"]).all()
    ):
        raise ValueError("expected SEA-Spoof release keys")
    complete = scores.notna().all(axis=1)
    groups = {}
    audit = {}
    for name, stage, label in [
        ("dev_real", "train", "real"),
        ("dev_fake", "train", "fake"),
        ("cal", "validation", "real"),
        ("real", "evaluation", "real"),
        ("fake", "evaluation", "fake"),
    ]:
        mask = (split == stage) & labels.eq(label)
        group = scores.loc[mask & complete]
        if group.empty or not np.isfinite(group).all().all():
            raise ValueError(f"need finite scores for {name}")
        groups[name] = group
        audit[name + "_n"] = len(group)
        audit[name + "_failed"] = mask.sum() - len(group)
    return groups, audit


def cutoff(real: pd.DataFrame, budget: int) -> pd.Series:
    """Largest permitted tail under a strict comparison without splitting ties."""
    k = len(real) - 1 - len(real) * budget // 100
    return pd.Series(np.partition(real.to_numpy(), k, axis=0)[k], index=real.columns)


def select(real: pd.DataFrame, fake: pd.DataFrame, budget: int):
    """Rank all candidates and estimate normalization using development scores only."""
    cuts = cutoff(real, budget)
    table = pd.DataFrame(
        dict(
            dev_cutoff=cuts,
            dev_fp=real.gt(cuts).sum(),
            dev_tp=fake.gt(cuts).sum(),
            center=real.mean(),
            scale=real.std(ddof=0),
        )
    ).rename_axis("model")
    table = table.sort_values(["dev_tp", "model"], ascending=[False, True])
    table["rank"] = np.arange(1, len(table) + 1)
    if len(table) < 3 or (table.scale.iloc[:3] <= 0).any():
        raise ValueError("need three nonconstant members")
    return table


def rules(scores: pd.DataFrame, ranking: pd.DataFrame) -> pd.DataFrame:
    """A strict median threshold requires two strict positive votes."""
    members = ranking.iloc[:3]
    z = (scores[members.index] - members.center) / members.scale
    return pd.DataFrame(
        dict(single=scores[members.index[0]], vote=z.median(axis=1), mean=z.mean(axis=1))
    )


def paired(flags: pd.DataFrame, voices: pd.Series, draws: int) -> pd.DataFrame:
    """Pair fixed decisions on each evaluation draw, retaining known voice clusters."""
    delta = flags.astype(int).sub(flags.single.astype(int), axis=0)
    samples = []
    for counts in resamples(
        voices.loc[flags.index].to_frame("subject_id"), np.random.default_rng(0), draws
    ):
        weights = np.diff(counts, axis=1, prepend=0)
        samples.append((weights @ delta.to_numpy()) / counts[:, -1:])
    lo, hi = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(delta=delta.mean(), delta_lo=lo, delta_hi=hi))


def detections(flags: pd.DataFrame) -> pd.DataFrame:
    """Count both directions of disagreement with the single detector."""
    return pd.DataFrame(
        dict(
            tp=flags.sum(),
            tpr=flags.mean(),
            recovered=flags.loc[~flags.single].sum(),
            newly_missed=(~flags.loc[flags.single]).sum(),
        )
    )


def compare(groups, meta, budget, costs, draws=DRAWS):
    """Calibrate each whole rule once, then apply it to all evaluation generators."""
    ranking = select(groups["dev_real"], groups["dev_fake"], budget)
    cal = rules(groups["cal"], ranking)
    cuts = cutoff(cal, budget)
    real = rules(groups["real"], ranking).gt(cuts)
    fake = rules(groups["fake"], ranking).gt(cuts)
    members = ranking.index[:3]
    extra = costs.loc[members[1:]].sum()
    summary = pd.DataFrame(
        dict(
            cutoff=cuts,
            cal_fp=cal.gt(cuts).sum(),
            fp=real.sum(),
            fpr=real.mean(),
            extra_infer_ms=[0, extra, extra],
            members=[members[0], "+".join(members), "+".join(members)],
        )
    ).join(detections(fake))
    for metric, flags in [("fpr", real), ("tpr", fake)]:
        summary = summary.join(paired(flags, meta.subject_id, draws).add_prefix(metric + "_"))
    methods = meta.loc[meta.label == "fake", "method"]
    if methods.isna().any() or methods.eq("").any():
        raise ValueError("missing generator")
    generators = []
    for method, keys in methods.groupby(methods).groups.items():
        subset = fake.loc[fake.index.intersection(keys)]
        generators.append(
            detections(subset).assign(
                method=method, fake_n=len(subset), fake_failed=len(keys) - len(subset)
            )
        )
    return (
        ranking.reset_index(),
        summary.rename_axis("rule").reset_index(),
        pd.concat(generators).rename_axis("rule").reset_index(),
    )


def main():
    """Publish aggregate tables only, after validating both languages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    runs, labels = verified_scores(args.archive, include_bangla=False, sea_only=True)
    path = store_root() / "quality/audio_transfer/sea_spoof_evaluation.parquet"
    data = pd.read_parquet(path) if path.exists() else read_manifest("sea_spoof")
    data = data.set_index("item_id")
    if not data.index.is_unique:
        raise ValueError("duplicate metadata keys")
    ledger = pd.read_csv(RESULTS / "ledger.csv")
    tables = {"selection": [], "rules": [], "generators": []}
    for ev in SEA:
        y = labels[ev]
        meta = data.loc[y.index[y.index.str.startswith("sea_spoof/evaluation/")]].copy()
        if (
            not meta.label.equals(y.loc[meta.index])
            or not meta.language.eq(ev[-2:]).all()
            or not meta.split.eq("evaluation").all()
        ):
            raise ValueError("evaluation metadata mismatch")
        meta["subject_id"] = meta.subject_id.replace("", None)
        scores, costs, verdicts = {}, {}, {}
        for (model, name), (frame, info) in runs.items():
            if name != ev:
                continue
            scores[model] = frame.score.where(frame.status == "ok")
            verdicts[model] = info["verdict"]
            (row,) = ledger.loc[ledger.run_id == info["published"]].itertuples()
            summary_path = RESULTS / info["published"] / "summary.json"
            compute = json.loads(summary_path.read_text())["compute"]
            if (
                row.gpu != "NVIDIA A100-PCIE-40GB"
                or row.n != len(y)
                or compute["items_timed"] != len(y)
                or not compute["infer_ms"]["mean"] > 0
            ):
                raise ValueError("incompatible scoring cost")
            costs[model] = compute["infer_ms"]["mean"]
        groups, audit = partition(y, pd.DataFrame(scores))
        for budget in BUDGETS:
            ranking, summary, generators = compare(groups, meta, budget, pd.Series(costs))
            ranking["verdict"] = ranking.model.map(verdicts)
            ranking["infer_ms"] = ranking.model.map(costs)
            for key, table in zip(
                tables, (ranking, summary.assign(**audit), generators), strict=True
            ):
                table.insert(0, "budget_pct", budget)
                table.insert(0, "evalset", ev)
                tables[key].append(table)
    for key, rows in tables.items():
        pd.concat(rows).to_csv(RESULTS / f"audio_combination_{key}.csv", index=False)


if __name__ == "__main__":
    main()
