"""Sensitivity of full-video false alarms to source composition and the audio track."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .metrics import eer


def _rates(n: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Signed group-minus-rest differences, including all competing groups."""
    if (n <= 0).any():
        raise ValueError("empty group in source resample")
    return fp / n - (fp.sum() - fp) / (n.sum() - n)


def adjustments(
    cells: np.ndarray, flags: np.ndarray, weights: np.ndarray, k: int, hidf: bool
) -> np.ndarray:
    """Return raw, adjusted, and removed gaps for every group at one threshold.

    The first k cells are HiDF c bases or FakeAVCeleb originals. The second k
    are HiDF f bases or real video with cloned speech, in the same group order.
    """
    n = np.bincount(cells, weights, minlength=2 * k).reshape(2, k)
    fp = np.bincount(cells, weights * flags, minlength=2 * k).reshape(2, k)
    raw = _rates(n.sum(axis=0), fp.sum(axis=0))
    if hidf:
        # Give the other groups the focal group's source mix in each comparison.
        within = np.stack([_rates(a, b) for a, b in zip(n, fp, strict=True)])
        adjusted = np.average(within, weights=n, axis=0)
    else:
        adjusted = _rates(n[0], fp[0])
    return np.stack([raw, adjusted, raw - adjusted])


def standardized_gap(real: pd.DataFrame, columns: list[str]) -> tuple[int, float]:
    """Weight stratum-specific differences by the focal counts on common support."""
    counts = real.groupby([*columns, "focus"], observed=True).flag.agg(["size", "mean"])
    paired = counts.unstack("focus").dropna()
    weights = paired["size"][True]
    return int(weights.sum()), float(
        np.average(paired["mean"][True] - paired["mean"][False], weights=weights)
    )


def driver_check(items: pd.DataFrame, report: pd.DataFrame, draws: int, seed: int) -> dict:
    """Compare the same focal group across detectors and re-estimate EER in each draw."""
    run = report.iloc[0]
    hidf = run.evalset == "hidf_video"
    attr, target = ("g_race", "indian") if hidf else ("g_ethnicity", "south_asian")
    if items.subject_id.isna().any() or run.evalset not in {"hidf_video", "fakeavceleb"}:
        raise ValueError("need source IDs on a supported full video set")
    source, sources = pd.factorize(items.subject_id, sort=True)
    ok = items.status.eq("ok").to_numpy()
    source = source[ok]
    scores = items.loc[ok, "score"].to_numpy(float)
    fake = items.loc[ok, "label"].eq("fake").to_numpy(int)
    threshold = eer(fake, scores)[1]
    if not report.threshold.eq(threshold).all():
        raise ValueError("archived threshold mismatch")
    all_real = items.loc[items.label.eq("real")]
    real = all_real.loc[all_real.status.eq("ok")].copy()
    group, names = pd.factorize(real[attr], sort=True)
    if (group < 0).any() or len(names) != 5:
        raise ValueError("expected five named groups")
    index = list(names).index(target)
    if hidf:
        family = real.subject_id.str[0]
        if set(family) != {"c", "f"}:
            raise ValueError("unrecognised HiDF base family")
        real["second"] = family.eq("f")
    else:
        if set(real.label_audio) != {"real", "fake"}:
            raise ValueError("missing audio labels")
        real["second"] = real.label_audio.eq("fake")
    cells = group + len(names) * real.second.to_numpy(int)
    real["focus"] = real[attr].eq(target)
    real["flag"] = real.score.ge(threshold)
    observed = adjustments(cells, real.flag.to_numpy(), np.ones(len(real)), len(names), hidf)
    for leader in report.loc[report.attribute.eq(attr)].itertuples():
        if abs(observed[0, list(names).index(leader.group)] - leader.gap) > 1e-12:
            raise ValueError("archived gap mismatch")
    row = dict(
        run_id=run.run_id,
        model=run.model,
        evalset=run.evalset,
        group=target,
        adjustment="base_mix" if hidf else "original_only",
        draws=draws,
        failed_real=len(all_real) - len(real),
        rank_probability=roc_auc_score(real.focus, real.score),
    )
    for second, family_name in enumerate(("first", "second")):
        within = real[real.second == bool(second)]
        row[family_name + "_rank_probability"] = roc_auc_score(within.focus, within.score)
        for focus, side in enumerate(("rest", "group")):
            subset = real[(real.second == bool(second)) & (real.focus == bool(focus))]
            row[f"{family_name}_{side}_real"] = len(subset)
            row[f"{family_name}_{side}_fp"] = int(subset.flag.sum())
    demographics = ["g_gender", "g_age"] if hidf else ["g_gender"]
    for cols, name in [(demographics, "demographic"), (["second", *demographics], "combined")]:
        row[name + "_n"], row[name + "_gap"] = standardized_gap(real, cols)
    # At most 5% of pooled scored reals, with no split ties at the boundary.
    cutoff = np.sort(real.score.to_numpy())[::-1][len(real) // 20]
    flags = real.score > cutoff
    row.update(
        fpr05=flags.mean(),
        gap05=flags[real.focus].mean() - flags[~real.focus].mean(),
        adjusted05=adjustments(cells, flags.to_numpy(), np.ones(len(real)), len(names), hidf)[
            1, index
        ],
        tpr05=(scores[fake == 1] > cutoff).mean(),
        tpr_eer=(scores[fake == 1] >= threshold).mean(),
    )

    rng = np.random.default_rng(seed)
    errors = np.empty((draws, 3))
    real_scores = scores[fake == 0]
    for b in range(draws):
        picks = rng.integers(len(sources), size=len(sources))
        weights = np.bincount(picks, minlength=len(sources))[source]
        cut = eer(np.repeat(fake, weights), np.repeat(scores, weights))[1]
        sample = adjustments(cells, real_scores >= cut, weights[fake == 0], len(names), hidf)
        errors[b] = np.abs(sample - observed).max(axis=1)
    row.update(
        gap=observed[0, index],
        adjusted=observed[1, index],
        removed=observed[2, index],
        errors=errors,
    )
    return row


def driver_bands(rows: list[dict]) -> pd.DataFrame:
    """Simultaneous limits across groups and detectors for each estimand separately."""
    table = pd.DataFrame(rows)
    for _, part in table.groupby("evalset"):
        radii = np.quantile(np.maximum.reduce(part.errors.tolist()), 0.95, axis=0, method="higher")
        for i, name in enumerate(("gap", "adjusted", "removed")):
            limit = 2 if name == "removed" else 1
            table.loc[part.index, name + "_lo"] = (part[name] - radii[i]).clip(lower=-limit)
            table.loc[part.index, name + "_hi"] = (part[name] + radii[i]).clip(upper=limit)
    return table.drop(columns="errors")
