"""Detection metrics, overall and per group.

Conventions: ``fake`` is the positive class and scores are P(fake), so a higher score means
more likely fake. Items whose status isn't ``ok`` (no face, too short, unreadable) are left
out of AUC and EER but counted per group, because if they cluster in one group that is a
finding in itself.

Per-group numbers come with stratified bootstrap confidence intervals, and groups below
``min_n`` items of either class are flagged rather than hidden. FPR and FNR are reported at
one global threshold (the overall EER threshold) because a model can rank every group well
(similar AUC) yet be miscalibrated for one of them, which an AUC gap would miss. Accuracy is
reported at that same threshold, and the fake detection rate at fixed false positive rates
(``FPR_TARGETS``) says what a deployment that may wrongly flag 1% or 5% of real media gets.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

Metric = Callable[[np.ndarray, np.ndarray], float]

# False positive rates at which the fake detection rate is reported; the eval config's
# ``fixed_fpr_reference`` is added to these.
FPR_TARGETS = (0.01, 0.05)


def to_binary(labels: Sequence) -> np.ndarray:
    """Map ``real``/``fake`` (or 0/1) labels to 0/1 with fake as 1."""
    arr = np.asarray(labels)
    if arr.dtype.kind in "OUS":
        return (arr == "fake").astype(int)
    return arr.astype(int)


def auc(labels: Sequence, scores: Sequence) -> float:
    """ROC AUC with fake as the positive class; NaN if only one class is present."""
    y = to_binary(labels)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(scores, dtype=float)))


def eer(labels: Sequence, scores: Sequence) -> tuple[float, float]:
    """Equal error rate and the threshold where it occurs.

    The EER is interpolated linearly between the two ROC points where the false negative
    rate crosses the false positive rate.

    Returns:
        ``(eer, threshold)``; ``(nan, nan)`` if only one class is present.
    """
    y = to_binary(labels)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(y, np.asarray(scores, dtype=float))
    fnr = 1.0 - tpr
    diff = fnr - fpr
    j = int(np.argmax(diff <= 0))
    if j == 0:
        return float((fpr[0] + fnr[0]) / 2), float(thr[0])
    t = diff[j - 1] / (diff[j - 1] - diff[j])
    rate = fpr[j - 1] + t * (fpr[j] - fpr[j - 1])
    return float(rate), float(thr[j])


def rates_at_threshold(labels: Sequence, scores: Sequence, threshold: float) -> dict[str, float]:
    """False positive and false negative rates when ``score >= threshold`` means fake."""
    y = to_binary(labels)
    pred_fake = np.asarray(scores, dtype=float) >= threshold
    real, fake = y == 0, y == 1
    fpr = float(pred_fake[real].mean()) if real.any() else float("nan")
    fnr = float((~pred_fake[fake]).mean()) if fake.any() else float("nan")
    return {"fpr": fpr, "fnr": fnr}


def accuracy_at_threshold(labels: Sequence, scores: Sequence, threshold: float) -> dict[str, float]:
    """Plain and balanced accuracy when ``score >= threshold`` means fake.

    Balanced accuracy averages the two classes' hit rates, so it doesn't reward a model for
    calling everything real on a set that is mostly real.
    """
    y = to_binary(labels)
    if len(y) == 0:
        return {"acc": float("nan"), "bal_acc": float("nan")}
    pred_fake = np.asarray(scores, dtype=float) >= threshold
    rates = rates_at_threshold(y, scores, threshold)
    return {
        "acc": float((pred_fake == (y == 1)).mean()),
        "bal_acc": float(1 - np.nanmean([rates["fpr"], rates["fnr"]])),
    }


def tpr_at_fpr(labels: Sequence, scores: Sequence, target: float) -> float:
    """The share of fakes caught at the best threshold whose FPR stays at or below ``target``.

    Reads the ROC curve's steps without interpolating, so the rate is one some threshold
    actually reaches; NaN if only one class is present.
    """
    y = to_binary(labels)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, np.asarray(scores, dtype=float))
    return float(tpr[fpr <= target].max())


def tpr_key(target: float) -> str:
    """The column name for the fake detection rate at FPR ``target``: ``tpr_at_fpr05`` at 5%."""
    return f"tpr_at_fpr{round(target * 100):02d}"


def average_precision(labels: Sequence, scores: Sequence) -> float:
    """Area under the precision-recall curve with fake as the positive class."""
    y = to_binary(labels)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, np.asarray(scores, dtype=float)))


def bootstrap_ci(
    labels: Sequence,
    scores: Sequence,
    metric: Metric,
    n: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for ``metric``, resampling real and fake separately.

    Stratifying keeps every resample's class balance equal to the original, so a small
    group can't produce resamples with no fakes in them.
    """
    y = to_binary(labels)
    s = np.asarray(scores, dtype=float)
    real_idx, fake_idx = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if len(real_idx) == 0 or len(fake_idx) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = np.empty(n)
    for b in range(n):
        idx = np.concatenate(
            [rng.choice(real_idx, len(real_idx)), rng.choice(fake_idx, len(fake_idx))]
        )
        values[b] = metric(y[idx], s[idx])
    alpha = (1 - ci) / 2
    lo, hi = np.nanquantile(values, [alpha, 1 - alpha])
    return float(lo), float(hi)


def _eer_only(y: np.ndarray, s: np.ndarray) -> float:
    return eer(y, s)[0]


def summarize_scores(
    df: pd.DataFrame,
    threshold: float | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    fpr_targets: Sequence[float] = FPR_TARGETS,
) -> dict[str, float]:
    """AUC and EER with intervals, rates and accuracy at ``threshold``, and counts.

    Args:
        df: rows with ``label``, ``score`` and ``status``.
        threshold: the global threshold for FPR/FNR; defaults to this set's own EER point.
        fpr_targets: false positive rates to report the fake detection rate at.
    """
    ok = df[df["status"] == "ok"]
    y, s = to_binary(ok["label"]), ok["score"].to_numpy(dtype=float)
    e, e_thr = eer(y, s)
    thr = e_thr if threshold is None else threshold
    out = {
        "n": int(len(df)),
        "n_real": int((df["label"] == "real").sum()),
        "n_fake": int((df["label"] == "fake").sum()),
        "n_failed": int((df["status"] != "ok").sum()),
        "auc": auc(y, s),
        "eer": e,
        "threshold": thr,
    }
    out["auc_lo"], out["auc_hi"] = bootstrap_ci(y, s, auc, n=n_boot, seed=seed)
    out["eer_lo"], out["eer_hi"] = bootstrap_ci(y, s, _eer_only, n=n_boot, seed=seed)
    out.update(rates_at_threshold(y, s, thr) if len(ok) else {"fpr": np.nan, "fnr": np.nan})
    out.update(accuracy_at_threshold(y, s, thr))
    out["ap"] = average_precision(y, s)
    for target in sorted(set(fpr_targets)):
        out[tpr_key(target)] = tpr_at_fpr(y, s, target)
    return out


def per_group(
    df: pd.DataFrame,
    group_col: str,
    threshold: float,
    min_n: int = 30,
    n_boot: int = 1000,
    seed: int = 0,
    fpr_targets: Sequence[float] = FPR_TARGETS,
) -> pd.DataFrame:
    """One row of ``summarize_scores`` per value of ``group_col``.

    Missing values form their own ``<null>`` group, since who lacks a label matters too.
    ``small`` marks groups with fewer than ``min_n`` real or fake items: report them, but
    don't draw conclusions from their gaps.
    """
    rows = []
    keys = df[group_col].astype(object).where(df[group_col].notna(), "<null>")
    for value, part in df.groupby(keys, sort=True):
        row = {"group": value, **summarize_scores(part, threshold, n_boot, seed, fpr_targets)}
        row["small"] = row["n_real"] < min_n or row["n_fake"] < min_n
        # n_real and n_fake include preprocessing failures. Keep the actual FPR denominator.
        real = part.loc[(part["status"] == "ok") & (part["label"] == "real"), "score"]
        row["n_real_scored"] = len(real)
        row["false_positives"] = int((real >= threshold).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def score_direction_ok(labels: Sequence, scores: Sequence) -> bool:
    """True when fakes score higher than reals on the whole (AUC above 0.5).

    Run on a reproduction set before trusting an adapter: an inverted logit gives AUC near
    1 - expected and would quietly flip every downstream result.
    """
    value = auc(labels, scores)
    return bool(value > 0.5)


# Only public group labels, never speaker or subject identifiers.
FAIRNESS_ATTRIBUTES = ("g_race", "g_ethnicity", "g_gender", "g_age", "language")


def group_gap(table: pd.DataFrame, min_n: int = 30) -> list[dict]:
    """Compare the highest FPR with the pooled FPR of the other eligible groups.

    Input is one per_group table at a shared threshold. Return one contrast per
    tied leader (each against its own complement), or none without a comparison.
    Rates and differences are fractions. The fixed-threshold limits assume independent
    clips within each group. Simultaneous coverage protects the choice of highest rate.
    """
    if table.empty:
        return []
    scored_fake = table["n"] - table["n_failed"] - table["n_real_scored"]
    eligible = table[
        table["group"].notna()
        & (table["group"] != "<null>")
        & ~table["small"]
        & (table["n_real_scored"] >= min_n)
        & (scored_fake >= min_n)
    ]
    if len(eligible) < 2:
        return []
    thresholds = eligible["threshold"].unique()
    if len(thresholds) != 1 or not np.isfinite(thresholds[0]):
        raise ValueError("group gap requires a single finite threshold")
    rates = eligible["false_positives"] / eligible["n_real_scored"]
    total_real = int(eligible["n_real_scored"].sum())
    total_fp = int(eligible["false_positives"].sum())
    # Bonferroni over all eligible rates before selecting the worst one. Project the
    # simultaneous Clopper-Pearson limits through the weighted rest-of-groups average.
    n = eligible["n_real_scored"].to_numpy()
    fp = eligible["false_positives"].to_numpy()
    tail = 0.05 / (2 * len(eligible))
    lower = np.where(fp == 0, 0.0, beta.ppf(tail, fp, n - fp + 1))
    upper = np.where(fp == n, 1.0, beta.isf(tail, fp + 1, n - fp))
    gaps = []
    for i in np.flatnonzero(rates == rates.max()):
        row = eligible.iloc[i]
        rest_real = total_real - int(n[i])
        rest_fp = total_fp - int(fp[i])
        others = np.arange(len(n)) != i
        rest_lo = np.average(lower[others], weights=n[others])
        rest_hi = np.average(upper[others], weights=n[others])
        fpr = int(fp[i]) / int(n[i])
        rest_fpr = rest_fp / rest_real
        gaps.append(
            {
                "group": row.group,
                "eligible_groups": len(eligible),
                "false_positives": int(fp[i]),
                "n_real_scored": int(n[i]),
                "rest_false_positives": rest_fp,
                "rest_real_scored": rest_real,
                "fpr": fpr,
                "rest_fpr": rest_fpr,
                "gap": fpr - rest_fpr,
                "fixed_lo": float(lower[i] - rest_hi),
                "fixed_hi": float(upper[i] - rest_lo),
            }
        )
    return gaps
