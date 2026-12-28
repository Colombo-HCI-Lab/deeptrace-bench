"""Report false-alarm gaps from the published aggregate tables, including older runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import FAIRNESS_ATTRIBUTES, eer, group_gap


def _possible_real_counts(row: dict) -> list[int]:
    """Recover scored class sizes consistent with the published errors and accuracy."""
    real, fake, failed = row["n_real"], row["n_fake"], row["n_failed"]
    if not failed:
        return [real]
    scored = real + fake - failed
    errors = (1 - row["acc"]) * scored
    possible = []
    for n in range(max(1, real - failed), min(real, scored - 1) + 1):
        fp, fn = row["fpr"] * n, row["fnr"] * (scored - n)
        # Allow only floating-point roundoff around integer error counts.
        if max(abs(fp - round(fp)), abs(fn - round(fn)), abs(fp + fn - errors)) < 1e-7:
            possible.append(n)
    return possible


def _legacy_counts(table: pd.DataFrame, overall: dict) -> pd.DataFrame:
    """Resolve a single ambiguous group from the overall total. Never guess a count."""
    counts = [_possible_real_counts(row) for row in table.to_dict("records")]
    ambiguous = [i for i, options in enumerate(counts) if len(options) > 1]
    if len(ambiguous) == 1:
        i = ambiguous[0]
        known = sum(options[0] for options in counts if len(options) == 1)
        totals = _possible_real_counts(overall)
        counts[i] = [n for n in counts[i] if known + n in totals]
    if any(len(options) != 1 for options in counts):
        raise ValueError("cannot recover exact group counts, re-evaluate the saved scores")
    n_real = [options[0] for options in counts]
    recovered = table.assign(
        n_real_scored=n_real,
        false_positives=(table["fpr"] * n_real).round().astype(int),
    )
    if (
        sum(n_real) not in _possible_real_counts(overall)
        or abs(recovered["false_positives"].sum() - overall["fpr"] * sum(n_real)) > 1e-7
    ):
        raise ValueError("group counts disagree with overall false positives")
    return recovered


def published_gaps(runs: list[dict], root: Path, min_n: int) -> pd.DataFrame:
    """One row per highest-FPR group for each attribute in the current published runs."""
    rows = []
    for run in runs:
        directory = root / run["run_id"]
        if not (directory / "summary.json").exists():
            continue
        summary = json.loads((directory / "summary.json").read_text())
        overall = summary["overall"]
        for attribute in FAIRNESS_ATTRIBUTES:
            path = directory / f"by_{attribute}.csv"
            if not path.exists():
                continue
            table = pd.read_csv(path, float_precision="round_trip")
            if len(table[~table["small"] & (table["group"] != "<null>")]) < 2:
                continue
            if "n_real_scored" not in table:
                try:
                    table = _legacy_counts(table, overall)
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
            if not table["threshold"].eq(overall["threshold"]).all():
                raise ValueError(f"{path}: threshold differs from overall EER threshold")
            for gap in group_gap(table, min_n):
                rows.append(
                    {
                        **{k: run[k] for k in ("run_id", "model", "evalset", "pairing", "verdict")},
                        "attribute": attribute,
                        "threshold": overall["threshold"],
                        **gap,
                    }
                )
    return pd.DataFrame(rows)


def _contrasts(group: np.ndarray, weights: np.ndarray, flagged: np.ndarray) -> np.ndarray:
    """Signed FPR difference for every named group against the other groups pooled."""
    n = np.bincount(group, weights)
    fp = np.bincount(group, weights * flagged)
    if len(n) < 2 or (n == 0).any():
        raise ValueError("empty group in source resample")
    return fp / n - (fp.sum() - fp) / (n.sum() - n)


def bootstrap_gaps(items: pd.DataFrame, report: pd.DataFrame, draws: int, seed: int) -> list[dict]:
    """Resample each base with its edits and refit the overall EER threshold on every draw."""
    if items["subject_id"].isna().any():
        raise ValueError("missing source identifiers")
    source, sources = pd.factorize(items["subject_id"], sort=True)
    ok = items["status"].eq("ok").to_numpy()
    source = source[ok]
    scores = items.loc[ok, "score"].to_numpy(float)
    fake = items.loc[ok, "label"].eq("fake").to_numpy(int)
    real = fake == 0
    threshold = eer(fake, scores)[1]
    if not report.threshold.eq(threshold).all():
        raise ValueError("saved scores do not reproduce the published threshold")
    attributes = {}
    for attr, leaders in report.groupby("attribute"):
        group, names = pd.factorize(items.loc[ok, attr].to_numpy()[real], sort=True)
        # On these full sets every real clip belongs to an eligible group.
        if (group < 0).any() or not leaders.eligible_groups.eq(len(names)).all():
            raise ValueError(f"{attr}: incomplete group coverage")
        observed = _contrasts(group, np.ones(real.sum()), scores[real] >= threshold)
        for row in leaders.itertuples():
            if abs(observed[list(names).index(row.group)] - row.gap) > 1e-12:
                raise ValueError(f"{attr}: scores do not reproduce the published gap")
        attributes[attr] = (group, observed, np.empty((draws, len(names))))

    rng = np.random.default_rng(seed)
    for b in range(draws):
        picked = rng.integers(len(sources), size=len(sources))
        weights = np.bincount(picked, minlength=len(sources))[source]
        # Use the same ROC tie handling and threshold as the original evaluation.
        cut = eer(np.repeat(fake, weights), np.repeat(scores, weights))[1]
        flagged = scores[real] >= cut
        for group, _, samples in attributes.values():
            samples[b] = _contrasts(group, weights[real], flagged)

    rows = []
    for row in report.itertuples():
        _, observed, samples = attributes[row.attribute]
        # Simultaneous over the possible winners, including groups that lost here.
        errors = np.abs(samples - observed).max(axis=1)
        radius = np.quantile(errors, 0.95, method="higher")
        if not np.isfinite(radius) or radius == 0:
            raise ValueError("degenerate bootstrap")
        rows.append(
            {
                "run_id": row.run_id,
                "model": row.model,
                "evalset": row.evalset,
                "attribute": row.attribute,
                "group": row.group,
                "gap": row.gap,
                "errors": errors,
                "sources": len(sources),
                "draws": draws,
                "bootstrap_lo": max(-1.0, row.gap - radius),
                "bootstrap_hi": min(1.0, row.gap + radius),
            }
        )
    return rows


def simultaneous_bands(rows: list[dict]) -> pd.DataFrame:
    """Extend the max-error band across detectors sharing each set and attribute.

    Each draw must use identical ordered source IDs and the same seed for all
    the detectors on one set. Only aggregate limits leave this function.
    """
    table = pd.DataFrame(rows)
    for _, part in table.groupby(["evalset", "attribute"]):
        errors = np.maximum.reduce(part.errors.tolist())
        radius = np.quantile(errors, 0.95, method="higher")
        table.loc[part.index, "detectors"] = part.run_id.nunique()
        table.loc[part.index, "joint_lo"] = (part.gap - radius).clip(lower=-1)
        table.loc[part.index, "joint_hi"] = (part.gap + radius).clip(upper=1)
    table["detectors"] = table.detectors.astype(int)
    return table.drop(columns="errors")
