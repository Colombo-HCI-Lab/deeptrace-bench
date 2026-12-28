"""Report false-alarm gaps from the published aggregate tables, including older runs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .metrics import FAIRNESS_ATTRIBUTES, group_gap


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
