"""Check full HiDF and FakeAVCeleb gaps with paired source resampling.

uv run scripts/bootstrap_gaps.py --archive <archive> --workers 4

Add --drivers to check HiDF base families and the inclusion of voice clones.
Read only archived scores and manifests. Write aggregate intervals for the published
highest-FPR groups. A run with no local scores is skipped and reported.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from deeptrace_bench.eval.contamination import Verdict, check
from deeptrace_bench.eval.fairness import bootstrap_gaps, simultaneous_bands
from deeptrace_bench.eval.gap_drivers import driver_bands, driver_check
from deeptrace_bench.paths import PUBLISHED_RESULTS_DIR, manifest_path, results_dir
from deeptrace_bench.registry import Registry

DATASETS = {"hidf_video": ("hidf", "base_video"), "fakeavceleb": ("fakeavceleb", "source_person")}
DRAWS = 2000
SEED = 0


def run_one(report: pd.DataFrame, archive: Path, drivers: bool = False) -> list[dict]:
    """Match this exact run to its source metadata without exporting any identifiers."""
    run = report.iloc[0]
    path = archive / "runs" / run.run_id / "items.parquet"
    if not path.exists():
        path = results_dir(run.run_id) / "items.parquet"
    if not path.exists():
        print(f"No local scores for {run.run_id}", flush=True)
        return []
    dataset, _ = DATASETS[run.evalset]
    extra = ["label_audio"] if drivers and dataset == "fakeavceleb" else []
    manifest = pd.read_parquet(
        manifest_path(dataset),
        columns=["item_id", "subject_id", *report.attribute.unique(), *extra],
    )
    items = pd.read_parquet(path).merge(manifest, how="left", on="item_id", validate="one_to_one")
    if len(items) != len(manifest) or items.subject_id.isna().any():
        raise ValueError(f"{run.run_id}: the full manifest is required for aligned draws")
    if drivers:
        return [driver_check(items, report, DRAWS, SEED)]
    result = bootstrap_gaps(items, report, DRAWS, SEED)
    for row in result:
        row["unit"] = DATASETS[run.evalset][1]
    print(f"{run.run_id}: {len(result)} intervals", flush=True)
    return result


def main() -> None:
    """Rebuild the paired uncertainty report from the available full runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--drivers", action="store_true", help="check source and track composition")
    args = parser.parse_args()
    gaps = pd.read_csv(PUBLISHED_RESULTS_DIR / "group_gaps.csv", float_precision="round_trip")
    groups = gaps[gaps.evalset.isin(DATASETS)].groupby("run_id")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(
            partial(run_one, archive=args.archive, drivers=args.drivers), (g for _, g in groups)
        )
        rows = [row for result in results for row in result]
    if not rows:
        raise SystemExit("no matching full runs")
    table = driver_bands(rows) if args.drivers else simultaneous_bands(rows)
    out = PUBLISHED_RESULTS_DIR / ("gap_drivers.csv" if args.drivers else "group_gap_bootstrap.csv")
    # A changed contamination verdict can remove a run from the published grid.
    if out.exists():
        previous = pd.read_csv(out).drop_duplicates("run_id")
        registry = Registry.load()
        for old in previous[~previous.run_id.isin(table.run_id)].itertuples():
            verdict = check(registry.model(old.model), registry.evalset(old.evalset), registry)
            if verdict.verdict != Verdict.CONTAMINATED:
                raise SystemExit(f"missing scores for {old.run_id}, refusing to drop existing runs")
    if table.empty:
        raise SystemExit("missing scores, refusing to drop existing runs")
    table.to_csv(out, index=False)


if __name__ == "__main__":
    main()
