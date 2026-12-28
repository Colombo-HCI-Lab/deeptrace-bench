"""Check frame counts and face detections on the three HiDF Indian-group findings.

uv run scripts/hidf_face_checks.py --archive <archive>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deeptrace_bench.eval.gap_drivers import standardized_gap
from deeptrace_bench.paths import PUBLISHED_RESULTS_DIR, faces_dir, manifest_path, results_dir
from deeptrace_bench.preprocess.faces import FaceLoader
from deeptrace_bench.registry import Registry


def check(real: pd.DataFrame, cache: Path) -> dict:
    """Describe the two base families and compare clips in shared strata only."""
    frames = pd.read_parquet(
        sorted(cache.glob("part-*.parquet")),
        columns=["item_id", "frame_index", "n_frames", "box", "pad", "det_score"],
    )
    if frames.duplicated(["item_id", "frame_index"]).any():
        raise ValueError("duplicate detections")
    found = frames.loc[frames.box.notna() & frames.item_id.isin(real.item_id)].copy()
    boxes = np.stack(found.box)
    found["width"] = boxes[:, 2] - boxes[:, 0]
    stats = found.groupby("item_id").agg(
        frames=("n_frames", "first"),
        width=("width", "median"),
        confidence=("det_score", "mean"),
        padding=("pad", "max"),
    )
    clips = real.join(stats, on="item_id", validate="one_to_one")
    if clips.width.isna().any():
        raise ValueError("incomplete face cache")
    clips["family"] = clips.subject_id.str[0]
    clips["width_bin"] = pd.qcut(clips.width, 5)
    clips["confidence_bin"] = pd.qcut(clips.confidence, 5)
    clips["retry"] = clips.padding.gt(0)
    result = {}
    for family, group in clips.groupby("family"):
        result[family + "_median_frames"] = group.frames.median()
        result[family + "_median_width"] = group.width.median()
        result[family + "_retry_rate"] = group.retry.mean()
    for name, cols in [
        ("exact_frames", ["frames"]),
        ("detection", ["family", "width_bin", "confidence_bin", "retry"]),
    ]:
        result[name + "_n"], result[name + "_gap"] = standardized_gap(clips, cols)
    return result


def main() -> None:
    """Reproduce aggregate checks from scores and face caches, without reading media."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    registry = Registry.load()
    gaps = pd.read_csv(PUBLISHED_RESULTS_DIR / "group_gaps.csv", float_precision="round_trip")
    manifest = pd.read_parquet(manifest_path("hidf"), columns=["item_id", "subject_id", "g_race"])
    rows = []
    for model in ("forensics_adapter", "ftcn", "gend"):
        (run,) = gaps[
            (gaps.evalset == "hidf_video") & (gaps.model == model) & (gaps.group == "indian")
        ].itertuples()
        path = args.archive / "runs" / run.run_id / "items.parquet"
        scores = pd.read_parquet(
            path if path.exists() else results_dir(run.run_id) / "items.parquet"
        )
        real = scores[(scores.label == "real") & (scores.status == "ok")].merge(
            manifest, on="item_id", validate="one_to_one"
        )
        real["focus"] = real.g_race.eq("indian")
        real["flag"] = real.score.ge(run.threshold)
        if (
            len(real) != run.n_real_scored + run.rest_real_scored
            or real.focus.sum() != run.n_real_scored
        ):
            raise ValueError("scored counts disagree with the published run")
        loader = FaceLoader.from_registry(registry, registry.model(model))
        rows.append(
            dict(run_id=run.run_id, model=model, **check(real, faces_dir("hidf", loader.key)))
        )
    pd.DataFrame(rows).to_csv(PUBLISHED_RESULTS_DIR / "hidf_face_checks.csv", index=False)


if __name__ == "__main__":
    main()
