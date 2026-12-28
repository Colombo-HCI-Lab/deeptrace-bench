"""Measure original video files on a data worker, or analyse their cached measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from deeptrace_bench.eval.quality import adjusted_gaps, measurements
from deeptrace_bench.eval.shortcut import PICTURE
from deeptrace_bench.paths import (
    PUBLISHED_RESULTS_DIR,
    dataset_dir,
    manifest_path,
    results_dir,
    store_root,
)

FEATURES = ["frames", "fps", "bits_per_pixel", *PICTURE]


def originals(dataset: str, measure: bool) -> pd.DataFrame:
    """Exclude edited tracks, including unchanged pictures paired with cloned speech."""
    manifest = pd.read_parquet(manifest_path(dataset))
    real = manifest[manifest.label.eq("real")].sort_values("item_id")
    path = store_root() / "quality" / f"{dataset}.parquet"
    if measure:
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame(
            [
                {
                    "item_id": row.item_id,
                    **measurements((dataset_dir(dataset) / row.rel_path).read_bytes()),
                }
                for row in real.itertuples()
            ]
        ).to_parquet(path, index=False)
    data = pd.read_parquet(path)
    clips = real.merge(data, on="item_id", validate="one_to_one")
    if len(clips) != len(real) or not clips.subject_id.is_unique:
        raise ValueError("expected measurements for one original per source")
    return clips


def attach_flags(clips, runs, archive):
    """Check scored originals and join each detector at its published full-run threshold."""
    for r in runs.itertuples():
        path = archive / "runs" / r.run_id / "items.parquet"
        scores = pd.read_parquet(path if path.exists() else results_dir(r.run_id) / "items.parquet")
        scored = scores[scores.status.eq("ok") & scores.label.eq("real")].set_index("item_id")
        if len(scored) != r.n_real_scored + r.rest_real_scored or scored.score.isna().any():
            raise ValueError(f"{r.run_id} disagrees with published scored counts")
        if not clips.item_id.isin(scores.item_id).all():
            raise ValueError(f"{r.run_id} is missing originals")
        values = clips.item_id.map(scored.score)
        clips[r.model] = values.ge(r.threshold).where(values.notna()).astype(float)


def compare(clips, runs, family, size):
    """Within one recording format, use the same scored clips for each model."""
    models = runs.model.tolist()
    same = clips[clips.width.eq(size) & clips.height.eq(size) & clips.codec.eq("h264")]
    complete = same.dropna(subset=models)
    if not same[models].count().eq(len(complete)).all():
        raise ValueError("detectors differ in coverage")
    print(family, complete.groupby("focus")[FEATURES].mean().round(3).to_string())
    focus = complete.focus.to_numpy(bool)
    y = complete[models].to_numpy(float)
    estimates = adjusted_gaps(complete[FEATURES].to_numpy(float), focus, y)
    return pd.DataFrame(
        dict(
            run_id=runs.run_id.to_numpy(),
            model=models,
            family=family,
            pixels=size,
            excluded_format=len(clips) - len(same),
            failed=len(same) - len(complete),
            group_n=focus.sum(),
            rest_n=(~focus).sum(),
            group_fp=y[focus].sum(0).astype(int),
            rest_fp=y[~focus].sum(0).astype(int),
            **estimates,
        )
    )


def main():
    """Regenerate the five exploratory comparisons and the overlap check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--measure", action="store_true", help="read originals on a data worker")
    args = parser.parse_args()
    h = originals("hidf", args.measure)
    f = originals("fakeavceleb", args.measure)
    h["focus"] = h.g_race.eq("indian")
    f["focus"] = f.g_ethnicity.eq("south_asian")
    h["family"] = h.subject_id.str[0]
    match = h.merge(
        f, on=["width", "height", "codec", *FEATURES], validate="one_to_one", suffixes=("_h", "_f")
    )
    if args.measure:
        # Check the file matches independently of the decoder and frame statistics.
        by_file = h.merge(f, on=["file_bytes", "crc"], validate="one_to_one", suffixes=("_h", "_f"))
        if set(zip(by_file.item_id_h, by_file.item_id_f, strict=True)) != set(
            zip(match.item_id_h, match.item_id_f, strict=True)
        ):
            raise ValueError("file checksums disagree with the picture match")
    if match.empty or set(match.item_id_h) != set(h.loc[h.family.eq("f"), "item_id"]):
        raise ValueError("matched originals disagree with the HiDF f family")
    f["shared"] = f.item_id.isin(match.item_id_f)
    print(pd.crosstab(match.g_race, match.g_ethnicity))
    gaps = pd.read_csv(PUBLISHED_RESULTS_DIR / "group_gaps.csv", float_precision="round_trip")
    hr = gaps[
        gaps.evalset.eq("hidf_video")
        & gaps.attribute.eq("g_race")
        & gaps.model.isin(["gend", "forensics_adapter", "ftcn"])
    ]
    fr = gaps[
        gaps.evalset.eq("fakeavceleb")
        & gaps.attribute.eq("g_ethnicity")
        & gaps.model.isin(["effort", "npr"])
    ]
    if len(hr) != 3 or len(fr) != 2:
        raise ValueError("missing original comparisons")
    attach_flags(h, hr, args.archive)
    attach_flags(f, fr, args.archive)
    print(f.groupby(["shared", "focus"])[fr.model.tolist()].agg(["sum", "count"]))
    table = pd.concat(
        [
            compare(h[h.family.eq("c")], hr, "c", 512),
            compare(h[h.family.eq("f")], hr, "f", 224),
            compare(f, fr, "original", 224),
        ]
    )
    table.to_csv(PUBLISHED_RESULTS_DIR / "picture_conditions.csv", index=False)


if __name__ == "__main__":
    main()
