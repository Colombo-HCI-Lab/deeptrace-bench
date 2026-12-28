"""Measure original video files on a data worker, or analyse their cached measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from deeptrace_bench.eval import temporal
from deeptrace_bench.eval.face_conditions import BLOCKS
from deeptrace_bench.eval.face_conditions import measure as measure_face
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


def with_faces(
    clips: pd.DataFrame, dataset: str, measure: bool, *, consecutive: bool = False
) -> pd.DataFrame:
    """Attach private measurements from uniform or consecutive detections."""
    kind = "temporal" if consecutive else "face"
    extract = temporal.measure if consecutive else measure_face
    path = store_root() / "quality" / f"{kind}_{dataset}.parquet"
    if measure:
        from deeptrace_bench.preprocess.faces import FaceLoader
        from deeptrace_bench.registry import Registry

        registry = Registry.load()
        loader = FaceLoader.from_registry(
            registry, registry.model("ftcn" if consecutive else "gend")
        )
        rows = []
        try:
            for _, row in clips.iterrows():
                _, records = loader.detections(row)
                track = pd.DataFrame(records)
                if track.frame_index.duplicated().any():
                    raise ValueError("duplicate detections in face cache")
                data = (dataset_dir(dataset) / row.rel_path).read_bytes()
                rows.append(dict(item_id=row.item_id, **extract(data, track)))
        finally:
            loader.close()
        pd.DataFrame(rows).to_parquet(path, index=False)
    features = pd.read_parquet(path).rename(
        columns={"sharpness": "face_sharpness", "contrast": "face_contrast"}
    )
    result = clips.merge(features, on="item_id", how="left", validate="one_to_one")
    counts = ["frames_used", "pairs"] if consecutive else ["sampled", "detected", "usable"]
    if result[counts].isna().any().any():
        raise ValueError("missing face measurements")
    print(dataset, result[counts].sum().to_dict())
    return result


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


def compare(clips, runs, family, size, face=False, consecutive=False):
    """Within one recording format, use the same scored clips for each model."""
    models = runs.model.tolist()
    same = clips[clips.width.eq(size) & clips.height.eq(size) & clips.codec.eq("h264")]
    complete = same.dropna(subset=models)
    if not same[models].count().eq(len(complete)).all():
        raise ValueError("detectors differ in coverage")
    columns = [name for block in BLOCKS.values() for name in block] if face else FEATURES
    if consecutive:
        columns = temporal.TRACK + temporal.PIXELS
    if complete[columns].isna().any().any():
        raise ValueError("incomplete measurements on scored originals")
    means = complete.groupby("focus")[columns].mean().T
    print(family, means.T.round(4).to_string())
    focus = complete.focus.to_numpy(bool)
    y = complete[models].to_numpy(float)
    counts = dict(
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
    )
    blocks = {"recording": FEATURES}
    if face:
        blocks = {**BLOCKS, "all_faces": columns, "faces_and_recording": columns + FEATURES}
    if consecutive:
        blocks = {"landmarks": temporal.TRACK, "pixels": temporal.PIXELS, "combined": columns}
    results = []
    for block, names in blocks.items():
        estimates = adjusted_gaps(
            complete[names].to_numpy(float), focus, y, report_failures=face or consecutive
        )
        results.append(pd.DataFrame(dict(**counts, block=block, **estimates)))
    summary = pd.DataFrame(
        dict(
            family=family,
            pixels=size,
            measure=columns,
            group_n=focus.sum(),
            rest_n=(~focus).sum(),
            group_mean=means[True].values,
            rest_mean=means[False].values,
        )
    )
    if consecutive:
        from sklearn.metrics import roc_auc_score

        for model in models:
            # Probability of a higher value for a false alarm than a correct rejection.
            summary[model + "_rank"] = [
                roc_auc_score(complete[model], complete[col]) for col in columns
            ]
    return pd.concat(results), summary


def jitter_strata(clips: pd.DataFrame) -> pd.DataFrame:
    """Check FTCN across sources within pooled quintiles of fast landmark translation."""
    side = clips.family
    sample = clips.loc[
        clips.codec.eq("h264")
        & clips.width.eq(clips.height)
        & ((side.eq("c") & clips.width.eq(512)) | (side.eq("f") & clips.width.eq(224)))
    ].copy()
    if sample.ftcn.isna().any():
        raise ValueError("FTCN coverage changed")
    sample["quintile"] = 1 + pd.qcut(sample.translation_jitter, 5, labels=False)
    strata = sample.groupby(["quintile", "family"]).agg(
        clips=("ftcn", "size"),
        false_positives=("ftcn", "sum"),
        fpr=("ftcn", "mean"),
        median_translation=("translation_jitter", "median"),
    )
    if len(strata) != 10:
        raise ValueError("missing common support for jitter comparison")
    return strata.reset_index()


def main():
    """Regenerate the five exploratory comparisons and the overlap check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--measure", action="store_true", help="read originals on a data worker")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--temporal", action="store_true", help="measure consecutive HiDF frames")
    mode.add_argument("--face", action="store_true", help="analyse face conditions")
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
    if args.face:
        h = with_faces(h, "hidf", args.measure)
        f = with_faces(f, "fakeavceleb", args.measure)
    if args.temporal:
        h = with_faces(h, "hidf", args.measure, consecutive=True)
        # Only transfer measurements to an exact file match, retaining its own
        # labels, scores and threshold for each FakeAVCeleb comparison.
        mapping = match.set_index("item_id_f").item_id_h
        f = f[f.shared].copy()
        by_item = h.set_index("item_id")
        for col in temporal.TRACK + temporal.PIXELS:
            f[col] = f.item_id.map(mapping).map(by_item[col])
    reports, summaries = zip(
        compare(h[h.family.eq("c")], hr, "c", 512, args.face, args.temporal),
        compare(h[h.family.eq("f")], hr, "f", 224, args.face, args.temporal),
        compare(f, fr, "shared" if args.temporal else "original", 224, args.face, args.temporal),
        strict=True,
    )
    table = pd.concat(reports)
    if args.temporal:
        jitter_strata(h).to_csv(PUBLISHED_RESULTS_DIR / "ftcn_jitter.csv", index=False)
    if args.face or args.temporal:
        kind = "temporal" if args.temporal else "face"
        table.to_csv(PUBLISHED_RESULTS_DIR / f"{kind}_conditions.csv", index=False)
        pd.concat(summaries).to_csv(PUBLISHED_RESULTS_DIR / f"{kind}_measures.csv", index=False)
    else:
        table.drop(columns="block").to_csv(
            PUBLISHED_RESULTS_DIR / "picture_conditions.csv", index=False
        )


if __name__ == "__main__":
    main()
