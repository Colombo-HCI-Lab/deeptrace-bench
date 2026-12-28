"""Paired FTCN check on the first aligned window of 64 genuine HiDF videos."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from deeptrace_bench.models.ftcn import FTCNDetector
from deeptrace_bench.paths import (
    PUBLISHED_RESULTS_DIR,
    dataset_dir,
    faces_dir,
    manifest_path,
    store_root,
)
from deeptrace_bench.preprocess.clips import FaceClipLoader
from deeptrace_bench.preprocess.faces import FaceLoader
from deeptrace_bench.registry import Registry


def sample() -> pd.DataFrame:
    """Draw 16 Indian and 16 other clips in each base family before reading scores."""
    items = pd.read_parquet(manifest_path("hidf"))
    real = items[items.label == "real"].sort_values("item_id").copy()
    real["family"] = real.subject_id.str[0]
    real["focus"] = real.g_race == "indian"
    return real.groupby(["family", "focus"]).sample(n=16, random_state=0)


def held_out() -> pd.DataFrame:
    """All remaining Indian f clips plus an equal random sample of unused comparisons."""
    items = pd.read_parquet(manifest_path("hidf"))
    fresh = (
        items[
            items.label.eq("real")
            & items.subject_id.str.startswith("f")
            & ~items.item_id.isin(sample().item_id)
        ]
        .sort_values("item_id")
        .copy()
    )
    fresh["focus"] = fresh.g_race.eq("indian")
    if fresh.focus.sum() != 18:
        raise ValueError("unexpected number of held-out Indian clips")
    return fresh.groupby("focus").sample(n=18, random_state=1).sort_values("item_id")


def variants(clip: np.ndarray) -> dict[str, np.ndarray]:
    """Perturb the same aligned RGB window one property at a time."""

    import cv2

    def jpeg(frame):
        ok, buf = cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]

    return {
        "baseline": clip,
        "half_resolution": np.stack(
            [
                cv2.resize(
                    cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA),
                    (224, 224),
                    interpolation=cv2.INTER_LINEAR,
                )
                for f in clip
            ]
        ),
        "jpeg70": np.stack([jpeg(f) for f in clip]),
        "blur": np.stack([cv2.GaussianBlur(f, (7, 7), 1.2) for f in clip]),
        "darker": np.rint(clip * 0.75).astype(np.uint8),
        "brighter": np.rint(clip * 1.25).clip(0, 255).astype(np.uint8),
    }


def face_variants(clip: np.ndarray) -> dict[str, np.ndarray]:
    """Probe local visibility and temporal cues after alignment to FTCN's template."""
    edits = {
        "baseline": clip,
        "reverse": clip[::-1],
        "freeze": np.repeat(clip[16:17], len(clip), axis=0),
    }
    # Equal-sized bands at the eye and mouth centres and an upper-crop control.
    for name, y in [("upper", 23), ("eyes", 74), ("mouth", 152)]:
        masked = clip.copy()
        masked[:, y - 16 : y + 16, 48:176] = 128
        edits[name] = masked
    return edits


def run(
    items: pd.DataFrame,
    model: FTCNDetector,
    read: Callable[[str], bytes],
    *,
    face: bool = False,
    temporal: bool = False,
    validation: bool = False,
) -> None:
    """Use cached landmarks to hold the face and its alignment fixed."""
    import av
    import cv2

    cv2.setNumThreads(1)
    faces = FaceLoader.from_registry(Registry.load(), model.config)
    loader = FaceClipLoader(faces, model.upstream_dir, min_frames=16)
    loader._setup()
    parts = sorted(faces_dir("hidf", faces.key).glob("part-*.parquet"))
    cache = pd.read_parquet(parts, filters=[("item_id", "in", items.item_id.tolist())])
    out = window_path(face, temporal, validation)
    rng = np.random.default_rng(1)
    out.parent.mkdir(exist_ok=True)
    rows = []
    checks = []
    for row in items.itertuples():
        records = (
            cache[(cache.item_id == row.item_id) & cache.box.notna()]
            .sort_values("frame_index")
            .head(32)
        )
        if len(records) != 32:
            raise ValueError("expected a full first window")
        images = {}
        with av.open(BytesIO(read(row.rel_path))) as video:
            for i, frame in enumerate(video.decode(video=0)):
                images[i] = frame.to_ndarray(format="rgb24")
                if i == records.frame_index.max():
                    break
        crops = loader._crops(images, records.to_dict("records"))
        if len(crops) != 32:
            raise ValueError("incomplete decode")
        if temporal:
            # The upstream aligner also projects auxiliary landmarks through the
            # same window transform. Supply our five points in its unused slots.
            for _, (_, points, auxiliary, _) in crops:
                auxiliary[:5] = points
        projected, aligned = loader._align([c[1] for c in crops], [c[0] for c in crops])
        clip = np.asarray(aligned, dtype=np.uint8)
        if validation:
            versions = {
                "baseline": clip,
                **{f"shuffle_{i}": clip[rng.permutation(len(clip))] for i in range(3)},
            }
        elif temporal:
            from deeptrace_bench.eval.temporal import alignment_check, temporal_variants

            checks.append(
                dict(item_id=row.item_id, family=row.family, **alignment_check(projected[:, :5]))
            )
            versions = temporal_variants(clip, projected[:, :5])
        else:
            versions = (face_variants if face else variants)(clip)
        scores = model.score(np.stack(list(versions.values())))
        rows.append({"item_id": row.item_id, **dict(zip(versions, scores, strict=True))})
        if len(rows) % 8 == 0:
            print(f"{len(rows)} of {len(items)}", flush=True)
    if checks:
        diagnostics = pd.DataFrame(checks)
        print(diagnostics.groupby("family").median(numeric_only=True))
        print("Windows with less fast translation:", (diagnostics.after < diagnostics.before).sum())
        # Check sensitivity of the f-family shuffle contrast to the worst track.
        shared = diagnostics[diagnostics.family.eq("f")]
        kept = shared.drop(shared.before.idxmax()).merge(items[["item_id", "focus"]], on="item_id")
        scores = kept.merge(pd.DataFrame(rows), on="item_id")
        change = (scores.shuffle - scores.baseline).groupby(scores.focus).mean()
        print("Shuffle contrast without the largest jump:", change[True] - change[False])
    pd.DataFrame(rows).to_parquet(out, index=False)


def summarize(items: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Paired changes in P(fake), resampling whole windows within the four sampling cells."""
    data = items[["item_id", "family", "focus"]].merge(windows, on="item_id", validate="one_to_one")
    if (
        len(data) != len(items)
        or not data.groupby(["family", "focus"]).size().eq(16).all()
        or len(data) != 64
    ):
        raise ValueError("expected all four cells with 16 scored windows each")
    temporal = "hold_even" in windows
    if temporal:
        # Average both starting phases within each window, before resampling.
        data["hold"] = (data.hold_even + data.hold_odd) / 2
        data = data.drop(columns=["hold_even", "hold_odd"])
    edits = data.columns.drop(["baseline", "item_id", "family", "focus"])
    scores = data.sort_values(["family", "focus", "item_id"])[["baseline", *edits]].to_numpy(float)
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("invalid FTCN score")
    scores = scores.reshape(2, 2, 16, -1)
    # Compare eye and mouth masks both to the original and to the upper band.
    comparisons = [
        (name, 1 + edits.get_loc("freeze") if name.startswith("freeze_") else 0, j)
        for j, name in enumerate(edits, start=1)
    ]
    if temporal:
        for target, reference in [("jitter", "constant"), ("amplified", "stabilized")]:
            comparisons.append(
                (
                    f"{target}_vs_{reference}",
                    1 + edits.get_loc(reference),
                    1 + edits.get_loc(target),
                )
            )
    masked = "upper" in edits
    if masked:
        upper = 1 + edits.get_loc("upper")
        for name in ("eyes", "mouth"):
            comparisons.append((f"{name}_vs_upper", upper, 1 + edits.get_loc(name)))
    names, references, treatments = zip(*comparisons, strict=True)
    changes = scores[..., treatments] - scores[..., references]
    rng = np.random.default_rng(0)
    indices = rng.integers(16, size=(2000, 2, 2, 16, 1))
    boot = np.take_along_axis(changes[None], indices, axis=3).mean(axis=3)
    if temporal:
        # Control the maximum deviation separately for score changes and interactions.
        centered = boot.mean(axis=2) - changes.mean(axis=(1, 2))
        change_margin = np.quantile(np.abs(centered).max(axis=(1, 2)), 0.95)
    if masked or temporal:
        # One joint margin across families and contrasts for differential responses.
        interactions = boot[:, :, 1] - boot[:, :, 0]
        observed = changes[:, 1].mean(axis=1) - changes[:, 0].mean(axis=1)
        margin = np.quantile(np.abs(interactions - observed).max(axis=(1, 2)), 0.95)
    summaries = []
    for i, family in enumerate(["c", "f"]):
        delta = boot[:, i].mean(axis=1)
        contrast = boot[:, i, 1] - boot[:, i, 0]
        lo, hi = np.quantile(delta, [0.025, 0.975], axis=0)
        diff_lo, diff_hi = np.quantile(contrast, [0.025, 0.975], axis=0)
        means = scores[i].mean(axis=(0, 1))
        extra = {}
        if masked or temporal:
            extra = dict(
                joint_contrast_lo=observed[i] - margin, joint_contrast_hi=observed[i] + margin
            )
        if temporal:
            change = changes[i].mean(axis=(0, 1))
            extra.update(
                joint_change_lo=np.maximum(-1, change - change_margin),
                joint_change_hi=np.minimum(1, change + change_margin),
            )
        summaries.append(
            pd.DataFrame(
                dict(
                    family=family,
                    edit=names,
                    n=32,
                    baseline=means[list(references)],
                    edited=means[list(treatments)],
                    change=changes[i].mean(axis=(0, 1)),
                    change_lo=lo,
                    change_hi=hi,
                    indian_minus_rest=changes[i, 1].mean(0) - changes[i, 0].mean(0),
                    contrast_lo=diff_lo,
                    contrast_hi=diff_hi,
                    **extra,
                )
            )
        )
    return pd.concat(summaries)


def shuffle_check(items: pd.DataFrame, windows: pd.DataFrame) -> dict:
    """Resample clips, averaging permutations within a clip for the validation contrast."""
    data = items[["item_id", "focus"]].merge(windows, on="item_id", validate="one_to_one")
    if len(data) != len(items) or data.focus.nunique() != 2 or data.focus.sum() * 2 != len(data):
        raise ValueError("need complete balanced shuffle groups")
    cols = [col for col in windows.columns if col.startswith("shuffle")]
    if not cols:
        raise ValueError("missing shuffles")
    scores = data.sort_values(["focus", "item_id"])[["baseline", *cols]].to_numpy(float)
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("invalid shuffle scores")
    n = len(data) // 2
    groups = scores.reshape(2, n, -1)
    changes = groups[:, :, 1:].mean(axis=2) - groups[:, :, 0]
    rng = np.random.default_rng(0)
    indices = rng.integers(n, size=(2000, 2, n))
    boot = np.take_along_axis(changes[None], indices, axis=2).mean(axis=2)
    lo, hi = np.quantile(boot[:, 1] - boot[:, 0], [0.025, 0.975])
    return dict(
        n_per_group=n,
        shuffles=len(cols),
        indian_baseline=groups[1, :, 0].mean(),
        indian_shuffled=groups[1, :, 1:].mean(),
        rest_baseline=groups[0, :, 0].mean(),
        rest_shuffled=groups[0, :, 1:].mean(),
        indian_minus_rest=changes[1].mean() - changes[0].mean(),
        lo=lo,
        hi=hi,
    )


def window_path(face: bool, temporal: bool = False, validation: bool = False) -> Path:
    """Keep the experiments separate even though they reuse the same windows."""
    if validation:
        return store_root() / "quality" / "ftcn_shuffle.parquet"
    if temporal:
        return store_root() / "quality" / "ftcn_temporal.parquet"
    return store_root() / "quality" / ("ftcn_face.parquet" if face else "ftcn_windows.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="compute scores on a data worker")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validation", action="store_true", help="check the shuffle contrast on unused f windows"
    )
    mode.add_argument("--temporal", action="store_true", help="test timing and alignment jitter")
    mode.add_argument("--face", action="store_true", help="test masking and temporal edits")
    args = parser.parse_args()
    items = held_out() if args.validation else sample()
    if args.score:
        detector = FTCNDetector(Registry.load().model("ftcn"))
        detector.load("cpu")
        run(
            items,
            detector,
            lambda p: (dataset_dir("hidf") / p).read_bytes(),
            face=args.face,
            temporal=args.temporal,
            validation=args.validation,
        )
    windows = pd.read_parquet(window_path(args.face, args.temporal, args.validation))
    if args.validation:
        pilot = sample().query("family=='f'")
        original = pd.read_parquet(
            window_path(False, True), columns=["item_id", "baseline", "shuffle"]
        )
        reports = [
            dict(sample="pilot", **shuffle_check(pilot, original)),
            dict(sample="validation", **shuffle_check(items, windows)),
        ]
        pd.DataFrame(reports).to_csv(PUBLISHED_RESULTS_DIR / "ftcn_shuffle.csv", index=False)
        raise SystemExit(0)
    filename = "ftcn_face.csv" if args.face else "ftcn_quality.csv"
    if args.temporal:
        filename = "ftcn_temporal.csv"
    summarize(items, windows).to_csv(PUBLISHED_RESULTS_DIR / filename, index=False)
