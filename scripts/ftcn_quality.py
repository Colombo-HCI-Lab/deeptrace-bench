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
    items: pd.DataFrame, model: FTCNDetector, read: Callable[[str], bytes], *, face: bool = False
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
    out = window_path(face)
    out.parent.mkdir(exist_ok=True)
    rows = []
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
        _, aligned = loader._align([c[1] for c in crops], [c[0] for c in crops])
        versions = (face_variants if face else variants)(np.asarray(aligned, dtype=np.uint8))
        scores = model.score(np.stack(list(versions.values())))
        rows.append({"item_id": row.item_id, **dict(zip(versions, scores, strict=True))})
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
    edits = windows.columns.drop(["baseline", "item_id"])
    scores = data.sort_values(["family", "focus", "item_id"])[["baseline", *edits]].to_numpy(float)
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("invalid FTCN score")
    scores = scores.reshape(2, 2, 16, -1)
    # Compare eye and mouth masks both to the original and to the upper band.
    comparisons = [(name, 0, j) for j, name in enumerate(edits, start=1)]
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
    if masked:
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
        if masked:
            extra = dict(
                joint_contrast_lo=observed[i] - margin, joint_contrast_hi=observed[i] + margin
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


def window_path(face: bool) -> Path:
    """Keep the two experiments separate even though they reuse the same windows."""
    return store_root() / "quality" / ("ftcn_face.parquet" if face else "ftcn_windows.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="compute scores on a data worker")
    parser.add_argument("--face", action="store_true", help="test masking and temporal edits")
    args = parser.parse_args()
    items = sample()
    if args.score:
        detector = FTCNDetector(Registry.load().model("ftcn"))
        detector.load("cpu")
        run(items, detector, lambda p: (dataset_dir("hidf") / p).read_bytes(), face=args.face)
    windows = pd.read_parquet(window_path(args.face))
    filename = "ftcn_face.csv" if args.face else "ftcn_quality.csv"
    summarize(items, windows).to_csv(PUBLISHED_RESULTS_DIR / filename, index=False)
