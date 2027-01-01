"""Paired sharing simulations on two fixed, non-commercial research evalsets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import av
import numpy as np
import pandas as pd
import soxr

from deeptrace_bench.eval.contamination import Verdict, check
from deeptrace_bench.evalset import load_items
from deeptrace_bench.fetch import locked_hashes, sha256_file
from deeptrace_bench.manifest import content_hash
from deeptrace_bench.models.base import load_detector, set_tf32
from deeptrace_bench.paths import (
    PUBLISHED_RESULTS_DIR,
    dataset_dir,
    namespace,
    store_root,
    weights_dir,
)
from deeptrace_bench.preprocess import PreprocessError
from deeptrace_bench.preprocess.audio import load_audio
from deeptrace_bench.registry import Registry
from deeptrace_bench.runs import config_hash
from deeptrace_bench.score import build_loader

MODELS = {"urdu_csalt": "aasist", "hidf_video": "xception"}
COMMON = ("original", "control", "compressed", "twice")
AUDIO = (*COMMON, "narrow", "snr20", "snr10")
VIDEO = (*COMMON, "half")


def rank(key: str) -> str:
    """Order sources and recordings independently of file order and detector scores."""
    return hashlib.sha256(f"sharing-v1:{key}".encode()).hexdigest()


def split(items: pd.DataFrame, audio: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Disjoint genuine calibration sources and paired evaluation panel."""
    if items.subject_id.isna().any() or items.item_id.duplicated().any():
        raise ValueError("missing source or duplicate recording")
    real = items[items.label == "real"]
    if not audio:
        real = real[real.g_race == "indian"]
    sources = sorted(real.subject_id.unique(), key=rank)
    if len(sources) != (17 if audio else 90):
        raise ValueError("unexpected source count")
    n = 5 if audio else 40
    calibration = real[real.subject_id.isin(sources[:n])]
    panel = items[items.subject_id.isin(sources[n:])]
    if audio:

        def take(frame, count):
            ordered = frame.loc[frame.item_id.map(rank).sort_values().index]
            return ordered.groupby("subject_id").head(count)

        calibration = take(calibration, 40)
        panel = pd.concat(
            [
                take(panel[panel.label == "real"], 10),
                *(take(panel[panel.method == m], 5) for m in ("vits", "tacotron")),
            ]
        )
    sizes = panel.groupby(["subject_id", "label"]).size()
    if (
        len(calibration) != (200 if audio else 40)
        or len(sizes) != 2 * (len(sources) - n)
        or not sizes.eq(10 if audio else 1).all()
    ):
        raise ValueError("incomplete panel")
    return calibration.sort_values("item_id"), panel.sort_values("item_id")


def add_noise(signal: np.ndarray, key: str, snr: int) -> np.ndarray:
    """Scale one Gaussian realization to full-clip RMS before encoding."""
    noise = np.random.default_rng(int(rank(key), 16)).standard_normal(len(signal))
    gain = np.linalg.norm(signal) / np.linalg.norm(noise) * 10 ** (-snr / 20)
    return (signal + gain * noise).astype(np.float32)


def opus(signal: np.ndarray, target: Path, kbps: int) -> None:
    """One mono Opus pass in Ogg, including the encoder's final partial frame."""
    with av.open(str(target), "w", format="ogg") as output:
        stream = output.add_stream("libopus", rate=16000)
        stream.layout = "mono"
        stream.bit_rate = kbps * 1000
        stream.options = {"vbr": "off", "frame_duration": "20", "application": "audio"}
        frame = av.AudioFrame.from_ndarray(signal[None, :], format="flt", layout="mono")
        frame.sample_rate = 16000
        for packet in stream.encode(frame):
            output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def h264(source: Path, target: Path, crf: int, half: bool = False) -> None:
    """Transcode every picture at the source's average rate, omitting sound."""
    with av.open(str(source)) as src, av.open(str(target), "w") as dst:
        video = src.streams.video[0]
        out = dst.add_stream("libx264", rate=video.average_rate)
        divisor = 4 if half else 2
        out.width = video.width // divisor * 2
        out.height = video.height // divisor * 2
        out.pix_fmt = "yuv420p"
        out.thread_count = 1
        out.options = {"crf": str(crf), "preset": "veryfast"}
        for index, frame in enumerate(src.decode(video)):
            resized = frame.reformat(
                width=out.width, height=out.height, format="yuv420p", interpolation="BILINEAR"
            )
            resized.pts = index
            resized.time_base = 1 / video.average_rate
            resized.pict_type = 0
            for packet in out.encode(resized):
                dst.mux(packet)
        for packet in out.encode():
            dst.mux(packet)


def transform(source: Path, target: Path, key: str, condition: str, audio: bool) -> None:
    """Build from the original, except for the second pass through the low-quality codec."""
    if condition not in (AUDIO if audio else VIDEO)[1:]:
        raise ValueError("unknown transformation")
    low = condition in ("compressed", "twice")
    if audio:
        signal = load_audio(source)
        if condition == "narrow":
            signal = soxr.resample(soxr.resample(signal, 16000, 8000), 8000, 16000)[: len(signal)]
        elif condition.startswith("snr"):
            signal = add_noise(signal, key, int(condition[3:]))
        opus(signal, target, 12 if low else 32)
    else:
        h264(source, target, 36 if low else 18, condition == "half")


def measure(items, conditions, directory, loader, detector):
    """Use a fresh variant id even for the baseline so no previous face cache can leak in."""
    rows = []
    audio = items.modality.iloc[0] == "audio"
    suffix = ".ogg" if audio else ".mp4"
    for _, item in items.iterrows():
        source = dataset_dir(item.dataset) / item.rel_path
        with TemporaryDirectory(dir=directory) as work:
            for condition in conditions:
                variant = item.copy()
                variant["dataset"] = directory.name
                variant["item_id"] = f"{condition}/{item.item_id}"
                target = source if condition == "original" else Path(work) / (condition + suffix)
                variant["rel_path"] = str(target.resolve())
                score = np.nan
                status = "ok"
                try:
                    if condition != "original":
                        parent = (
                            Path(work) / ("compressed" + suffix) if condition == "twice" else source
                        )
                        transform(parent, target, item.item_id, condition, audio)
                    inputs = loader(variant)
                    score = float(np.mean(np.asarray(detector.score(inputs), dtype=np.float64)))
                    if not np.isfinite(score):
                        status = "nonfinite"
                except PreprocessError as exc:
                    status = exc.reason
                except av.error.FFmpegError:
                    status = "codec_error"
                rows.append(
                    dict(
                        item_id=item.item_id,
                        variant=variant.item_id,
                        condition=condition,
                        score=score if status == "ok" else np.nan,
                        status=status,
                    )
                )
    return pd.DataFrame(rows)


def align(items, scores, conditions):
    """Require a one-to-one mapping for every expected recording and condition, failures too."""
    expected = pd.MultiIndex.from_product([items.item_id, conditions])
    seen = pd.MultiIndex.from_frame(scores[["item_id", "condition"]])
    if (
        not seen.is_unique
        or not expected.is_unique
        or not seen.sort_values().equals(expected.sort_values())
        or not scores.variant.eq(scores.condition + "/" + scores.item_id).all()
        or scores.status.isna().any()
        or not scores.status.eq("ok").eq(np.isfinite(scores.score)).all()
    ):
        raise ValueError("invalid variant mapping or score")
    return scores.pivot(index="item_id", columns="condition", values="score").loc[items.item_id]


def cutoff(scores):
    """Use strict > so ties are never split at the 5% calibration budget."""
    valid = np.sort(scores.dropna())
    if len(valid) < 30:
        raise ValueError("insufficient calibration scores")
    return float(valid[-1 - len(valid) // 20])


def paired(before, after, groups, threshold):
    """Cluster bootstrap of paired changes, conditional on one frozen cutoff."""
    valid = np.isfinite(before) & np.isfinite(after)
    old, new = before > threshold, after > threshold
    lost, gained = valid & old & ~new, valid & ~old & new
    failure = np.isnan(after).astype(int) - np.isnan(before)
    codes, names = pd.factorize(np.asarray(groups))
    counts = np.column_stack(
        [np.bincount(codes, weights=x) for x in (valid, lost, gained, failure, np.ones(len(valid)))]
    )
    draws = np.random.default_rng(4).integers(len(names), size=(2000, len(names)))
    n, down, up, diff, total = counts[draws].sum(axis=1).T

    def estimate(value, denominator, samples, sizes):
        if not denominator:
            return None
        ratios = samples[sizes > 0] / sizes[sizes > 0]
        return [float(value / denominator), *np.quantile(ratios, [0.025, 0.975]).tolist()]

    return dict(
        n=len(valid),
        sources=len(names),
        paired=int(valid.sum()),
        before_positive=int((old & valid).sum()),
        after_positive=int((new & valid).sum()),
        to_real=int(lost.sum()),
        to_fake=int(gained.sum()),
        failed_before=int(np.isnan(before).sum()),
        failed_after=int(np.isnan(after).sum()),
        new_failures=int((failure == 1).sum()),
        recovered=int((failure == -1).sum()),
        flip=estimate((lost | gained).sum(), valid.sum(), down + up, n),
        positive_change=estimate(gained.sum() - lost.sum(), valid.sum(), up - down, n),
        failure_change=estimate(failure.sum(), len(valid), diff, total),
    )


def summarize(panel, wide, conditions, threshold):
    """Both labels separately, adding the two known Urdu generators."""
    groups = {"real": panel.label == "real", "fake": panel.label == "fake"}
    if conditions == AUDIO:
        groups.update({m: panel.method == m for m in ("vits", "tacotron")})
    rows = []
    for name, mask in groups.items():
        subset = panel[mask]
        values = wide.loc[subset.item_id]
        for i, condition in enumerate(conditions[1:]):
            references = ["original", "control"] if i else ["original"]
            if condition == "twice":
                references.append("compressed")
            for ref in references:
                stats = paired(
                    values[ref].to_numpy(),
                    values[condition].to_numpy(),
                    subset.subject_id,
                    threshold,
                )
                rows.append(dict(group=name, reference=ref, condition=condition, **stats))
    return rows


def run(ev: str, device: str) -> dict:
    """Score one fixed panel in a private directory and return only aggregates."""
    if namespace():
        raise ValueError("requires full manifests outside the smoke namespace")
    registry = Registry.load()
    config = registry.evalset(ev)
    model = registry.model(MODELS[ev])
    if check(model, config, registry).verdict != Verdict.CLEAN:
        raise ValueError("requires a clean pair")
    audio = ev == "urdu_csalt"
    conditions = AUDIO if audio else VIDEO
    items = load_items(config)
    dataset = config.components[0].dataset
    manifest = json.loads((PUBLISHED_RESULTS_DIR / "manifests" / f"{dataset}.json").read_text())
    if content_hash(items) != manifest["content_hash"]:
        raise ValueError("unexpected manifest")
    calibration, panel = split(items, audio)
    parity = json.loads((PUBLISHED_RESULTS_DIR / "parity" / f"{model.id}.json").read_text())
    if (
        not parity["passed"]
        or parity["upstream"]["commit"] != model.upstream.commit
        or parity["weights_sha256"] != locked_hashes(model.id)
    ):
        raise ValueError("parity record mismatch")
    owners = [model] if audio else [model, registry.face_detector()]
    weights = {o.id: locked_hashes(o.id) for o in owners}
    for owner in owners:
        for spec in owner.weights:
            if sha256_file(weights_dir(owner.id) / spec.name) != weights[owner.id][spec.name]:
                raise ValueError("weight mismatch")
    set_tf32(registry.eval.compute["tf32"])
    loader, aggregate = build_loader(registry, model, device)
    if aggregate != "mean":
        raise ValueError("expected mean pooling")
    detector = load_detector(model)
    detector.load(device)
    root = store_root() / "quality" / "sharing"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(dir=root, prefix=f"sharing-{ev}-"))
    try:
        cold = measure(calibration, ["original"], directory, loader, detector)
        cold.to_parquet(directory / "calibration.parquet", index=False)
        scores = align(calibration, cold, ["original"]).original
        threshold = cutoff(scores)
        measured = measure(panel, conditions, directory, loader, detector)
        measured.to_parquet(directory / "scores.parquet", index=False)
        wide = align(panel, measured, conditions)
    finally:
        if hasattr(loader, "close"):
            loader.close()
    if wide.count().min() == 0:
        raise ValueError("a condition produced no scores")
    report = dict(
        evalset=ev,
        model=model.id,
        weights=weights,
        upstream=model.upstream.commit,
        manifest=manifest["content_hash"],
        eval_config=config_hash(registry.eval),
        model_config=config_hash(model),
        device=device,
        pyav=av.__version__,
        language="ur" if audio else None,
        threshold=threshold,
        calibration=dict(
            n=len(scores),
            failed=int(scores.isna().sum()),
            sources=calibration.subject_id.nunique(),
            positives=int((scores > threshold).sum()),
        ),
        comparisons=summarize(panel, wide, conditions, threshold),
    )
    (directory / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    reports = [run(name, args.device) for name in MODELS]
    out = store_root() / "quality" / "sharing" / "aggregate.json"
    out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
