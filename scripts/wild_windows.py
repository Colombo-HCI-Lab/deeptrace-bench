"""Retain private window scores or measure audio conditions on an authorized worker.

Run separately from the official scoring jobs. The optional measurements need
webrtcvad-wheels==2.0.14 (install with uv run --with). No media or text is exported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .wild_audio import DATASETS, LEAD, NEW, manifest, published
else:
    from wild_audio import DATASETS, LEAD, NEW, manifest, published

from deeptrace_bench.eval.contamination import Verdict, check
from deeptrace_bench.fetch import locked_hashes
from deeptrace_bench.models.base import load_detector, set_tf32
from deeptrace_bench.paths import dataset_dir, store_root
from deeptrace_bench.preprocess import PreprocessError
from deeptrace_bench.preprocess.audio import SAMPLE_RATE, load_audio
from deeptrace_bench.registry import Registry, accepts
from deeptrace_bench.runs import config_hash, git_state
from deeptrace_bench.score import build_loader
from deeptrace_bench.status import is_current


def conditions(path: Path) -> dict:
    """Measure 30 ms frames, including quiet frames, on the detector's 16 kHz input."""
    import av
    import webrtcvad

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        codec = stream.codec_context.name
        rate = stream.rate
        bitrate = stream.bit_rate
    wave = load_audio(path)
    frames = wave[: len(wave) // 480 * 480].reshape(-1, 480)
    if not len(frames):
        raise ValueError("no complete audio frames")
    vad = webrtcvad.Vad(2)
    pcm = (frames.clip(-1, 1) * 32767).astype("<i2")
    speech = np.fromiter((vad.is_speech(x.tobytes(), SAMPLE_RATE) for x in pcm), bool)
    db = 10 * np.log10(np.maximum((frames**2).mean(axis=1), 1e-12))
    # A level proxy only. Music, effects and missed speech can all enter this group.
    background = db[(~speech) & (db > -60)]
    power = np.zeros(241)
    for start in range(0, len(frames), 1024):
        block = frames[start : start + 1024]
        power += (abs(np.fft.rfft(block * np.hanning(480))) ** 2).sum(axis=0)
    rolloff = np.searchsorted(np.cumsum(power), 0.95 * power.sum()) * SAMPLE_RATE / 480
    return dict(
        seconds=len(wave) / SAMPLE_RATE,
        speech=speech.mean(),
        quiet=(db <= -60).mean(),
        background_db=np.median(background) if len(background) else np.nan,
        rolloff_hz=rolloff,
        codec=codec,
        source_hz=rate,
        stream_kbps=bitrate / 1000 if bitrate else np.nan,
    )


def scorer(model_id: str, ev: str, device: str):
    """Use the published loader and detector. Refuse changes in pins or setup."""
    reg = Registry.load()
    model, evaluation = reg.model(model_id), reg.evalset(ev)
    if not accepts(model, evaluation) or check(model, evaluation, reg).verdict != Verdict.CLEAN:
        raise ValueError("ineligible pair")
    path, _ = published(model_id, ev)
    ref = json.loads((path / "provenance.json").read_text())
    if (
        locked_hashes(model_id) != ref["weights_sha256"]
        or model.upstream.commit != ref["upstream_commit"]
        or config_hash(reg.eval) != ref["config_hashes"]["eval"]
        or not is_current(ref, model, evaluation)
    ):
        raise ValueError("configuration differs from original")
    set_tf32(reg.eval.compute["tf32"])
    loader, _ = build_loader(reg, model, device)
    detector = load_detector(model)
    detector.load(device)

    def windows(row):
        try:
            x = loader(row)
        except PreprocessError as exc:
            if exc.reason != "too_short" or ev == NEW:
                raise
            return {"windows": [], "status": exc.reason}
        scores = np.asarray(detector.score(x), dtype=float)
        if scores.shape != (len(x),) or not np.isfinite(scores).all():
            raise ValueError("invalid window scores")
        return {"windows": scores.tolist(), "status": "ok"}

    return windows


def process_chunk(items: pd.DataFrame, process) -> list[dict]:
    """Pass a Series to the shared audio loader, as in official scoring."""
    return [{"item_id": row.item_id, **process(row)} for _, row in items.iterrows()]


def main() -> None:
    """Write resumable parts under DTB_ROOT/quality/wild_audio."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evalset", required=True, choices=DATASETS)
    parser.add_argument("--model", default=LEAD)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    ev = args.evalset
    items = manifest(ev).reset_index()
    if args.measure:

        def process(row):
            return conditions(dataset_dir(row.dataset) / row.rel_path)
    else:
        process = scorer(args.model, ev, args.device)
    output = (
        store_root()
        / "quality"
        / "wild_audio"
        / ev
        / ("conditions" if args.measure else args.model)
    )
    commit, dirty = git_state()
    if not commit or dirty:
        raise ValueError("use a clean checkout")
    output.mkdir(parents=True, exist_ok=True)
    stamp = output / "revision"
    if stamp.exists() and stamp.read_text() != commit:
        raise ValueError("do not mix revisions")
    stamp.write_text(commit)
    for i in range(0, len(items), 256):
        part = output / f"part-{i:06d}.parquet"
        if part.exists():
            continue
        rows = process_chunk(items.iloc[i : i + 256], process)
        tmp = part.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        tmp.replace(part)
        print(ev, output.name, i + len(rows), "/", len(items), flush=True)


if __name__ == "__main__":
    main()
