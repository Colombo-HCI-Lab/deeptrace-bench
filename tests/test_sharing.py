"""Paired sharing pilot, with generated tones and pictures only."""

import av
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from scripts.sharing import (
    AUDIO,
    VIDEO,
    add_noise,
    align,
    cutoff,
    load_audio,
    measure,
    paired,
    split,
    transform,
)


def test_tone_and_lineage(tmp_path):
    signal = np.sin(np.arange(34567) * 0.1).astype(np.float32) * 0.3
    source = tmp_path / "original.wav"
    sf.write(source, signal, 16000)
    original = source.read_bytes()
    for snr in (10, 20):
        noisy = add_noise(signal, "one", snr)
        assert 20 * np.log10(
            np.linalg.norm(signal) / np.linalg.norm(noisy - signal)
        ) == pytest.approx(snr)
        np.testing.assert_array_equal(noisy, add_noise(signal, "one", snr))
    for condition in AUDIO[1:]:
        target = tmp_path / (condition + ".ogg")
        parent = tmp_path / "compressed.ogg" if condition == "twice" else source
        transform(parent, target, "one", condition, True)
        decoded = load_audio(target)
        assert decoded.shape == signal.shape and np.isfinite(decoded).all()
        assert not np.allclose(decoded, signal)
    assert source.read_bytes() == original
    assert (tmp_path / "compressed.ogg").stat().st_size < (tmp_path / "control.ogg").stat().st_size


def test_picture_variants_and_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    folder = tmp_path / "datasets" / "invented"
    folder.mkdir(parents=True)
    source = folder / "original.mp4"
    with av.open(str(source), "w") as dst:
        stream = dst.add_stream("libx264", rate=25)
        stream.width, stream.height = 128, 80
        rng = np.random.default_rng(9)
        for _ in range(12):
            picture = rng.integers(256, size=(80, 128, 3), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)
    original = source.read_bytes()
    items = pd.DataFrame(
        [dict(dataset="invented", modality="video", item_id="a", rel_path="original.mp4")]
    )

    def loader(row):
        with av.open(row.rel_path) as src:
            frames = list(src.decode(video=0))
            assert len(frames) == 12
            assert frames[0].width == (64 if row.item_id == "half/a" else 128)
            return [frames[0].height]

    class Detector:
        score = staticmethod(lambda x: x)

    scores = measure(items, VIDEO, tmp_path, loader, Detector())
    assert source.read_bytes() == original
    assert align(items, scores, VIDEO).loc["a", "half"] == 40
    for bad in [scores.iloc[1:], pd.concat([scores, scores]), scores.assign(variant="bad")]:
        with pytest.raises(ValueError):
            align(items, bad, VIDEO)


def test_holdout_and_frozen_ties():
    items = pd.DataFrame(
        [
            dict(subject_id=str(i), label=label, g_race="indian", item_id=f"{i}/{label}")
            for i in range(90)
            for label in ("real", "fake")
        ]
    )
    calibration, test = split(items, False)
    assert set(calibration.label) == {"real"}
    assert set(calibration.subject_id).isdisjoint(test.subject_id)
    assert len(test) == 100
    assert cutoff(pd.Series([0.1] * 37 + [0.2] * 2 + [0.3, np.nan])) == 0.2


def test_flips_are_paired_and_failures_stay_in_denominator():
    old = np.array([0.5, 0.5, 0.9, 0.9, np.nan, 0.3])
    new = np.array([0.8, 0.8, 0.4, np.nan, 0.1, 0.3])
    result = paired(old, new, ["x", "x", "y", "y", "z", "z"], 0.5)
    assert result["paired"] == 4
    assert result["flip"][0] == 0.75
    assert result["positive_change"][0] == 0.25
    assert result["new_failures"] == result["recovered"] == 1
    assert result["failure_change"] == [0, -0.5, 0.5]
    result = paired(old, np.full(6, np.nan), ["a"] * 6, 0.5)
    assert result["flip"] is None and result["failure_change"][0] == 5 / 6
