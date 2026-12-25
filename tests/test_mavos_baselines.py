"""TALL, AVFF and MRDF as fine-tuned on MAVOS-DD: their inputs, and (with weights) that they load
strictly, repeat their scores and refuse audio too short to analyse."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from deeptrace_bench.models.base import load_detector
from deeptrace_bench.models.mrdf import mrdf_state
from deeptrace_bench.preprocess import PreprocessError
from deeptrace_bench.preprocess.av import WholeFrameAudioLoader

from .test_audio import _tone, _write_video
from .test_df_arena import _ready


def test_whole_frames_are_spread_and_repeat_only_when_asked():
    once = WholeFrameAudioLoader({"clip_frames": 4})
    assert once.indices(11) == [0, 3, 6, 10]  # cut to integers, not rounded
    assert once.indices(3) == [0, 1, 2]
    repeated = WholeFrameAudioLoader({"clip_frames": 4, "repeat_frames": True})
    assert repeated.indices(3) == [0, 0, 1, 2]
    assert repeated.indices(0) == []


def test_the_loader_keeps_the_files_own_audio_rate_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.setenv("DTB_NAMESPACE", "smoke")
    folder = tmp_path / "smoke" / "datasets" / "toy"
    folder.mkdir(parents=True)
    _write_video(folder / "clip.mp4", _tone(1.0))  # ten frames
    row = pd.Series({"item_id": "toy/clip", "dataset": "toy", "rel_path": "clip.mp4"})
    spec = {"clip_frames": 16, "repeat_frames": True}
    native = WholeFrameAudioLoader({**spec, "native_audio": True})(row)
    mono = WholeFrameAudioLoader(spec)(row)
    assert native["frames"].shape[0] == 16 and native["frames"].dtype == np.uint8
    assert native["audio"].ndim == 2 and mono["audio"].ndim == 1
    assert mono["sample_rate"] == 16_000
    with pytest.raises(PreprocessError, match="unreadable"):
        (folder / "bad.mp4").write_bytes(b"not a video")
        native_row = row.replace("clip.mp4", "bad.mp4")
        WholeFrameAudioLoader(spec)(native_row)
    seconds = native["audio"].shape[1] / native["sample_rate"]
    assert seconds == pytest.approx(len(mono["audio"]) / 16_000, abs=0.01)


def test_mrdf_drops_only_true_duplicates_and_renames_the_encoder():
    import torch

    x = torch.arange(3.0)
    state = {
        "model.encoder.layer_norm.bias": x,
        "fusion_encoder_hubert.layer_norm.bias": x.clone(),
        "model.final_proj.bias": x,
        "final_proj_audio.bias": x.clone(),
        "mm_classifier.0.bias": x,
    }
    assert set(mrdf_state(state, "x")) == {
        "fusion_encoder_hubert.hf.layer_norm.bias",
        "mm_classifier.0.bias",
    }
    state["fusion_encoder_hubert.layer_norm.bias"] = x + 1
    with pytest.raises(ValueError, match="model.encoder"):
        mrdf_state(state, "x")


def test_tall_scores_runs_of_four_crops(registry):
    if not _ready(registry, "tall_mavos"):
        pytest.skip("run scripts/setup_models.py tall_mavos first")
    detector = load_detector(registry.model("tall_mavos"))
    detector.load("cpu")
    runs = np.random.default_rng(0).integers(0, 255, (3, 4, 256, 256, 3), dtype=np.uint8)
    scores = detector.score(runs)
    assert scores.shape == (3,) and ((scores >= 0) & (scores <= 1)).all()
    np.testing.assert_allclose(detector.score(runs[:1]), scores[:1], atol=1e-4)


@pytest.mark.parametrize("model_id", ["avff_mavos", "mrdf_mavos"])
def test_whole_video_scores_repeat(registry, model_id):
    if not _ready(registry, model_id):
        pytest.skip(f"run scripts/setup_models.py {model_id} first")
    import timm.models.vision_transformer as vit

    timm_classes = vit.PatchEmbed, vit.Block
    detector = load_detector(registry.model(model_id))
    detector.load("cpu")
    assert (vit.PatchEmbed, vit.Block) == timm_classes  # upstream's AVFF overwrites them
    rng = np.random.default_rng(0)
    wave = rng.normal(0, 0.1, 32_000).astype(np.float32)
    native = model_id == "avff_mavos"
    inputs = {
        "frames": rng.integers(0, 255, (16, 90, 120, 3), dtype=np.uint8),
        "audio": np.stack([wave, wave]) if native else wave,
        "sample_rate": 16_000,
    }
    score = detector.score(inputs)
    assert score.shape == (1,) and 0 <= score[0] <= 1
    np.testing.assert_allclose(detector.score(inputs), score, atol=1e-6)
    if native:
        with pytest.raises(PreprocessError, match="too_short"):
            detector.score({**inputs, "audio": inputs["audio"][:, :100]})
