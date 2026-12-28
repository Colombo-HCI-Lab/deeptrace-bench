"""Checks on synthetic frames, scores and real-clip groups."""

from io import BytesIO
from zlib import crc32

import av
import numpy as np
import pandas as pd
import pytest

from deeptrace_bench.eval.quality import adjusted_gaps, balance, measurements
from scripts.ftcn_quality import summarize, variants


def test_native_video_measurements():
    file = BytesIO()
    with av.open(file, mode="w", format="mp4") as video:
        stream = video.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 32
        for i in range(8):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), i * 20, np.uint8), format="rgb24"
            )
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    result = measurements(file.getvalue())
    assert (result["width"], result["height"], result["frames"], result["fps"]) == (32, 32, 8, 25)
    assert result["brightness"] == pytest.approx(70, abs=3)
    assert result["sharpness"] == 0
    assert result["crc"] == crc32(file.getvalue())
    assert result["file_bytes"] == len(file.getvalue())


def test_balance_removes_composition_alone():
    focus = np.arange(200) < 100
    x = np.r_[np.ones(75), np.zeros(25), np.ones(25), np.zeros(75)][:, None]
    result = adjusted_gaps(x, focus, x, draws=20)
    assert result["raw"][0] == 0.5
    assert result["removed"][0] == pytest.approx(0.5)
    assert abs(result["adjusted_hi"][0]) < 1e-5
    assert result["effective_rest"] < 100
    with pytest.raises(ValueError, match="insufficient overlap"):
        balance(focus.astype(float)[:, None], focus)


def test_edits_keep_rgb_geometry_and_clip_bright_values():
    window = np.full((2, 224, 224, 3), [240, 80, 20], np.uint8)
    edits = variants(window)
    assert all(v.shape == window.shape and v.dtype == window.dtype for v in edits.values())
    assert edits["baseline"][0, 0, 0].tolist() == [240, 80, 20]
    assert edits["brighter"][0, 0, 0].tolist() == [255, 100, 25]
    assert edits["jpeg70"][0, 0, 0, 0] > 230


def test_paired_pilot_uses_same_window_for_edits_and_keeps_cells():
    items = pd.DataFrame(
        dict(
            item_id=range(64),
            family=np.repeat(["c", "f"], 32),
            focus=np.tile(np.repeat([False, True], 16), 2),
        )
    )
    scores = items[["item_id"]].copy()
    scores["baseline"] = items.item_id / 100
    scores["blur"] = scores.baseline + items.focus * 0.2
    result = summarize(items, scores.iloc[::-1])
    np.testing.assert_allclose(result.change_lo, 0.1)
    np.testing.assert_allclose(result.indian_minus_rest, 0.2)
    with pytest.raises(ValueError, match="16 scored"):
        summarize(items, scores.iloc[1:])
