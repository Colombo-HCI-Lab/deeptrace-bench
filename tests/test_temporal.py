"""Temporal measurements and paired controls on synthetic clips."""

from io import BytesIO

import av
import numpy as np
import pandas as pd
import pytest

from deeptrace_bench.eval.temporal import (
    alignment_check,
    block_edges,
    measure,
    residual,
    shifts,
    temporal_variants,
    track_statistics,
)
from scripts.ftcn_quality import summarize


def landmarks(n=32):
    face = np.array([[16, 18], [46, 18], [31, 35], [19, 51], [43, 51]], float)
    return face[None] + np.arange(n)[:, None, None] * [0.25, 0.125]


def test_translation_filter_preserves_drift_and_attenuates_oscillation():
    points = landmarks()
    np.testing.assert_allclose(residual(points), 0, atol=1e-9)
    assert not shifts(points).any()
    points[::2, :, 0] += 4
    check = alignment_check(points)
    assert check["after"] < check["before"] < check["opposite"]
    assert check["moved"] > 20
    assert track_statistics(points) == pytest.approx(track_statistics(2 * points + 5), abs=1e-9)
    assert track_statistics(points)["shape_jitter"] < 1e-9


def test_edits_preserve_original_and_keep_both_cadence_phases():
    clip = np.zeros((32, 64, 64, 3), np.uint8)
    clip[:, :, 20] = np.arange(32)[:, None, None] + 20
    versions = temporal_variants(clip, landmarks())
    np.testing.assert_array_equal(versions["baseline"], versions["stabilized"])
    np.testing.assert_array_equal(versions["constant"][:, :, 21], clip[:, :, 20])
    np.testing.assert_array_equal(versions["jitter"][1::2, :, 19], clip[1::2, :, 20])
    np.testing.assert_array_equal(versions["hold_even"][::2], clip[::2])
    np.testing.assert_array_equal(versions["hold_odd"][::2], clip[1::2])
    np.testing.assert_array_equal(np.sort(versions["shuffle"], axis=0), clip)
    assert versions["freeze_flicker"][1, 0, 0, 0] == 0
    assert versions["freeze_flicker"][0, 0, 20, 0] == 38
    assert versions["freeze_jitter"][1, 0, 19, 0] == 36
    assert versions["freeze_jpeg"].shape == clip.shape


def test_measure_skips_gaps_and_recognizes_repeat_frames():
    buf = BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 64
        for _ in range(8):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 100, np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    track = pd.DataFrame(dict(kps=list(landmarks(8)), frame_index=range(8), n_frames=8))
    track.at[4, "kps"] = None
    stats = measure(buf.getvalue(), track)
    assert (stats["frames_used"], stats["pairs"]) == (7, 5)
    assert stats["repeat_rate"] == 1
    assert stats["aligned_change"] == 0
    with pytest.raises(ValueError, match="consecutive"):
        measure(buf.getvalue(), track.drop(index=4))
    assert block_edges(np.tile((np.arange(64) // 8 % 2 * 100).astype(np.uint8), (64, 1))) == 50


def test_temporal_pairs_use_correct_references():
    items = pd.DataFrame(
        dict(
            item_id=range(64),
            family=np.repeat(["c", "f"], 32),
            focus=np.tile(np.repeat([False, True], 16), 2),
        )
    )
    w = items[["item_id"]].assign(
        baseline=0.3,
        constant=0.4,
        jitter=0.6,
        freeze=0.1,
        freeze_jitter=0.8,
        hold_odd=0.2,
        hold_even=0.4,
        amplified=0.7,
        stabilized=0.4,
    )
    result = summarize(items, w).query("family=='c'").set_index("edit")
    assert result.loc["jitter_vs_constant", "change"] == pytest.approx(0.2)
    assert result.loc["freeze_jitter", "change"] == pytest.approx(0.7)
    assert result.loc["hold", "change"] == pytest.approx(0)
    assert result.loc["amplified_vs_stabilized", "joint_change_lo"] == pytest.approx(0.3)


def test_jitter_bins_are_pooled_across_families():
    from scripts.picture_conditions import jitter_strata

    clips = pd.DataFrame(
        dict(
            family=["c", "f"] * 10,
            width=[512, 224] * 10,
            height=[512, 224] * 10,
            codec="h264",
            ftcn=[0.0, 1.0] * 10,
            translation_jitter=np.arange(20),
        )
    )
    table = jitter_strata(clips)
    assert table.clips.eq(2).all()
    assert table[table.family.eq("f")].fpr.eq(1).all()
    assert table[table.family.eq("c")].fpr.eq(0).all()
    with pytest.raises(ValueError, match="support"):
        jitter_strata(
            clips.assign(
                translation_jitter=np.ravel(np.column_stack([np.arange(10), np.arange(10) + 10]))
            )
        )


def test_shuffle_check_uses_windows_as_units():
    from scripts.ftcn_quality import shuffle_check

    items = pd.DataFrame(dict(item_id=range(8), focus=[True, False] * 4))
    scores = items[["item_id"]].assign(
        baseline=0.25, shuffle_0=0.25, shuffle_1=0.25 + items.focus * 0.6
    )
    result = shuffle_check(items, scores.iloc[::-1])
    assert result["n_per_group"] == 4 and result["shuffles"] == 2
    assert result["lo"] == pytest.approx(0.3)
    assert result["hi"] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="complete"):
        shuffle_check(items, scores.iloc[:-1])
