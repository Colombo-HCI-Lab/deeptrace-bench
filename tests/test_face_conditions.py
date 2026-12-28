"""Synthetic checks of normalized tracks, regional measurements and FTCN edits."""

from io import BytesIO

import av
import numpy as np
import pandas as pd
import pytest

from deeptrace_bench.eval.face_conditions import geometry, inside_face, measure
from scripts.ftcn_quality import face_variants


def test_geometry_invariant_to_scale_and_frame_spacing():
    points = np.array([[10, 10], [30, 10], [24, 22], [12, 30], [28, 30]], dtype=float)
    times = np.array([0.0, 0.25, 1.0])
    track = points + times[:, None, None] * np.array([20, 0])
    stats = geometry(track, times)
    assert stats == pytest.approx(geometry(track * 2 + 4, times))
    assert stats == pytest.approx(
        dict(nose_offset=0.2, nose_height=0.6, roll=0, translation=1, turn=0, mouth_motion=0)
    )
    angle = np.radians(20)
    rotated = track @ [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    assert geometry(rotated, times) == pytest.approx({**stats, "roll": 20})
    with pytest.raises(ValueError, match="invalid landmark"):
        geometry(track, np.zeros(3))


def test_face_oval_ignores_background_and_measures_asymmetry():
    gray = np.zeros((100, 100), np.uint8)
    gray[20:80, 20:50] = 50
    gray[20:80, 50:80] = 150
    level, contrast, sides, _ = inside_face(gray, np.array([[39.5, 40], [59.5, 40]]))
    assert level == pytest.approx(100)
    assert 45 < contrast <= 50
    assert 95 < sides <= 100


def test_measure_filters_unstable_eyes_and_counts_missed_frames():
    data = BytesIO()
    with av.open(data, mode="w", format="mp4") as video:
        stream = video.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 64
        for i in range(5):
            rgb = np.full((64, 64, 3), 50 + i * 20, dtype=np.uint8)
            video.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        video.mux(stream.encode())
    eyes = [22, 20, 42, 20]
    points = eyes + [32, 32, 24, 40, 40, 40]
    track = pd.DataFrame(
        dict(
            frame_index=range(5),
            n_frames=5,
            det_score=0.8,
            box=[[-4, 0, 36, 60]] * 5,
            kps=[
                points,
                None,
                [22, 20, 23, 20] + points[4:],
                [-1, 20, 42, 20] + points[4:],
                points,
            ],
        )
    )
    stats = measure(data.getvalue(), track.iloc[::-1])
    assert (stats["sampled"], stats["detected"], stats["usable"]) == (5, 4, 2)
    assert stats["framing"] == pytest.approx(0.1)
    assert stats["level_sd"] == pytest.approx(40, abs=3)
    assert stats["translation"] == 0


def test_face_edits_hold_pixels_and_mask_area_constant():
    window = np.broadcast_to(np.arange(32, dtype=np.uint8)[:, None, None, None], (32, 224, 224, 3))
    edits = face_variants(window)
    assert np.all(edits["freeze"] == 16)
    np.testing.assert_array_equal(edits["reverse"][::-1], window)
    for key, y in [("upper", 23), ("eyes", 74), ("mouth", 152)]:
        assert (edits[key][:, y, 112] == 128).all()
        assert np.count_nonzero(edits[key] != window) == 32 * 32 * 128 * 3


def test_mask_controls_pair_both_edits_on_the_same_windows():
    from scripts.ftcn_quality import summarize

    items = pd.DataFrame(
        dict(
            item_id=range(64),
            family=np.repeat(["c", "f"], 32),
            focus=np.tile(np.repeat([False, True], 16), 2),
        )
    )
    scores = items[["item_id"]].copy()
    scores["baseline"] = 0.5
    scores["upper"] = items.item_id / 100
    scores["eyes"] = scores.upper + 0.1
    scores["mouth"] = scores.upper + 0.2
    result = summarize(items, scores.iloc[::-1])
    np.testing.assert_allclose(result.edited - result.baseline, result.change, atol=1e-10)
    np.testing.assert_allclose(result[result.edit == "eyes_vs_upper"].change_lo, 0.1)
    np.testing.assert_allclose(result[result.edit == "mouth_vs_upper"].change_hi, 0.2)
    assert (result.joint_contrast_lo <= result.indian_minus_rest).all()
    assert (result.joint_contrast_hi >= result.indian_minus_rest).all()


def test_infeasible_resamples_do_not_produce_selective_intervals():
    from deeptrace_bench.eval.quality import InsufficientOverlap, adjusted_gaps

    # The original comparison mean matches, but some draws contain only 0 or only 1.
    focus = np.array([True, True, False, False])
    features = np.array([[0.5], [0.5], [0.0], [1.0]])
    flags = np.array([[1], [1], [0], [1]])
    estimates = adjusted_gaps(features, focus, flags, draws=20, report_failures=True)
    assert 0 < estimates["failed_draws"] < 20
    assert estimates["adjusted"][0] == pytest.approx(0.5)
    assert np.isnan(estimates["removed_lo"][0]) and np.isnan(estimates["adjusted_hi"][0])
    assert np.isfinite(estimates["raw_lo"][0])
    with pytest.raises(InsufficientOverlap):
        adjusted_gaps(features, focus, flags, draws=20)


def test_face_measurements_do_not_replace_whole_frame_values(monkeypatch, tmp_path):
    from scripts.picture_conditions import with_faces

    monkeypatch.setenv("DTB_ROOT", str(tmp_path))
    monkeypatch.delenv("DTB_NAMESPACE", raising=False)
    (tmp_path / "quality").mkdir()
    clips = pd.DataFrame(dict(item_id=["test"], sharpness=[1.0], contrast=[3.0]))
    tracks = clips.assign(sharpness=2.0, contrast=4.0, sampled=32, detected=30, usable=29)
    tracks.to_parquet(tmp_path / "quality" / "face_hidf.parquet", index=False)
    joined = with_faces(clips, "hidf", False)
    assert joined.iloc[0][
        ["sharpness", "face_sharpness", "contrast", "face_contrast"]
    ].tolist() == [1.0, 2.0, 3.0, 4.0]
