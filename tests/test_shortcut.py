import numpy as np

from deeptrace_bench.eval import shortcut


def _tone(seconds: float, amp: float, rate: int = 16_000, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return amp * np.sin(2 * np.pi * freq * t)


def test_features_read_length_loudness_silence_and_spectrum():
    wave = np.concatenate([_tone(1.0, 0.5), np.zeros(16_000)])
    f = shortcut.trivial_features(wave, 16_000, 44_100)
    assert set(f) == set(shortcut.FEATURES)
    assert f["duration_s"] == 2.0 and f["original_sample_rate"] == 44_100
    assert -12.5 < f["rms_db"] < -11.5  # a 0.5 sine is -9 dB; half silence halves its power
    assert 0.4 < f["silence_ratio"] < 0.6
    assert 300 < f["spectral_rolloff_hz"] < 600  # a pure 440 Hz tone
    assert f["spectral_bandwidth_hz"] < 200


def test_short_and_silent_clips_still_get_features():
    assert shortcut.trivial_features(np.zeros(100), 16_000, 16_000)["rms_db"] == -120.0
    assert shortcut.trivial_features(_tone(0.01, 0.1), 16_000, 8_000)["duration_s"] == 0.01


def test_probe_finds_a_planted_shortcut_and_not_noise():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 200)
    noise = rng.normal(size=(400, len(shortcut.FEATURES)))
    assert abs(shortcut.probe_auc(noise, y) - 0.5) < 0.1
    planted = noise.copy()
    planted[:, -1] = np.where(y == 1, 16_000, 44_100)  # fakes at another sample rate
    assert shortcut.probe_auc(planted, y) > 0.99
    assert shortcut.feature_aucs(planted, y)["original_sample_rate"] == 1.0
    audible = [shortcut.FEATURES.index(f) for f in shortcut.AUDIBLE]
    assert abs(shortcut.probe_auc(planted[:, audible], y) - 0.5) < 0.1  # nothing left to hear


def test_by_group_finds_the_one_method_with_a_shortcut():
    rng = np.random.default_rng(0)
    groups = np.array([None] * 200 + ["swap"] * 100 + ["vc"] * 100, dtype=object)
    y = (groups != None).astype(int)  # noqa: E711 - element-wise
    x = rng.normal(size=(400, len(shortcut.FEATURES)))
    x[groups == "vc", -1] = 16_000  # only the voice-converted fakes changed sample rate
    x[groups != "vc", -1] = 44_100
    out = shortcut.by_group(x, y, groups)
    assert set(out) == {"swap", "vc"} and out["vc"]["n_fake"] == 100
    assert out["vc"]["probe_auc"] > 0.99 and abs(out["swap"]["probe_auc"] - 0.5) < 0.15


def _frames(n: int = 10) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, size=(96, 160, 3), dtype=np.uint8) for _ in range(n)]


def test_edge_traits_ignore_a_change_to_the_middle():
    frame = _frames(1)[0]
    swapped = frame.copy()
    swapped[24:72, 40:120] = 128  # a face pasted in, the outer eighth and its neighbours untouched
    everywhere = np.ones((96, 160), dtype=bool)
    edge = everywhere.copy()
    edge[12:84, 20:140] = False
    assert shortcut.picture_traits(frame, edge) == shortcut.picture_traits(swapped, edge)
    whole, after = (shortcut.picture_traits(f, everywhere) for f in (frame, swapped))
    assert after[0] < whole[0] and after[1] < whole[1] and after[4] < whole[4]


def test_blockiness_sees_an_8_pixel_grid():
    everywhere = np.ones((96, 160), dtype=bool)
    tiles = np.random.default_rng(0).integers(0, 256, size=(12, 20, 3), dtype=np.uint8)
    blocky = tiles.repeat(8, axis=0).repeat(8, axis=1)
    noisy = shortcut.picture_traits(_frames(1)[0], everywhere)[2]
    assert shortcut.picture_traits(blocky, everywhere)[2] > 100 and 0.9 < noisy < 1.1


def test_video_features_read_the_file_and_its_frames(tmp_path):
    import cv2

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 96))
    for frame in _frames():
        writer.write(frame)
    writer.release()
    f = shortcut.video_features(path)
    assert set(f) == {*shortcut.VIDEO_FEATURES, "codec"}
    assert (f["width"], f["height"], f["fps"], f["length_s"]) == (160, 96, 25, 0.4)
    assert f["codec"] == "MJPG" and f["bits_per_pixel"] > 0


def test_shortcut_refuses_to_fit_on_evaluation_only_audio(monkeypatch, capsys):
    from scripts import shortcut as cli

    monkeypatch.setattr("sys.argv", ["shortcut.py", "--evalset", "deepfake_eval_2024_audio"])
    assert cli.main() == 2
    assert "evaluation-only" in capsys.readouterr().out
