"""Temporal controls for FTCN and measurements from consecutive genuine frames."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd


def residual(track: np.ndarray) -> np.ndarray:
    """Deviation from a five-frame binomial smoother, retaining linear motion at the ends."""
    track = np.asarray(track, dtype=float)
    if len(track) < 3:
        raise ValueError("need three frames")
    padded = np.pad(
        track, [(2, 2)] + [(0, 0)] * (track.ndim - 1), mode="reflect", reflect_type="odd"
    )
    return track - sum(w * padded[i : i + len(track)] for i, w in enumerate([1, 4, 6, 4, 1])) / 16


def shifts(landmarks: np.ndarray) -> np.ndarray:
    """Signed fast translation in aligned pixels, capped to avoid large border changes."""
    return np.rint(residual(landmarks.mean(axis=1))).clip(-4, 4).astype(int)


def alignment_check(points: np.ndarray) -> dict:
    """How much fast translation remains after applying the integer shifts?"""

    def rms(track):
        delta = residual(track.mean(1))
        return float(np.sqrt(np.square(delta).sum(1).mean()))

    shift = shifts(points)[:, None, :]
    return dict(
        before=rms(points),
        after=rms(points - shift),
        opposite=rms(points + shift),
        moved=np.count_nonzero(shift.any(axis=2)),
    )


def translate(clip: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Integer translations with reflected borders, without interpolation or wraparound."""
    import cv2

    pad = int(np.abs(offsets).max())
    h, w = clip.shape[1:3]
    result = np.empty_like(clip)
    for i, (frame, (dx, dy)) in enumerate(zip(clip, offsets, strict=True)):
        image = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        result[i] = image[pad - dy : pad - dy + h, pad - dx : pad - dx + w]
    return result


def temporal_variants(clip: np.ndarray, landmarks: np.ndarray) -> dict[str, np.ndarray]:
    """Separate measured displacement, imposed jitter, cadence and frozen-image changes."""
    import cv2

    if len(clip) != 32 or landmarks.shape != (32, 5, 2):
        raise ValueError("expected one aligned window and its five points")
    offset = shifts(landmarks)
    alternating = np.zeros((32, 2), dtype=int)
    alternating[:, 0] = np.tile([1, -1], 16)
    frozen = np.repeat(clip[16:17], 32, axis=0)
    compressed = []
    for quality in (70, 95):
        ok, buf = cv2.imencode(".jpg", clip[16, :, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("JPEG encoding failed")
        compressed.append(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])
    flicker = frozen.astype(np.int16) + 2 * alternating[:, 0, None, None, None]
    return {
        "baseline": clip,
        "stabilized": translate(clip, -offset),
        "amplified": translate(clip, offset),
        "constant": translate(clip, abs(alternating)),
        "jitter": translate(clip, alternating),
        "hold_even": np.repeat(clip[::2], 2, axis=0),
        "hold_odd": np.repeat(clip[1::2], 2, axis=0),
        "shuffle": clip[np.random.default_rng(0).permutation(32)],
        "freeze": frozen,
        "freeze_jitter": translate(frozen, alternating),
        "freeze_flicker": flicker.clip(0, 255).astype(np.uint8),
        "freeze_jpeg": np.tile(np.stack(compressed), (16, 1, 1, 1)),
    }


# Predict the location of five landmarks in source pixels from an idealized
# frontal template with eye separation one. Each frame gets one similarity fit.
_TEMPLATE = np.array([[-0.5, 0], [0.5, 0], [0, 0.55], [-0.4, 1.10], [0.4, 1.10]])
_TEMPLATE -= _TEMPLATE.mean(axis=0)
TRACK = ["translation_jitter", "scale_jitter", "roll_jitter", "shape_jitter"]
PIXELS = ["aligned_change", "flicker", "detail_change", "block_change", "repeat_rate"]


def registration(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares scale and rotation of the template, plus nonrigid fit residuals."""
    centered = points - points.mean(axis=1, keepdims=True)
    rotation = _TEMPLATE[:, ::-1] * [-1, 1]
    basis = np.stack([_TEMPLATE, rotation])
    coeff = np.einsum("tij,kij->tk", centered, basis) / np.square(_TEMPLATE).sum()
    errors = centered - np.einsum("tk,kij->tij", coeff, basis)
    return coeff, errors


def track_statistics(points: np.ndarray) -> dict:
    """Measure fast motion, normalized by the median fitted eye separation."""
    coeff, errors = registration(points)
    size = np.linalg.norm(coeff, axis=1)
    scale = np.median(size)
    if scale < 1:
        raise ValueError("degenerate track")
    angle = np.unwrap(np.arctan2(coeff[:, 1], coeff[:, 0]))
    return dict(
        translation_jitter=np.median(np.linalg.norm(residual(points.mean(1)), axis=1)) / scale,
        scale_jitter=np.median(abs(residual(size))) / scale,
        roll_jitter=np.degrees(np.median(abs(residual(angle)))),
        shape_jitter=np.median(np.linalg.norm(residual(errors), axis=2)) / scale,
    )


def block_edges(gray: np.ndarray) -> float:
    """Excess step at eight-pixel boundaries versus adjacent steps, in native pixels."""

    def steps(x):
        i = np.arange(8, x.shape[0] - 1, 8)
        a, b, c, d = (x[i + j].astype(np.int16) for j in [-2, -1, 0, 1])
        return np.abs(c - b).mean() - (np.abs(b - a).mean() + np.abs(d - c).mean()) / 2

    return (steps(gray) + steps(gray.T)) / 2


def measure(data: bytes, track: pd.DataFrame) -> dict:
    """Use actual adjacent frames from the beginning of each genuine clip."""
    import av
    import cv2

    track = track.sort_values("frame_index")
    if not np.array_equal(track.frame_index, np.arange(len(track))):
        raise ValueError("expected a consecutive detection cache")
    keys = track.kps.notna().to_numpy()
    if keys.sum() < 5:
        raise ValueError("incomplete landmark track")
    points = np.zeros((len(track), 5, 2))
    points[keys] = np.stack(track.loc[keys, "kps"]).reshape(-1, 5, 2)
    coeff, _ = registration(points)
    usable = keys & (np.linalg.norm(coeff, axis=1) >= 8) & (points[:, 1, 0] > points[:, 0, 0])
    # Interpolate for the motion filter only. Never bridge missing video pairs.
    idx = np.flatnonzero(usable)
    if len(idx) < 5:
        raise ValueError("incomplete landmark track")
    if not usable.all():
        for col in points.reshape(len(points), -1).T:
            col[~usable] = np.interp(np.flatnonzero(~usable), idx, col[idx])
    stats = track_statistics(points)
    previous = None
    changes = []
    with av.open(BytesIO(data)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        if not track.n_frames.eq(stream.frames).all():
            raise ValueError("wrong video for cached track")
        for i, frame in enumerate(video.decode(stream)):
            if i == len(track):
                break
            if not usable[i]:
                previous = None
                continue
            gray = frame.to_ndarray(format="gray")
            # 40 pixels per fitted eye distance, mapping output back to source.
            a, b = coeff[i] / 40
            mat = np.array([[a, -b, 0.0], [b, a, 0.0]])
            mat[:, 2] = points[i].mean(0) - mat[:, :2] @ [31.5, 31.5]
            face = cv2.warpAffine(
                gray,
                mat,
                (64, 64),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            block = block_edges(gray)
            if previous is not None:
                last, prev_face, prev_block = previous
                diff = face.astype(np.float32) - prev_face
                changes.append(
                    (
                        np.abs(diff).mean(),
                        abs(diff.mean()),
                        np.abs(cv2.Laplacian(diff, cv2.CV_32F)).mean(),
                        abs(block - prev_block),
                        float(np.array_equal(gray, last)),
                    )
                )
            previous = (gray, face, block)
    if len(changes) != np.sum(usable[1:] & usable[:-1]) or not changes:
        raise ValueError("missing consecutive frames")
    stats.update(dict(zip(PIXELS, np.mean(changes, axis=0), strict=True)))
    return dict(frames_used=len(idx), pairs=len(changes), **stats)
