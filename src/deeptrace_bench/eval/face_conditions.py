"""Clip-level descriptions of face geometry, movement and the image inside the face."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd

# Eye centres at (-0.5, 0) and (0.5, 0), measured in inter-eye distances.
Y, X = np.mgrid[:80, :64]
X = (X - 31.5) / 40
Y = (Y - 19.5) / 40
REGION = (X / 0.7) ** 2 + ((Y - 0.5) / 0.88) ** 2 <= 1

GEOMETRY = ["nose_offset", "nose_height", "roll"]
MOVEMENT = ["translation", "turn", "mouth_motion"]
VISIBILITY = ["confidence", "framing", "face_size"]
APPEARANCE = ["level", "face_contrast", "asymmetry", "level_sd", "face_sharpness"]
BLOCKS = {
    "geometry": GEOMETRY,
    "movement": MOVEMENT,
    "visibility": VISIBILITY,
    "appearance": APPEARANCE,
}


def geometry(kps: np.ndarray, times: np.ndarray) -> dict:
    """Use the eye axis as a local coordinate system, accounting for frame spacing."""
    left, right, nose, corner1, corner2 = kps.transpose(1, 0, 2)
    axis = right - left
    scale = np.linalg.norm(axis, axis=1)
    dt = np.diff(times)
    if len(times) < 2 or np.any(dt <= 0) or np.any(scale < 1) or not np.isfinite(kps).all():
        raise ValueError("invalid landmark track")
    midpoint = (left + right) / 2
    relative = nose - midpoint
    offset = (relative * axis).sum(1) / scale**2
    height = (relative * axis[:, ::-1] * [-1, 1]).sum(1) / scale**2
    mouth = np.linalg.norm(corner1 - corner2, axis=1) / scale
    travel = np.linalg.norm(np.diff(midpoint, axis=0), axis=1)
    return dict(
        nose_offset=np.median(abs(offset)),
        nose_height=np.median(height),
        roll=np.median(abs(np.degrees(np.arctan2(axis[:, 1], axis[:, 0])))),
        translation=np.median(travel / ((scale[1:] + scale[:-1]) / 2) / dt),
        turn=np.median(abs(np.diff(offset)) / dt),
        mouth_motion=np.median(abs(np.diff(mouth)) / dt),
    )


def inside_face(gray: np.ndarray, eyes: np.ndarray) -> tuple:
    """Sample an eye-aligned oval in the source frame, excluding out-of-image pixels."""
    import cv2

    dx, dy = eyes[1] - eyes[0]
    cx, cy = eyes.mean(0)
    x = cx + dx * X - dy * Y
    y = cy + dy * X + dx * Y
    h, w = gray.shape
    valid = REGION & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    if not (valid & (X < 0)).any() or not (valid & (X > 0)).any():
        raise ValueError("face outside frame")
    aligned = cv2.remap(
        gray,
        x.astype("float32"),
        y.astype("float32"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("float32")
    values = aligned[valid]
    sides = abs(aligned[valid & (X < 0)].mean() - aligned[valid & (X > 0)].mean())
    sharp = np.log1p(cv2.Laplacian(aligned, cv2.CV_32F)[valid].var())
    return values.mean(), values.std(), sides, sharp


def measure(data: bytes, track: pd.DataFrame) -> dict:
    """Describe one original from uniformly sampled detections. Keep no images."""
    import av

    found = track[track.kps.notna()].sort_values("frame_index")
    counts = {"sampled": len(track), "detected": len(found), "usable": 0}
    if found.empty:
        return counts
    with av.open(BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        if not track.n_frames.eq(stream.frames).all():
            raise ValueError("frame count mismatch")
        h, w = stream.height, stream.width
        kps = np.stack(found.kps).reshape(-1, 5, 2).astype(float)
        # Reject unstable eye axes before rotating or dividing by the inter-eye distance.
        eyes = kps[:, :2]
        usable = (
            (np.linalg.norm(eyes[:, 1] - eyes[:, 0], axis=1) >= 8)
            & (eyes[:, 1, 0] > eyes[:, 0, 0])
            & ((eyes >= 0) & (eyes <= [w - 1, h - 1])).all(axis=(1, 2))
        )
        counts["usable"] = int(usable.sum())
        if counts["usable"] < 2:
            return counts
        found, kps = found[usable], kps[usable]
        indices = found.frame_index.to_numpy()
        stats = geometry(kps, indices / float(stream.average_rate))
        values = []
        for i, frame in enumerate(container.decode(stream)):
            if i == indices[len(values)]:
                values.append(inside_face(frame.to_ndarray(format="gray"), kps[len(values), :2]))
                if len(values) == len(indices):
                    break
    if len(values) != len(indices):
        raise ValueError("missing sampled frame")
    x0, y0, x1, y1 = np.stack(found.box).T
    visible = (x1.clip(0, w) - x0.clip(0, w)) * (y1.clip(0, h) - y0.clip(0, h))
    stats.update(
        **counts,
        confidence=found.det_score.mean(),
        framing=np.mean(1 - visible / ((x1 - x0) * (y1 - y0))),
        face_size=np.median((x1 - x0) / w),
    )
    level, contrast, asymmetry, sharpness = np.asarray(values, dtype=float).T
    stats.update(
        level=level.mean(),
        contrast=contrast.mean(),
        asymmetry=asymmetry.mean(),
        level_sd=level.std(),
        sharpness=sharpness.mean(),
    )
    return stats
