"""Recording conditions of genuine clips, measured before any model's cropping."""

from __future__ import annotations

from io import BytesIO
from zlib import crc32

import numpy as np

from .shortcut import PICTURE, VIDEO_FRAMES, picture_traits


def measurements(data: bytes) -> dict:
    """Average picture traits over eight native frames, retaining no media."""
    import av

    with av.open(BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        count = stream.frames
        if count < VIDEO_FRAMES or not stream.average_rate:
            raise ValueError("invalid video metadata")
        selected = set(np.linspace(0, count - 1, VIDEO_FRAMES).round().astype(int))
        frames = [
            frame.to_ndarray(format="rgb24")
            for i, frame in enumerate(container.decode(stream))
            if i in selected
        ]
        if len(frames) != VIDEO_FRAMES:
            raise ValueError("missing frames")
        height, width = frames[0].shape[:2]
        mask = np.ones((height, width), dtype=bool)
        values = np.mean([picture_traits(frame, mask) for frame in frames], axis=0)
        return dict(
            file_bytes=len(data),
            crc=crc32(data),
            width=width,
            height=height,
            frames=count,
            fps=float(stream.average_rate),
            codec=stream.codec_context.name,
            bits_per_pixel=8 * len(data) / (width * height * count),
            **dict(zip(PICTURE, values, strict=True)),
        )


class InsufficientOverlap(ValueError):
    """The comparison clips cannot reliably reproduce the focal feature means."""


def balance(features: np.ndarray, focus: np.ndarray) -> np.ndarray:
    """Return normalized comparison weights matching the focal means."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    target = features[focus].mean(0)
    x = features[~focus] - target

    if (x.min(0) > 1e-5).any() or (x.max(0) < -1e-5).any():
        raise InsufficientOverlap("insufficient overlap for balancing")

    def objective(coef):
        linear = x @ coef
        # No weighted mean can reach the target if even the largest projection
        # falls short in this direction. Stop before the optimizer diverges.
        if linear.max() < -1e-5 * np.abs(coef).sum():
            raise InsufficientOverlap("target outside comparison support")
        return logsumexp(linear), softmax(linear) @ x

    try:
        with np.errstate(over="raise", invalid="raise"):
            fit = minimize(
                objective, np.zeros(x.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-7}
            )
    except FloatingPointError as error:
        raise InsufficientOverlap("unstable comparison weights") from error
    if not np.isfinite(fit.jac).all() or np.max(np.abs(fit.jac)) > 1e-5:
        raise InsufficientOverlap("insufficient overlap for balancing")
    return softmax(x @ fit.x)


def adjusted_gaps(
    features: np.ndarray,
    focus: np.ndarray,
    flags: np.ndarray,
    draws: int = 1000,
    *,
    report_failures: bool = False,
) -> dict:
    """Balance real clips, resampling within each side and refitting weights at fixed cutoffs."""
    if not focus.any() or focus.all() or not np.isfinite(features).all():
        raise ValueError("need two groups with finite features")
    z = (features - features.mean(0)) / np.maximum(features.std(0), 1e-8)
    weights = balance(z, focus)

    def gaps(y, w):
        rate = y[focus].mean(0)
        raw = rate - y[~focus].mean(0)
        adjusted = rate - np.average(y[~focus], weights=w, axis=0)
        return np.stack([raw, adjusted, raw - adjusted])

    result = {"effective_rest": 1 / (weights @ weights)}
    observed = gaps(flags, weights)
    rng = np.random.default_rng(0)
    boot = []
    failed = 0
    for _ in range(draws):
        idx = np.arange(len(z))
        for side in (focus, ~focus):
            idx[side] = rng.choice(idx[side], size=side.sum())
        try:
            w = balance(z[idx], focus)
        except InsufficientOverlap:
            if not report_failures:
                raise
            failed += 1
            # Keep the raw draw. A missing adjustment invalidates the entire interval.
            w = np.full((~focus).sum(), np.nan)
        boot.append(gaps(flags[idx], w))
    if report_failures:
        result["failed_draws"] = failed
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    for i, name in enumerate(("raw", "adjusted", "removed")):
        result[name] = observed[i]
        result[name + "_lo"] = lo[i]
        result[name + "_hi"] = hi[i]
    return result
