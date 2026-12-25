"""Inputs for audio-visual models: face crops at a fixed frame rate plus the audio track.

An audio-visual detector (HAVIC) scores windows of consecutive frames together with the
audio of the same stretch, so its loader hands over both, plus what the model needs to line
them up: how many frames the rate gives over the whole video (``n_sampled``), since the
model keeps the audio in the same proportion as the frames it uses. Windowing and audio
features are the adapter's business; the loader only decodes.

Failures are the faces' (``no_face``, ``unreadable``) or the audio's (``no_audio``,
``empty_audio``), and become the item's status like any other.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from ..paths import dataset_dir
from . import PreprocessError
from .audio import SAMPLE_RATE, load_audio, load_channels
from .faces import FaceLoader, rate_frame_count


class AudioVideoLoader:
    """Turns a manifest row into ``{"faces", "audio", "sample_rate", "n_sampled"}``."""

    def __init__(self, faces: FaceLoader, sample_rate: int = SAMPLE_RATE) -> None:
        if faces.frame_rate is None:
            raise ValueError("an audio-visual model needs input.frame_rate for its frames")
        self.faces = faces
        self.sample_rate = sample_rate

    def __call__(self, row: pd.Series) -> dict[str, Any]:
        path = dataset_dir(row["dataset"]) / row["rel_path"]
        crops = self.faces(row)
        audio = load_audio(path, self.sample_rate)
        cap = cv2.VideoCapture(str(path))
        try:
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
        assert self.faces.frame_rate is not None
        return {
            "faces": crops,
            "audio": audio,
            "sample_rate": self.sample_rate,
            "n_sampled": rate_frame_count(n_frames, fps, self.faces.frame_rate),
        }

    def close(self) -> None:
        """Flush the face cache."""
        self.faces.close()


class MouthAudioLoader:
    """Mouth crops and the audio track together, for lip-sync models (AVH-Align):
    ``{"mouths", "audio", "sample_rate"}``. The audio is the whole track from its start, which
    the model aligns with the first mouth frame."""

    def __init__(self, mouths: Any, sample_rate: int = SAMPLE_RATE) -> None:
        self.mouths = mouths
        self.sample_rate = sample_rate

    def __call__(self, row: pd.Series) -> dict[str, Any]:
        crops = self.mouths(row)
        audio = load_audio(dataset_dir(row["dataset"]) / row["rel_path"], self.sample_rate)
        return {"mouths": crops, "audio": audio, "sample_rate": self.sample_rate}

    def close(self) -> None:
        """Flush the face cache."""
        self.mouths.close()


def read_whole_frames(path: Path, pick: Callable[[int], list[int]]) -> np.ndarray:
    """The frames ``pick(frame count)`` names, in that order, as ``[n, h, w, 3]`` RGB uint8.

    Decoded with PyAV, not ``faces.read_video_frames``: both upstreams read video with decord.
    PyAV gave decord's pixels exactly in 21 of 24 reads of 12 MAVOS-DD Hindi videos, where
    OpenCV's colours differ by a few levels, enough to move one AVFF score by 0.19 (checked
    2026-12-25).

    Raises:
        PreprocessError: ``unreadable`` if the file can't be opened or yields no frame.
    """
    import av

    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            n_frames = stream.frames or sum(1 for _ in container.decode(stream))
            container.seek(0)
            wanted = pick(n_frames)
            images: dict[int, np.ndarray] = {}
            for index, frame in enumerate(container.decode(stream)):
                if index in wanted:
                    images[index] = frame.to_ndarray(format="rgb24")
                if index >= wanted[-1]:
                    break
    except (av.FFmpegError, IndexError) as exc:
        raise PreprocessError("unreadable", f"{path}: {exc}") from exc
    if not images:
        raise PreprocessError("unreadable", f"{path}: no frames decoded")
    # a header can promise a few more frames than decode: those take the last one before them
    return np.stack(
        [images[max((i for i in images if i <= w), default=min(images))] for w in wanted]
    )


class WholeFrameAudioLoader:
    """Whole frames spread over a video and its audio, for the audio-visual detectors that crop
    no face (AVFF and MRDF as fine-tuned on MAVOS-DD): ``{"frames", "audio", "sample_rate"}``.

    ``frames`` is ``[n, h, w, 3]`` RGB uint8 at the video's own size. Its indices are
    ``linspace(0, last, clip_frames)`` cut to integers, as both upstreams pick them. A video with
    fewer frames gives them all once, or repeats some when ``repeat_frames`` is set.

    ``audio`` is mono at 16 kHz, or with ``native_audio`` ``[channels, samples]`` at the file's own
    rate, for a model whose filterbanks span whatever band the file has.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.clip_frames = int(spec["clip_frames"])
        self.repeat = bool(spec.get("repeat_frames", False))
        self.native_audio = bool(spec.get("native_audio", False))

    def indices(self, n_frames: int) -> list[int]:
        """The frames to read, in order; an index repeats only with ``repeat_frames``."""
        if n_frames <= 0:
            return []
        k = self.clip_frames if self.repeat else min(self.clip_frames, n_frames)
        return [int(i) for i in np.linspace(0, n_frames - 1, k).astype(int)]

    def __call__(self, row: pd.Series) -> dict[str, Any]:
        path = dataset_dir(row["dataset"]) / row["rel_path"]
        frames = read_whole_frames(path, self.indices)
        if self.native_audio:
            wave, rate = load_channels(path)
            audio = wave.T
        else:
            audio, rate = load_audio(path), SAMPLE_RATE
        return {"frames": frames, "audio": audio, "sample_rate": rate}
