"""Typed, deterministic video decoding."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


class VideoError(RuntimeError):
    """Base error for video ingestion failures."""


class VideoOpenError(VideoError):
    """Raised when OpenCV cannot open a video source."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"Could not open video: {path}")
        self.path = path


class InvalidVideoMetadataError(VideoError):
    """Raised when required video metadata is absent or invalid."""


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Metadata required to replay a video deterministically."""

    width: int
    height: int
    fps: float
    frame_count: int


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """One decoded BGR frame with a stable source timestamp."""

    index: int
    timestamp_s: float
    image: NDArray[np.uint8]


def _open_capture(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoOpenError(path)
    return capture


def _positive_fps(capture: cv2.VideoCapture) -> float:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        raise InvalidVideoMetadataError("fps must be positive")
    return fps


def read_video_metadata(path: Path) -> VideoMetadata:
    """Read the replay metadata for a local video."""

    capture = _open_capture(path)
    try:
        fps = _positive_fps(capture)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise InvalidVideoMetadataError("video dimensions must be positive")
        if frame_count < 0:
            raise InvalidVideoMetadataError("frame count cannot be negative")
        return VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
        )
    finally:
        capture.release()


def iter_frames(path: Path) -> Iterator[VideoFrame]:
    """Yield decoded frames in source order with timestamps derived from FPS."""

    capture = _open_capture(path)
    try:
        fps = _positive_fps(capture)
        index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            yield VideoFrame(
                index=index,
                timestamp_s=index / fps,
                image=np.asarray(image, dtype=np.uint8),
            )
            index += 1
    finally:
        capture.release()

