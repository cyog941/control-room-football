"""Camera-cut detection used to reset temporal state safely."""

import cv2
import numpy as np
from numpy.typing import NDArray


def cut_score(
    previous: NDArray[np.uint8],
    current: NDArray[np.uint8],
) -> float:
    """Return normalized mean luminance change in the inclusive range [0, 1]."""

    if previous.shape != current.shape:
        raise ValueError("camera-cut frames must have matching dimensions")
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    difference = cv2.absdiff(previous_gray, current_gray)
    return float(np.mean(difference, dtype=np.float64) / 255.0)


def is_camera_cut(
    previous: NDArray[np.uint8],
    current: NDArray[np.uint8],
    threshold: float = 0.35,
) -> bool:
    """Identify an abrupt visual transition that invalidates temporal tracks."""

    if not 0 <= threshold <= 1:
        raise ValueError("camera-cut threshold must be between 0 and 1")
    return cut_score(previous, current) >= threshold

