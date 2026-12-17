from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def video_fixture(tmp_path: Path) -> Iterator[Path]:
    path = tmp_path / "three-frames.avi"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        25.0,
        (96, 64),
    )
    if not writer.isOpened():
        pytest.fail("OpenCV MJPG writer is unavailable")

    for intensity in (0, 80, 160):
        frame = np.full((64, 96, 3), intensity, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    yield path

