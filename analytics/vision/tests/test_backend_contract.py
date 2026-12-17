import numpy as np
import pytest
from control_room_vision.backends.base import PerceptionBackend
from control_room_vision.backends.fake import (
    FakePerceptionBackend,
    MissingPerceptionResultError,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
    PerceptionResult,
)
from control_room_vision.video import VideoFrame


def perception_result(frame_index: int = 0) -> PerceptionResult:
    return PerceptionResult(
        frame_index=frame_index,
        detections=(
            ImageDetection(
                object_class=ObjectClass.PLAYER,
                confidence=0.92,
                box=BoundingBox(x_min=10, y_min=10, x_max=20, y_max=30),
            ),
        ),
    )


def video_frame(index: int = 0) -> VideoFrame:
    return VideoFrame(
        index=index,
        timestamp_s=index / 25,
        image=np.zeros((64, 96, 3), dtype=np.uint8),
    )


def test_fake_backend_returns_configured_result() -> None:
    backend = FakePerceptionBackend(results={0: perception_result()})

    assert isinstance(backend, PerceptionBackend)
    assert backend.infer(video_frame()).frame_index == 0


def test_fake_backend_rejects_missing_frame_result() -> None:
    backend = FakePerceptionBackend(results={})

    with pytest.raises(MissingPerceptionResultError, match="frame 4"):
        backend.infer(video_frame(index=4))


def test_fake_backend_rejects_mismatched_result_index() -> None:
    with pytest.raises(ValueError, match="mapping key must match"):
        FakePerceptionBackend(results={0: perception_result(frame_index=1)})

