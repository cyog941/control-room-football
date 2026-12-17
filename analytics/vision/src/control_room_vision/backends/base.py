"""Perception interface independent of any model vendor."""

from typing import Protocol, runtime_checkable

from control_room_vision.contracts import PerceptionResult
from control_room_vision.video import VideoFrame


@runtime_checkable
class PerceptionBackend(Protocol):
    """Produces image-space objects and pitch landmarks for one video frame."""

    def infer(self, frame: VideoFrame) -> PerceptionResult:
        """Run perception for one frame without publishing tactical coordinates."""

        ...

