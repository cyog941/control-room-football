"""Deterministic perception backend for pipeline and contract testing."""

from dataclasses import dataclass

from control_room_vision.contracts import PerceptionResult
from control_room_vision.video import VideoFrame


class MissingPerceptionResultError(KeyError):
    """Raised when a fake fixture has no output for the requested frame."""


@dataclass(frozen=True, slots=True)
class FakePerceptionBackend:
    """Returns pre-validated perception results by frame index."""

    results: dict[int, PerceptionResult]

    def __post_init__(self) -> None:
        for frame_index, result in self.results.items():
            if frame_index != result.frame_index:
                raise ValueError("mapping key must match perception result frame index")

    def infer(self, frame: VideoFrame) -> PerceptionResult:
        try:
            return self.results[frame.index]
        except KeyError as error:
            raise MissingPerceptionResultError(
                f"No configured perception result for frame {frame.index}"
            ) from error

