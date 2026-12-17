"""Bounded temporal smoothing for stable radar coordinates."""

from dataclasses import dataclass

from control_room_vision.contracts import TrackedObject, TrackFrame


@dataclass(frozen=True, slots=True)
class _TrackState:
    frame_index: int
    pitch_x: float
    pitch_y: float


class TrackSmoother:
    """Smooth coordinates per track without crossing cuts or long observation gaps."""

    def __init__(self, alpha: float = 0.35, max_gap_frames: int = 5) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in the range (0, 1]")
        if max_gap_frames < 0:
            raise ValueError("max_gap_frames cannot be negative")
        self.alpha = alpha
        self.max_gap_frames = max_gap_frames
        self._states: dict[int, _TrackState] = {}
        self._last_frame_index: int | None = None

    def update(self, frame: TrackFrame, *, camera_cut: bool = False) -> TrackFrame:
        """Return a copy with smoothed pitch coordinates and preserved raw values."""

        if (
            self._last_frame_index is not None
            and frame.frame_index < self._last_frame_index
            and not camera_cut
        ):
            raise ValueError("track frames must be supplied in source order")
        if camera_cut:
            self._states.clear()
        self._expire(frame.frame_index)

        smoothed_objects = tuple(
            self._smooth_object(item, frame.frame_index) for item in frame.objects
        )
        self._last_frame_index = frame.frame_index
        return frame.model_copy(update={"objects": smoothed_objects})

    def _expire(self, frame_index: int) -> None:
        expired = [
            track_id
            for track_id, state in self._states.items()
            if frame_index - state.frame_index > self.max_gap_frames
        ]
        for track_id in expired:
            del self._states[track_id]

    def _smooth_object(self, item: TrackedObject, frame_index: int) -> TrackedObject:
        if item.pitch_x is None or item.pitch_y is None:
            return item

        raw_x = item.raw_pitch_x if item.raw_pitch_x is not None else item.pitch_x
        raw_y = item.raw_pitch_y if item.raw_pitch_y is not None else item.pitch_y
        previous = self._states.get(item.track_id)
        if previous is None:
            smooth_x = item.pitch_x
            smooth_y = item.pitch_y
        else:
            smooth_x = self.alpha * item.pitch_x + (1 - self.alpha) * previous.pitch_x
            smooth_y = self.alpha * item.pitch_y + (1 - self.alpha) * previous.pitch_y

        self._states[item.track_id] = _TrackState(
            frame_index=frame_index,
            pitch_x=smooth_x,
            pitch_y=smooth_y,
        )
        values = item.model_dump()
        values.update(
            raw_pitch_x=raw_x,
            raw_pitch_y=raw_y,
            pitch_x=smooth_x,
            pitch_y=smooth_y,
        )
        return TrackedObject.model_validate(values)
