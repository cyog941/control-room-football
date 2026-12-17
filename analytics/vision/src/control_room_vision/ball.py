"""Explicit temporal state for a small, fast, frequently occluded football."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BallState(StrEnum):
    """How a ball position was obtained."""

    OBSERVED = "observed"
    INTERPOLATED = "interpolated"
    MISSING = "missing"


class BallObservation(BaseModel):
    """One frame-level ball state with no invented position when missing."""

    model_config = ConfigDict(frozen=True)

    frame_index: int = Field(ge=0)
    state: BallState
    confidence: float = Field(default=0.0, ge=0, le=1)
    image_x: float | None = Field(default=None, ge=0)
    image_y: float | None = Field(default=None, ge=0)
    pitch_x: float | None = Field(default=None, ge=0, le=105)
    pitch_y: float | None = Field(default=None, ge=0, le=68)
    age_frames: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_coordinate_pairs(self) -> Self:
        if (self.image_x is None) != (self.image_y is None):
            raise ValueError("image ball coordinates must be set together")
        if (self.pitch_x is None) != (self.pitch_y is None):
            raise ValueError("pitch ball coordinates must be set together")
        if self.state is BallState.MISSING and (
            self.image_x is not None or self.pitch_x is not None
        ):
            raise ValueError("missing ball observations cannot publish coordinates")
        if self.state is not BallState.MISSING and self.image_x is None:
            raise ValueError("observed or interpolated balls require image coordinates")
        return self


def _interpolate_optional(
    left: float | None,
    right: float | None,
    fraction: float,
) -> float | None:
    if left is None or right is None:
        return None
    return left + (right - left) * fraction


def interpolate_ball_gaps(
    observations: list[BallObservation],
    *,
    max_gap_frames: int,
    camera_cut_frames: set[int] | None = None,
) -> list[BallObservation]:
    """Interpolate only short gaps bounded by observations in the same camera shot."""

    if max_gap_frames < 0:
        raise ValueError("max_gap_frames cannot be negative")
    if any(
        current.frame_index <= previous.frame_index
        for previous, current in zip(observations, observations[1:], strict=False)
    ):
        raise ValueError("ball observations must be strictly ordered")
    cuts = camera_cut_frames or set()
    result = list(observations)
    observed_positions = [
        index for index, item in enumerate(observations) if item.state is BallState.OBSERVED
    ]
    for left_position, right_position in zip(
        observed_positions,
        observed_positions[1:],
        strict=False,
    ):
        gap = right_position - left_position - 1
        left = observations[left_position]
        right = observations[right_position]
        if gap == 0 or gap > max_gap_frames:
            continue
        if any(left.frame_index < cut <= right.frame_index for cut in cuts):
            continue
        frame_span = right.frame_index - left.frame_index
        for position in range(left_position + 1, right_position):
            current = observations[position]
            if current.state is not BallState.MISSING:
                continue
            fraction = (current.frame_index - left.frame_index) / frame_span
            age = position - left_position
            result[position] = BallObservation(
                frame_index=current.frame_index,
                state=BallState.INTERPOLATED,
                confidence=min(left.confidence, right.confidence) * 0.5,
                image_x=_interpolate_optional(left.image_x, right.image_x, fraction),
                image_y=_interpolate_optional(left.image_y, right.image_y, fraction),
                pitch_x=_interpolate_optional(left.pitch_x, right.pitch_x, fraction),
                pitch_y=_interpolate_optional(left.pitch_y, right.pitch_y, fraction),
                age_frames=age,
            )
    return result
