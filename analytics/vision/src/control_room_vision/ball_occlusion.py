"""Bounded causal recovery for a briefly occluded calibrated ball."""

from __future__ import annotations

from math import hypot, isfinite
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.contracts import (
    BallEvidenceSource,
    BoundingBox,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
)


class BallOcclusionConfig(BaseModel):
    """Frozen live-safe limits for short ball forecasts."""

    model_config = ConfigDict(frozen=True)

    maximum_age_frames: Literal[2] = 2
    maximum_speed_mps: float = Field(default=45.0, gt=0)
    reliability_decay: float = Field(default=0.65, gt=0, lt=1)
    maximum_homography_age_frames: Literal[4] = 4

    @model_validator(mode="after")
    def validate_frozen_float_policy(self) -> Self:
        if self.maximum_speed_mps != 45.0:
            raise ValueError("maximum speed must remain 45 m/s")
        if self.reliability_decay != 0.65:
            raise ValueError("reliability decay must remain 0.65")
        return self


def _observed_ball(frame: TrackFrame) -> TrackedObject | None:
    return max(
        (
            item
            for item in frame.objects
            if (
                item.object_class is ObjectClass.BALL
                and item.evidence_source is BallEvidenceSource.OBSERVED
            )
        ),
        key=lambda item: item.confidence,
        default=None,
    )


def _without_forecast_balls(frame: TrackFrame) -> TrackFrame:
    objects = tuple(
        item
        for item in frame.objects
        if not (
            item.object_class is ObjectClass.BALL
            and item.evidence_source is BallEvidenceSource.FORECAST
        )
    )
    return frame.model_copy(update={"objects": objects})


def _projection_for_frame(
    frame_index: int,
    homographies: GroundHomographySequence,
    maximum_age_frames: int,
) -> FrameGroundHomography | None:
    eligible = [
        item
        for item in homographies.projections
        if (
            item.frame_index <= frame_index
            and frame_index - item.frame_index <= maximum_age_frames
        )
    ]
    return max(eligible, key=lambda item: item.frame_index, default=None)


def _pitch_to_image(
    pitch_x: float,
    pitch_y: float,
    projection: FrameGroundHomography,
) -> tuple[float, float] | None:
    ground_to_image = np.asarray(
        projection.ground_homography,
        dtype=np.float64,
    )
    centered_pitch = np.asarray(
        [pitch_x - 52.5, pitch_y - 34.0, 1.0],
        dtype=np.float64,
    )
    image = ground_to_image @ centered_pitch
    denominator = float(image[2])
    if not isfinite(denominator) or abs(denominator) < 1e-9:
        return None
    image_x = float(image[0] / denominator)
    image_y = float(image[1] / denominator)
    if not (isfinite(image_x) and isfinite(image_y)):
        return None
    return image_x, image_y


def _translated_box(
    observed: TrackedObject,
    *,
    image_x: float,
    image_y: float,
    source_width: int,
    source_height: int,
) -> BoundingBox | None:
    box = observed.image_box
    if box is None:
        return None
    width = box.x_max - box.x_min
    height = box.y_max - box.y_min
    values = {
        "x_min": image_x - width / 2,
        "y_min": image_y - height,
        "x_max": image_x + width / 2,
        "y_max": image_y,
    }
    if (
        values["x_min"] < 0
        or values["y_min"] < 0
        or values["x_max"] > source_width
        or values["y_max"] > source_height
    ):
        return None
    return BoundingBox.model_validate(values)


def _validate_frame_order(frames: list[TrackFrame]) -> None:
    if any(
        current.frame_index <= previous.frame_index
        for previous, current in zip(frames, frames[1:], strict=False)
    ):
        raise ValueError("track frames must have strictly increasing indices")


def recover_ball_occlusions(
    *,
    frames: list[TrackFrame],
    homographies: GroundHomographySequence,
    camera_cut_frames: set[int],
    config: BallOcclusionConfig,
) -> list[TrackFrame]:
    """Publish at most two causal pitch-space forecasts after observations."""

    _validate_frame_order(frames)
    history: list[tuple[int, float, TrackedObject]] = []
    recovered: list[TrackFrame] = []

    for source_frame in frames:
        frame = _without_forecast_balls(source_frame)
        if source_frame.frame_index in camera_cut_frames:
            history = []
        observed = _observed_ball(frame)
        if not frame.quality.usable:
            history = []
            recovered.append(frame)
            continue
        if observed is not None:
            if observed.pitch_x is None or observed.pitch_y is None:
                history = []
            else:
                history.append(
                    (frame.frame_index, frame.timestamp_s, observed)
                )
                history = history[-2:]
            recovered.append(frame)
            continue
        if len(history) < 2:
            recovered.append(frame)
            continue

        latest_frame, latest_time, latest = history[-1]
        _earlier_frame, earlier_time, earlier = history[-2]
        age_frames = frame.frame_index - latest_frame
        if age_frames <= 0:
            raise ValueError(
                "track frames must have strictly increasing indices"
            )
        if age_frames > config.maximum_age_frames:
            history = []
            recovered.append(frame)
            continue
        if (
            latest.pitch_x is None
            or latest.pitch_y is None
            or earlier.pitch_x is None
            or earlier.pitch_y is None
        ):
            history = []
            recovered.append(frame)
            continue

        observation_elapsed = latest_time - earlier_time
        forecast_elapsed = frame.timestamp_s - latest_time
        if observation_elapsed <= 0 or forecast_elapsed <= 0:
            history = []
            recovered.append(frame)
            continue
        try:
            velocity_x = (
                latest.pitch_x - earlier.pitch_x
            ) / observation_elapsed
            velocity_y = (
                latest.pitch_y - earlier.pitch_y
            ) / observation_elapsed
        except OverflowError:
            history = []
            recovered.append(frame)
            continue
        speed = hypot(velocity_x, velocity_y)
        if not isfinite(speed) or speed > config.maximum_speed_mps:
            history = []
            recovered.append(frame)
            continue

        pitch_x = latest.pitch_x + velocity_x * forecast_elapsed
        pitch_y = latest.pitch_y + velocity_y * forecast_elapsed
        if (
            not isfinite(pitch_x)
            or not isfinite(pitch_y)
            or not 0 <= pitch_x <= 105
            or not 0 <= pitch_y <= 68
        ):
            history = []
            recovered.append(frame)
            continue
        projection = _projection_for_frame(
            frame.frame_index,
            homographies,
            config.maximum_homography_age_frames,
        )
        if projection is None:
            history = []
            recovered.append(frame)
            continue
        image_point = _pitch_to_image(pitch_x, pitch_y, projection)
        if image_point is None:
            history = []
            recovered.append(frame)
            continue
        image_x, image_y = image_point
        if (
            not 0 <= image_x <= frame.source_width
            or not 0 <= image_y <= frame.source_height
        ):
            history = []
            recovered.append(frame)
            continue

        forecast = latest.model_copy(
            update={
                "image_box": _translated_box(
                    latest,
                    image_x=image_x,
                    image_y=image_y,
                    source_width=frame.source_width,
                    source_height=frame.source_height,
                ),
                "image_x": image_x,
                "image_y": image_y,
                "raw_pitch_x": pitch_x,
                "raw_pitch_y": pitch_y,
                "pitch_x": pitch_x,
                "pitch_y": pitch_y,
                "evidence_source": BallEvidenceSource.FORECAST,
                "evidence_age_frames": age_frames,
                "evidence_reliability": (
                    config.reliability_decay**age_frames
                ),
            }
        )
        recovered.append(
            frame.model_copy(update={"objects": (*frame.objects, forecast)})
        )

    return recovered
