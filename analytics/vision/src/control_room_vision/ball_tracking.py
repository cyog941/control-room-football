"""Causal temporal selection for ambiguous full-frame ball candidates."""

from __future__ import annotations

from collections.abc import Mapping
from math import hypot, log
from typing import Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.contracts import ImageDetection, ObjectClass


class BallReacquisitionVerifier(Protocol):
    """Decision callback invoked only when causal continuation has failed."""

    def __call__(
        self,
        frame_index: int,
        candidate: ImageDetection,
        eligible_candidates: tuple[ImageDetection, ...],
        history: tuple[tuple[int, ImageDetection], ...],
        /,
    ) -> bool: ...


class BallTemporalConfig(BaseModel):
    """Frozen live-safe policy for starting and continuing one ball track."""

    model_config = ConfigDict(frozen=True)

    activation_threshold: float = Field(ge=0, le=1)
    continuation_threshold: float = Field(ge=0, le=1)
    reacquisition_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    maximum_displacement_px_per_sample: float = Field(gt=0)
    nominal_frame_step: int = Field(ge=1)
    maximum_gap_samples: int = Field(ge=0)
    continuity_weight: float = Field(ge=0)
    use_velocity: bool = True

    @model_validator(mode="after")
    def validate_reacquisition_threshold(self) -> Self:
        if (
            self.reacquisition_threshold is not None
            and self.reacquisition_threshold < self.activation_threshold
        ):
            raise ValueError(
                "reacquisition threshold must not be below activation"
            )
        return self


def ball_detection_center(
    detection: ImageDetection,
) -> tuple[float, float]:
    """Return the image-space center used by every causal ball policy."""

    return (
        (detection.box.x_min + detection.box.x_max) / 2,
        (detection.box.y_min + detection.box.y_max) / 2,
    )


def predict_ball_center(
    history: list[tuple[int, ImageDetection]],
    *,
    frame_index: int,
    use_velocity: bool,
) -> tuple[float, float]:
    last_frame, last_detection = history[-1]
    last_x, last_y = ball_detection_center(last_detection)
    if not use_velocity or len(history) < 2:
        return last_x, last_y
    previous_frame, previous_detection = history[-2]
    previous_x, previous_y = ball_detection_center(previous_detection)
    elapsed = max(1, last_frame - previous_frame)
    forecast_steps = (frame_index - last_frame) / elapsed
    return (
        last_x + ((last_x - previous_x) * forecast_steps),
        last_y + ((last_y - previous_y) * forecast_steps),
    )


def select_ball_continuation_candidate(
    candidates: tuple[ImageDetection, ...],
    *,
    history: list[tuple[int, ImageDetection]],
    frame_index: int,
    config: BallTemporalConfig,
) -> ImageDetection | None:
    last_frame = history[-1][0]
    sample_distance = (
        frame_index - last_frame
    ) / config.nominal_frame_step
    if sample_distance <= 0:
        raise ValueError("candidate frame indices must increase")
    radius = config.maximum_displacement_px_per_sample * sample_distance
    predicted_x, predicted_y = predict_ball_center(
        history,
        frame_index=frame_index,
        use_velocity=config.use_velocity,
    )
    eligible: list[tuple[float, ImageDetection]] = []
    for candidate in candidates:
        if candidate.confidence < config.continuation_threshold:
            continue
        candidate_x, candidate_y = ball_detection_center(candidate)
        distance = hypot(
            candidate_x - predicted_x,
            candidate_y - predicted_y,
        )
        if distance > radius:
            continue
        continuity = config.continuity_weight * (1 - (distance / radius))
        score = log(max(candidate.confidence, 1e-9)) + continuity
        eligible.append((score, candidate))
    if not eligible:
        return None
    return max(eligible, key=lambda item: item[0])[1]


def track_ball_candidates(
    candidates_by_frame: Mapping[int, tuple[ImageDetection, ...]],
    *,
    config: BallTemporalConfig,
) -> dict[int, ImageDetection | None]:
    """Select one causal ball path while resisting isolated confident distractors."""

    selected_by_frame: dict[int, ImageDetection | None] = {}
    history: list[tuple[int, ImageDetection]] = []
    gap_samples = 0
    for frame_index in sorted(candidates_by_frame):
        candidates = candidates_by_frame[frame_index]
        if frame_index < 0:
            raise ValueError("frame indices must be non-negative")
        if any(
            candidate.object_class is not ObjectClass.BALL
            for candidate in candidates
        ):
            raise ValueError("temporal tracker accepts only ball candidates")

        selected: ImageDetection | None = None
        protects_existing_track = (
            bool(history)
            and gap_samples <= config.maximum_gap_samples
        )
        if protects_existing_track:
            selected = select_ball_continuation_candidate(
                candidates,
                history=history,
                frame_index=frame_index,
                config=config,
            )
            if (
                selected is None
                and config.reacquisition_threshold is not None
            ):
                selected = max(
                    (
                        candidate
                        for candidate in candidates
                        if candidate.confidence
                        >= config.reacquisition_threshold
                    ),
                    key=lambda candidate: candidate.confidence,
                    default=None,
                )
        if selected is None and not protects_existing_track:
            selected = max(
                (
                    candidate
                    for candidate in candidates
                    if candidate.confidence >= config.activation_threshold
                ),
                key=lambda candidate: candidate.confidence,
                default=None,
            )

        selected_by_frame[frame_index] = selected
        if selected is None:
            gap_samples += 1
            continue
        history.append((frame_index, selected))
        history = history[-2:]
        gap_samples = 0
    return selected_by_frame


def track_ball_candidates_with_verifier(
    candidates_by_frame: Mapping[int, tuple[ImageDetection, ...]],
    *,
    config: BallTemporalConfig,
    candidate_confidence_floor: float,
    verify: BallReacquisitionVerifier,
) -> dict[int, ImageDetection | None]:
    """Run a verifier inside the causal tracker and update subsequent state."""

    if config.reacquisition_threshold is not None:
        raise ValueError(
            "integrated verifier requires the base policy without a "
            "reacquisition threshold"
        )
    if not 0 <= candidate_confidence_floor <= 1:
        raise ValueError("candidate confidence floor must be between zero and one")
    selected_by_frame: dict[int, ImageDetection | None] = {}
    history: list[tuple[int, ImageDetection]] = []
    gap_samples = 0
    for frame_index in sorted(candidates_by_frame):
        candidates = candidates_by_frame[frame_index]
        if frame_index < 0:
            raise ValueError("candidate frame indices must be non-negative")
        if any(
            candidate.object_class is not ObjectClass.BALL
            for candidate in candidates
        ):
            raise ValueError("temporal tracker accepts only ball candidates")
        protected = (
            bool(history)
            and gap_samples <= config.maximum_gap_samples
        )
        selected = (
            select_ball_continuation_candidate(
                candidates,
                history=history,
                frame_index=frame_index,
                config=config,
            )
            if protected
            else None
        )
        if protected and selected is None:
            eligible = tuple(
                candidate
                for candidate in candidates
                if candidate.confidence >= candidate_confidence_floor
            )
            candidate = max(
                eligible,
                key=lambda item: item.confidence,
                default=None,
            )
            if candidate is not None and verify(
                frame_index,
                candidate,
                eligible,
                tuple(history),
            ):
                selected = candidate
        if selected is None and not protected:
            selected = max(
                (
                    candidate
                    for candidate in candidates
                    if candidate.confidence >= config.activation_threshold
                ),
                key=lambda candidate: candidate.confidence,
                default=None,
            )
        selected_by_frame[frame_index] = selected
        if selected is None:
            gap_samples += 1
            continue
        history.append((frame_index, selected))
        history = history[-2:]
        gap_samples = 0
    return selected_by_frame
