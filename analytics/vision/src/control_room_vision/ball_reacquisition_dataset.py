"""Auditable examples for an owned visual ball-reacquisition verifier."""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
from math import floor, hypot, log
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.ball_tracking import (
    BallTemporalConfig,
    ball_detection_center,
    predict_ball_center,
    select_ball_continuation_candidate,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)

BALL_REACQUISITION_FEATURE_NAMES = (
    "detector_log_confidence",
    "predicted_distance_ratio",
    "last_distance_ratio",
    "prior_velocity_ratio",
    "confidence_margin",
    "normalized_image_y",
)


class BallReacquisitionDatasetModel(BaseModel):
    """Immutable base for verifier training-example evidence."""

    model_config = ConfigDict(frozen=True)


class BallReacquisitionCrop(BallReacquisitionDatasetModel):
    """Integer source-image region resized for the visual verifier."""

    x_min: int = Field(ge=0)
    y_min: int = Field(ge=0)
    x_max: int = Field(gt=0)
    y_max: int = Field(gt=0)


class BallReacquisitionFeatures(BallReacquisitionDatasetModel):
    """Six causal scalar signals paired with one contextual image crop."""

    detector_log_confidence: float
    predicted_distance_ratio: float = Field(ge=0)
    last_distance_ratio: float = Field(ge=0)
    prior_velocity_ratio: float = Field(ge=0)
    confidence_margin: float = Field(ge=0, le=1)
    normalized_image_y: float = Field(ge=0, le=1)

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        """Return the frozen feature order used by the neural network."""

        return (
            self.detector_log_confidence,
            self.predicted_distance_ratio,
            self.last_distance_ratio,
            self.prior_velocity_ratio,
            self.confidence_margin,
            self.normalized_image_y,
        )


class BallReacquisitionExample(BallReacquisitionDatasetModel):
    """One detector proposal with an independent professional label."""

    sequence: str = Field(min_length=1)
    source_frame_index: int = Field(ge=1)
    candidate: ImageDetection
    crop: BallReacquisitionCrop
    wide_crop: BallReacquisitionCrop | None = None
    features: BallReacquisitionFeatures
    reacquisition_event: bool
    label: Literal[0, 1]
    ground_truth_center_error_px: float | None = Field(default=None, ge=0)


class BallReacquisitionSequenceManifest(BallReacquisitionDatasetModel):
    """Hash-bound candidate examples for one development-visible match."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal[
        "ball-reacquisition-verifier-v9",
        "ball-reacquisition-verifier-v10",
        "ball-reacquisition-verifier-v11",
        "ball-reacquisition-verifier-v12",
        "ball-reacquisition-verifier-v13",
        "ball-reacquisition-verifier-v14",
    ] = (
        "ball-reacquisition-verifier-v9"
    )
    experiment_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sequence: str = Field(min_length=1)
    frames_root: str = Field(min_length=1)
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
    example_count: int = Field(ge=0)
    positive_count: int = Field(ge=0)
    reacquisition_event_count: int = Field(ge=0)
    positive_reacquisition_event_count: int = Field(ge=0)
    examples: tuple[BallReacquisitionExample, ...]

    @model_validator(mode="after")
    def validate_counts_and_sequence(self) -> Self:
        expected = (
            len(self.examples),
            sum(example.label for example in self.examples),
            sum(example.reacquisition_event for example in self.examples),
            sum(
                example.reacquisition_event and example.label == 1
                for example in self.examples
            ),
        )
        actual = (
            self.example_count,
            self.positive_count,
            self.reacquisition_event_count,
            self.positive_reacquisition_event_count,
        )
        if actual != expected:
            raise ValueError("manifest counts differ from examples")
        if any(
            example.sequence != self.sequence for example in self.examples
        ):
            raise ValueError("manifest examples name a different sequence")
        source_frames = tuple(
            example.source_frame_index for example in self.examples
        )
        if tuple(sorted(set(source_frames))) != source_frames:
            raise ValueError(
                "manifest examples must use unique increasing source frames"
            )
        return self


class BallReacquisitionManifestReference(BallReacquisitionDatasetModel):
    """Hash and audited counts for one local sequence manifest."""

    sequence: str = Field(min_length=1)
    manifest_path: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    example_count: int = Field(ge=0)
    positive_count: int = Field(ge=0)
    reacquisition_event_count: int = Field(ge=0)
    positive_reacquisition_event_count: int = Field(ge=0)


class BallReacquisitionDevelopmentDatasetEvidence(
    BallReacquisitionDatasetModel
):
    """Committed index of local manifests bound to one frozen contract."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal[
        "ball-reacquisition-verifier-v9",
        "ball-reacquisition-verifier-v10",
        "ball-reacquisition-verifier-v11",
        "ball-reacquisition-verifier-v12",
        "ball-reacquisition-verifier-v13",
        "ball-reacquisition-verifier-v14",
    ] = (
        "ball-reacquisition-verifier-v9"
    )
    status: Literal["development_dataset_built"] = (
        "development_dataset_built"
    )
    contract_path: str = Field(min_length=1)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_count: int = Field(ge=1)
    example_count: int = Field(ge=1)
    positive_count: int = Field(ge=0)
    reacquisition_event_count: int = Field(ge=1)
    positive_reacquisition_event_count: int = Field(ge=0)
    sources: tuple[BallReacquisitionManifestReference, ...] = Field(
        min_length=1
    )
    data_policy: str = (
        "Manifests contain metadata only. SoccerNet frames and derived "
        "candidate artifacts remain local under the dataset terms."
    )

    @model_validator(mode="after")
    def validate_source_totals(self) -> Self:
        sequence_names = tuple(source.sequence for source in self.sources)
        if len(set(sequence_names)) != len(sequence_names):
            raise ValueError("development dataset sequences must be unique")
        expected = (
            len(self.sources),
            sum(source.example_count for source in self.sources),
            sum(source.positive_count for source in self.sources),
            sum(source.reacquisition_event_count for source in self.sources),
            sum(
                source.positive_reacquisition_event_count
                for source in self.sources
            ),
        )
        actual = (
            self.source_count,
            self.example_count,
            self.positive_count,
            self.reacquisition_event_count,
            self.positive_reacquisition_event_count,
        )
        if actual != expected:
            raise ValueError("development dataset totals differ from sources")
        return self


def build_ball_reacquisition_manifest(
    *,
    experiment_contract_sha256: str,
    sequence: str,
    frames_root: str,
    frame_width: int,
    frame_height: int,
    examples: tuple[BallReacquisitionExample, ...],
    experiment_id: Literal[
        "ball-reacquisition-verifier-v9",
        "ball-reacquisition-verifier-v10",
        "ball-reacquisition-verifier-v11",
        "ball-reacquisition-verifier-v12",
        "ball-reacquisition-verifier-v13",
        "ball-reacquisition-verifier-v14",
    ] = "ball-reacquisition-verifier-v9",
) -> BallReacquisitionSequenceManifest:
    """Summarize one sequence without copying licensed source frames."""

    return BallReacquisitionSequenceManifest(
        experiment_id=experiment_id,
        experiment_contract_sha256=experiment_contract_sha256,
        sequence=sequence,
        frames_root=frames_root,
        frame_width=frame_width,
        frame_height=frame_height,
        example_count=len(examples),
        positive_count=sum(example.label for example in examples),
        reacquisition_event_count=sum(
            example.reacquisition_event for example in examples
        ),
        positive_reacquisition_event_count=sum(
            example.reacquisition_event and example.label == 1
            for example in examples
        ),
        examples=examples,
    )


def write_ball_reacquisition_manifest(
    manifest: BallReacquisitionSequenceManifest,
    path: Path,
) -> None:
    """Write a compressed local manifest without replacing prior evidence."""

    if path.exists():
        raise FileExistsError(
            f"ball reacquisition manifest already exists: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "xt", encoding="utf-8") as output:
        json.dump(manifest.model_dump(mode="json"), output, sort_keys=True)
        output.write("\n")


def read_ball_reacquisition_manifest(
    path: Path,
) -> BallReacquisitionSequenceManifest:
    """Read one compressed manifest through its strict schema."""

    with gzip.open(path, "rt", encoding="utf-8") as source:
        return BallReacquisitionSequenceManifest.model_validate(
            json.load(source)
        )


def expand_ball_truth_temporally(
    truth_by_frame: Mapping[int, tuple[BoundingBox, ...]],
    *,
    frame_indices: tuple[int, ...],
    radius_frames: int,
) -> dict[int, tuple[BoundingBox, ...]]:
    """Union nearby labels for fast-ball timing and motion-blur tolerance."""

    if radius_frames < 0:
        raise ValueError("temporal truth radius cannot be negative")
    return {
        frame_index: tuple(
            box
            for neighbor in range(
                frame_index - radius_frames,
                frame_index + radius_frames + 1,
            )
            for box in truth_by_frame.get(neighbor, ())
        )
        for frame_index in frame_indices
    }


def _context_crop(
    candidate: ImageDetection,
    *,
    frame_width: int,
    frame_height: int,
    minimum_context_px: int,
    context_scale: float,
) -> BallReacquisitionCrop:
    center_x, center_y = ball_detection_center(candidate)
    candidate_size = max(
        candidate.box.x_max - candidate.box.x_min,
        candidate.box.y_max - candidate.box.y_min,
    )
    side = min(
        min(frame_width, frame_height),
        max(minimum_context_px, int(round(candidate_size * context_scale))),
    )
    x_min = min(max(0, floor(center_x - side / 2)), frame_width - side)
    y_min = min(max(0, floor(center_y - side / 2)), frame_height - side)
    return BallReacquisitionCrop(
        x_min=x_min,
        y_min=y_min,
        x_max=x_min + side,
        y_max=y_min + side,
    )


def _truth_error(
    candidate: ImageDetection,
    truth: tuple[BoundingBox, ...],
) -> float | None:
    if not truth:
        return None
    candidate_x, candidate_y = ball_detection_center(candidate)
    return min(
        hypot(
            candidate_x - ((box.x_min + box.x_max) / 2),
            candidate_y - ((box.y_min + box.y_max) / 2),
        )
        for box in truth
    )


def _motion_features(
    candidate: ImageDetection,
    *,
    history: list[tuple[int, ImageDetection]],
    frame_index: int,
    temporal_config: BallTemporalConfig,
    confidence_margin: float,
    frame_height: int,
) -> BallReacquisitionFeatures:
    candidate_x, candidate_y = ball_detection_center(candidate)
    predicted_ratio = 0.0
    last_ratio = 0.0
    velocity_ratio = 0.0
    if history:
        last_frame, last_detection = history[-1]
        sample_distance = (
            frame_index - last_frame
        ) / temporal_config.nominal_frame_step
        radius = (
            temporal_config.maximum_displacement_px_per_sample
            * sample_distance
        )
        predicted_x, predicted_y = predict_ball_center(
            history,
            frame_index=frame_index,
            use_velocity=temporal_config.use_velocity,
        )
        last_x, last_y = ball_detection_center(last_detection)
        predicted_ratio = hypot(
            candidate_x - predicted_x,
            candidate_y - predicted_y,
        ) / radius
        last_ratio = hypot(
            candidate_x - last_x,
            candidate_y - last_y,
        ) / radius
        if len(history) >= 2:
            previous_frame, previous = history[-2]
            previous_x, previous_y = ball_detection_center(previous)
            elapsed_samples = (
                (last_frame - previous_frame)
                / temporal_config.nominal_frame_step
            )
            velocity_per_sample = hypot(
                last_x - previous_x,
                last_y - previous_y,
            ) / elapsed_samples
            velocity_ratio = (
                velocity_per_sample
                / temporal_config.maximum_displacement_px_per_sample
            )
    return BallReacquisitionFeatures(
        detector_log_confidence=log(max(candidate.confidence, 1e-9)),
        predicted_distance_ratio=predicted_ratio,
        last_distance_ratio=last_ratio,
        prior_velocity_ratio=velocity_ratio,
        confidence_margin=confidence_margin,
        normalized_image_y=candidate_y / frame_height,
    )


def build_ball_reacquisition_examples(
    *,
    sequence: str,
    candidates_by_frame: Mapping[int, tuple[ImageDetection, ...]],
    truth_by_frame: Mapping[int, tuple[BoundingBox, ...]],
    temporal_config: BallTemporalConfig,
    frame_width: int,
    frame_height: int,
    candidate_confidence_floor: float,
    maximum_center_error_px: float,
    minimum_context_px: int,
    context_scale: float,
    wide_minimum_context_px: int | None = None,
    wide_context_scale: float | None = None,
) -> tuple[BallReacquisitionExample, ...]:
    """Build causal candidate examples while replaying the unchanged v7 tracker."""

    if temporal_config.reacquisition_threshold is not None:
        raise ValueError("example construction requires the base v7 policy")
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("source frame dimensions must be positive")
    if not 0 <= candidate_confidence_floor <= 1:
        raise ValueError("candidate confidence floor must be between zero and one")
    if maximum_center_error_px <= 0:
        raise ValueError("maximum center error must be positive")
    if minimum_context_px <= 0 or context_scale <= 0:
        raise ValueError("crop context settings must be positive")
    if (wide_minimum_context_px is None) != (wide_context_scale is None):
        raise ValueError("wide crop settings must be provided together")
    if (
        wide_minimum_context_px is not None
        and wide_minimum_context_px <= 0
    ) or (wide_context_scale is not None and wide_context_scale <= 0):
        raise ValueError("wide crop settings must be positive")

    history: list[tuple[int, ImageDetection]] = []
    gap_samples = 0
    examples: list[BallReacquisitionExample] = []
    for frame_index in sorted(candidates_by_frame):
        candidates = candidates_by_frame[frame_index]
        if frame_index < 0:
            raise ValueError("frame indices must be non-negative")
        if any(
            candidate.object_class is not ObjectClass.BALL
            for candidate in candidates
        ):
            raise ValueError("example construction accepts only ball candidates")

        protected = (
            bool(history)
            and gap_samples <= temporal_config.maximum_gap_samples
        )
        continuation = (
            select_ball_continuation_candidate(
                candidates,
                history=history,
                frame_index=frame_index,
                config=temporal_config,
            )
            if protected
            else None
        )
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
        if candidate is not None:
            ordered_confidences = sorted(
                (item.confidence for item in eligible),
                reverse=True,
            )
            margin = candidate.confidence - (
                ordered_confidences[1]
                if len(ordered_confidences) > 1
                else 0
            )
            error = _truth_error(
                candidate,
                truth_by_frame.get(frame_index, ()),
            )
            examples.append(
                BallReacquisitionExample(
                    sequence=sequence,
                    source_frame_index=frame_index + 1,
                    candidate=candidate,
                    crop=_context_crop(
                        candidate,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        minimum_context_px=minimum_context_px,
                        context_scale=context_scale,
                    ),
                    wide_crop=(
                        _context_crop(
                            candidate,
                            frame_width=frame_width,
                            frame_height=frame_height,
                            minimum_context_px=wide_minimum_context_px,
                            context_scale=wide_context_scale,
                        )
                        if wide_minimum_context_px is not None
                        and wide_context_scale is not None
                        else None
                    ),
                    features=_motion_features(
                        candidate,
                        history=history,
                        frame_index=frame_index,
                        temporal_config=temporal_config,
                        confidence_margin=margin,
                        frame_height=frame_height,
                    ),
                    reacquisition_event=protected and continuation is None,
                    label=(
                        1
                        if error is not None
                        and error <= maximum_center_error_px
                        else 0
                    ),
                    ground_truth_center_error_px=error,
                )
            )

        selected = continuation
        if selected is None and not protected:
            selected = max(
                (
                    item
                    for item in candidates
                    if item.confidence
                    >= temporal_config.activation_threshold
                ),
                key=lambda item: item.confidence,
                default=None,
            )
        if selected is None:
            gap_samples += 1
            continue
        history.append((frame_index, selected))
        history = history[-2:]
        gap_samples = 0
    return tuple(examples)
