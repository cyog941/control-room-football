"""Frozen qualification and release evidence for the owned ball verifier."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.ball_reacquisition_training import (
    BinaryClassificationMetrics,
    binary_classification_metrics,
)


class BallReacquisitionReleaseModel(BaseModel):
    """Immutable base for verifier qualification contracts and evidence."""

    model_config = ConfigDict(frozen=True)


class BallReacquisitionCandidateProtocol(BallReacquisitionReleaseModel):
    """Unchanged proposal-model settings for the held-out sequence."""

    detector_checkpoint_path: str = Field(min_length=1)
    detector_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    frame_stride: Literal[1] = 1
    candidate_floor: float = Field(default=0.001, ge=0, le=1)
    tile_size: Literal[640] = 640
    maximum_detections: Literal[50] = 50
    device: Literal["mps"] = "mps"

    @model_validator(mode="after")
    def validate_candidate_floor(self) -> Self:
        if self.candidate_floor != 0.001:
            raise ValueError("candidate protocol must remain frozen")
        return self


class BallReacquisitionCalibrationProtocol(BallReacquisitionReleaseModel):
    """Hash-bound external PnLCalib adapter inputs and frozen settings."""

    provider: Literal["PnLCalib external research comparator"] = (
        "PnLCalib external research comparator"
    )
    checkout_path: Path
    checkout_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    keypoint_weights_path: Path
    keypoint_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    line_weights_path: Path
    line_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    start_frame: Literal[0] = 0
    sample_count: Literal[150] = 150
    frame_stride: Literal[5] = 5
    device: Literal["cpu"] = "cpu"
    keypoint_threshold: float = Field(default=0.3434, ge=0, le=1)
    line_threshold: float = Field(default=0.7867, ge=0, le=1)
    maximum_reprojection_error: float = Field(default=50.0, gt=0)
    pnl_refine: Literal[False] = False
    minimum_sample_coverage: float = Field(default=0.9, ge=0, le=1)

    @model_validator(mode="after")
    def validate_calibration_settings(self) -> Self:
        if (
            self.keypoint_threshold,
            self.line_threshold,
            self.maximum_reprojection_error,
            self.minimum_sample_coverage,
        ) != (0.3434, 0.7867, 50.0, 0.9):
            raise ValueError("calibration protocol must remain frozen")
        return self


class BallReacquisitionQualificationContract(
    BallReacquisitionReleaseModel
):
    """One-shot SNGS080 protocol frozen before any asset access."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v11"] = (
        "ball-reacquisition-verifier-v11"
    )
    registration_policy: Literal[
        "lineage_model_generation_scoring_and_gates_frozen_before_"
        "qualification_download"
    ] = (
        "lineage_model_generation_scoring_and_gates_frozen_before_"
        "qualification_download"
    )
    policy_contract_path: str = Field(min_length=1)
    policy_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    policy_evidence_path: str = Field(min_length=1)
    policy_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    final_training_evidence_path: str = Field(min_length=1)
    final_training_evidence_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    verifier_checkpoint_path: str = Field(min_length=1)
    verifier_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_spatial_contract_path: str = Field(min_length=1)
    base_spatial_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_protocol: BallReacquisitionCandidateProtocol
    calibration_protocol: BallReacquisitionCalibrationProtocol
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    dataset_version: Literal["1.3"] = "1.3"
    dataset_split: Literal["valid"] = "valid"
    qualification_sequence: Literal["SNGS-080"] = "SNGS-080"
    test_sequence: Literal["SNGS-083"] = "SNGS-083"
    first_source_frame: Literal[1] = 1
    frame_count: Literal[750] = 750
    frame_rate: Literal[25] = 25
    image_truth_policy: Literal[
        "bbox_image_independent_of_pitch_validity"
    ] = "bbox_image_independent_of_pitch_validity"
    maximum_center_error_px: float = Field(default=25.0, gt=0)
    probability_threshold: float = Field(default=0.07, ge=0, le=1)
    minimum_normalized_candidate_area: float = Field(
        default=7.233796296296296e-05,
        ge=0,
    )
    decision_policy: Literal[
        "verifier_probability_and_resolution_normalized_candidate_area"
    ] = (
        "verifier_probability_and_resolution_normalized_candidate_area"
    )
    evaluation_scope: Literal["reacquisition_events_only"] = (
        "reacquisition_events_only"
    )
    minimum_precision: float = Field(default=0.8, ge=0, le=1)
    minimum_recall: float = Field(default=0.7, ge=0, le=1)
    minimum_event_count: Literal[5] = 5
    minimum_positive_event_count: Literal[3] = 3
    minimum_negative_event_count: Literal[1] = 1
    policy: Literal["qualification_only_no_parameter_selection"] = (
        "qualification_only_no_parameter_selection"
    )
    failure_policy: Literal[
        "record_failure_keep_test_sealed_no_threshold_or_size_retuning"
    ] = "record_failure_keep_test_sealed_no_threshold_or_size_retuning"
    qualification_access_status: Literal[
        "authorized_not_downloaded_not_inspected"
    ] = "authorized_not_downloaded_not_inspected"
    test_access_status: Literal["not_downloaded_not_inspected"] = (
        "not_downloaded_not_inspected"
    )
    data_policy: str = (
        "SoccerNet assets and all derived frames, video, labels, calibration, "
        "candidates, manifests, and checkpoints remain local under the "
        "dataset terms."
    )

    @model_validator(mode="after")
    def validate_frozen_release_gate(self) -> Self:
        expected = (
            0.8,
            0.7,
            0.07,
            150 / (1920 * 1080),
            25.0,
        )
        actual = (
            self.minimum_precision,
            self.minimum_recall,
            self.probability_threshold,
            self.minimum_normalized_candidate_area,
            self.maximum_center_error_px,
        )
        if actual != expected:
            raise ValueError("release gate must remain frozen")
        return self


class BallReacquisitionEventPrediction(BallReacquisitionReleaseModel):
    """One auditable held-out verifier decision."""

    source_frame_index: int = Field(ge=1)
    probability: float = Field(ge=0, le=1)
    normalized_candidate_area: float = Field(ge=0)
    label: Literal[0, 1]
    accepted: bool


class BallReacquisitionEventScore(BallReacquisitionReleaseModel):
    """Predictions and component metrics from one held-out sequence."""

    predictions: tuple[BallReacquisitionEventPrediction, ...] = Field(
        min_length=1
    )
    metrics: BinaryClassificationMetrics


def score_ball_reacquisition_events(
    *,
    source_frame_indices: tuple[int, ...],
    probabilities: tuple[float, ...],
    normalized_candidate_areas: tuple[float, ...],
    labels: tuple[Literal[0, 1], ...],
    probability_threshold: float,
    minimum_normalized_candidate_area: float,
) -> BallReacquisitionEventScore:
    """Apply the frozen conjunctive decision and score it without smoothing."""

    lengths = {
        len(source_frame_indices),
        len(probabilities),
        len(normalized_candidate_areas),
        len(labels),
    }
    if lengths == {0} or len(lengths) != 1:
        raise ValueError("qualification event columns differ in length")
    predictions = tuple(
        BallReacquisitionEventPrediction(
            source_frame_index=frame_index,
            probability=probability,
            normalized_candidate_area=area,
            label=label,
            accepted=(
                probability >= probability_threshold
                and area >= minimum_normalized_candidate_area
            ),
        )
        for frame_index, probability, area, label in zip(
            source_frame_indices,
            probabilities,
            normalized_candidate_areas,
            labels,
            strict=True,
        )
    )
    decisions = tuple(
        1.0 if prediction.accepted else 0.0
        for prediction in predictions
    )
    metric_labels = cast(
        tuple[Literal[0, 1], ...],
        tuple(prediction.label for prediction in predictions),
    )
    return BallReacquisitionEventScore(
        predictions=predictions,
        metrics=binary_classification_metrics(
            probabilities=decisions,
            labels=metric_labels,
            threshold=0.5,
        ),
    )


class BallReacquisitionQualificationEvidence(
    BallReacquisitionReleaseModel
):
    """Hash-bound result from one untouched qualification sequence."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v11"] = (
        "ball-reacquisition-verifier-v11"
    )
    phase: Literal["qualification"] = "qualification"
    status: Literal["passed", "failed"]
    contract_path: str = Field(min_length=1)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sequence: Literal["SNGS-080"] = "SNGS-080"
    source_video_path: str = Field(min_length=1)
    source_video_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    labels_path: str = Field(min_length=1)
    labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_cache_path: str = Field(min_length=1)
    candidate_cache_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    homographies_path: str = Field(min_length=1)
    homographies_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_path: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_projection_count: int = Field(ge=0)
    calibration_sample_coverage: float = Field(ge=0, le=1)
    candidate_frame_count: int = Field(ge=0)
    event_count: int = Field(ge=0)
    positive_event_count: int = Field(ge=0)
    negative_event_count: int = Field(ge=0)
    minimum_event_count: Literal[5] = 5
    minimum_positive_event_count: Literal[3] = 3
    minimum_negative_event_count: Literal[1] = 1
    minimum_calibration_sample_coverage: float = Field(
        default=0.9,
        ge=0,
        le=1,
    )
    metrics: BinaryClassificationMetrics | None
    event_predictions: tuple[BallReacquisitionEventPrediction, ...] = ()
    probability_threshold: float = Field(default=0.07, ge=0, le=1)
    minimum_normalized_candidate_area: float = Field(
        default=7.233796296296296e-05,
        ge=0,
    )
    minimum_precision: float = Field(default=0.8, ge=0, le=1)
    minimum_recall: float = Field(default=0.7, ge=0, le=1)
    reasons: tuple[str, ...]
    test_access_status: Literal[
        "authorized_not_downloaded", "not_downloaded_not_inspected"
    ]
    dependency_versions: dict[str, str]
    hardware: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_status_and_authorization(self) -> Self:
        if (
            self.probability_threshold,
            self.minimum_normalized_candidate_area,
            self.minimum_precision,
            self.minimum_recall,
            self.minimum_calibration_sample_coverage,
        ) != (0.07, 150 / (1920 * 1080), 0.8, 0.7, 0.9):
            raise ValueError("qualification metrics gate differs")
        passed = self.status == "passed"
        if (
            self.event_count != len(self.event_predictions)
            or self.event_count
            != self.positive_event_count + self.negative_event_count
            or self.positive_event_count
            != sum(item.label for item in self.event_predictions)
        ):
            raise ValueError("qualification event evidence count differs")
        if passed != (not self.reasons):
            raise ValueError("qualification status differs from reasons")
        if passed and (
            self.metrics is None
            or self.metrics.precision < self.minimum_precision
            or self.metrics.recall < self.minimum_recall
            or self.event_count < self.minimum_event_count
            or self.positive_event_count
            < self.minimum_positive_event_count
            or self.negative_event_count
            < self.minimum_negative_event_count
            or self.calibration_sample_coverage
            < self.minimum_calibration_sample_coverage
            or self.test_access_status != "authorized_not_downloaded"
        ):
            raise ValueError("passing qualification evidence is inconsistent")
        if not passed and self.test_access_status != (
            "not_downloaded_not_inspected"
        ):
            raise ValueError("failed qualification cannot authorize test")
        return self
