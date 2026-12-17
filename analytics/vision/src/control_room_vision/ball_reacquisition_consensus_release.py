"""Frozen qualification protocol for the v14 verifier consensus."""

from __future__ import annotations

from typing import Literal, Self, cast

from pydantic import Field, model_validator

from control_room_vision.ball_reacquisition_release import (
    BallReacquisitionCalibrationProtocol,
    BallReacquisitionCandidateProtocol,
    BallReacquisitionReleaseModel,
)
from control_room_vision.ball_reacquisition_training import (
    BinaryClassificationMetrics,
    binary_classification_metrics,
)


class BallReacquisitionConsensusQualificationContract(
    BallReacquisitionReleaseModel
):
    """One-shot SNGS081 protocol frozen before any asset access."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v14"] = (
        "ball-reacquisition-verifier-v14"
    )
    registration_policy: Literal[
        "lineage_model_generation_scoring_and_gates_frozen_before_"
        "qualification_download"
    ] = (
        "lineage_model_generation_scoring_and_gates_frozen_before_"
        "qualification_download"
    )
    consensus_contract_path: str = Field(min_length=1)
    consensus_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    consensus_evidence_path: str = Field(min_length=1)
    consensus_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    final_training_evidence_path: str = Field(min_length=1)
    final_training_evidence_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    scratch_checkpoint_path: str = Field(min_length=1)
    scratch_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pretrained_checkpoint_path: str = Field(min_length=1)
    pretrained_checkpoint_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    base_spatial_contract_path: str = Field(min_length=1)
    base_spatial_contract_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    candidate_protocol: BallReacquisitionCandidateProtocol
    calibration_protocol: BallReacquisitionCalibrationProtocol
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    dataset_version: Literal["1.3"] = "1.3"
    dataset_split: Literal["valid"] = "valid"
    qualification_sequence: Literal["SNGS-081"] = "SNGS-081"
    test_sequence: Literal["SNGS-083"] = "SNGS-083"
    first_source_frame: Literal[1] = 1
    frame_count: Literal[750] = 750
    frame_rate: Literal[25] = 25
    image_truth_policy: Literal[
        "bbox_image_independent_of_pitch_validity_plus_or_minus_one_frame"
    ] = "bbox_image_independent_of_pitch_validity_plus_or_minus_one_frame"
    image_truth_temporal_radius_frames: Literal[1] = 1
    maximum_center_error_px: float = Field(default=25.0, gt=0)
    scratch_probability_threshold: float = Field(
        default=0.07,
        ge=0,
        le=1,
    )
    pretrained_probability_threshold: float = Field(
        default=0.05,
        ge=0,
        le=1,
    )
    minimum_normalized_candidate_area: float = Field(
        default=7.233796296296296e-05,
        ge=0,
    )
    decision_policy: Literal[
        "scratch_and_pretrained_probability_and_normalized_area"
    ] = "scratch_and_pretrained_probability_and_normalized_area"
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
        "record_failure_keep_test_sealed_no_parameter_retuning"
    ] = "record_failure_keep_test_sealed_no_parameter_retuning"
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
            0.05,
            150 / (1920 * 1080),
            25.0,
            1,
        )
        actual = (
            self.minimum_precision,
            self.minimum_recall,
            self.scratch_probability_threshold,
            self.pretrained_probability_threshold,
            self.minimum_normalized_candidate_area,
            self.maximum_center_error_px,
            self.image_truth_temporal_radius_frames,
        )
        if actual != expected:
            raise ValueError("v14 release gate must remain frozen")
        return self


class BallReacquisitionConsensusEventPrediction(
    BallReacquisitionReleaseModel
):
    """One auditable consensus decision on a held-out event."""

    source_frame_index: int = Field(ge=1)
    scratch_probability: float = Field(ge=0, le=1)
    pretrained_probability: float = Field(ge=0, le=1)
    normalized_candidate_area: float = Field(ge=0)
    label: Literal[0, 1]
    accepted: bool


class BallReacquisitionConsensusEventScore(
    BallReacquisitionReleaseModel
):
    """Held-out consensus decisions and binary metrics."""

    predictions: tuple[
        BallReacquisitionConsensusEventPrediction,
        ...,
    ] = Field(min_length=1)
    metrics: BinaryClassificationMetrics


class BallReacquisitionConsensusQualificationEvidence(
    BallReacquisitionReleaseModel
):
    """Hash-bound one-shot result from SNGS081."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v14"] = (
        "ball-reacquisition-verifier-v14"
    )
    phase: Literal["qualification"] = "qualification"
    status: Literal["passed", "failed"]
    contract_path: str = Field(min_length=1)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sequence: Literal["SNGS-081"] = "SNGS-081"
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
    event_predictions: tuple[
        BallReacquisitionConsensusEventPrediction,
        ...,
    ] = ()
    scratch_probability_threshold: float = Field(
        default=0.07,
        ge=0,
        le=1,
    )
    pretrained_probability_threshold: float = Field(
        default=0.05,
        ge=0,
        le=1,
    )
    minimum_normalized_candidate_area: float = Field(
        default=7.233796296296296e-05,
        ge=0,
    )
    minimum_precision: float = Field(default=0.8, ge=0, le=1)
    minimum_recall: float = Field(default=0.7, ge=0, le=1)
    reasons: tuple[str, ...]
    test_access_status: Literal[
        "authorized_not_downloaded",
        "not_downloaded_not_inspected",
    ]
    dependency_versions: dict[str, str]
    hardware: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_status_and_authorization(self) -> Self:
        if (
            self.scratch_probability_threshold,
            self.pretrained_probability_threshold,
            self.minimum_normalized_candidate_area,
            self.minimum_precision,
            self.minimum_recall,
            self.minimum_calibration_sample_coverage,
        ) != (
            0.07,
            0.05,
            150 / (1920 * 1080),
            0.8,
            0.7,
            0.9,
        ):
            raise ValueError("v14 qualification metrics gate differs")
        passed = self.status == "passed"
        if (
            self.event_count != len(self.event_predictions)
            or self.event_count
            != self.positive_event_count + self.negative_event_count
            or self.positive_event_count
            != sum(item.label for item in self.event_predictions)
        ):
            raise ValueError("qualification event evidence count differs")
        computed_pass = (
            self.calibration_sample_coverage
            >= self.minimum_calibration_sample_coverage
            and self.event_count >= self.minimum_event_count
            and self.positive_event_count
            >= self.minimum_positive_event_count
            and self.negative_event_count
            >= self.minimum_negative_event_count
            and self.metrics is not None
            and self.metrics.precision >= self.minimum_precision
            and self.metrics.recall >= self.minimum_recall
            and not self.reasons
        )
        if passed != computed_pass:
            raise ValueError("qualification status differs from gates")
        expected_test_status = (
            "authorized_not_downloaded"
            if passed
            else "not_downloaded_not_inspected"
        )
        if self.test_access_status != expected_test_status:
            raise ValueError("test authorization differs from qualification")
        return self


def score_consensus_qualification_events(
    *,
    source_frame_indices: tuple[int, ...],
    scratch_probabilities: tuple[float, ...],
    pretrained_probabilities: tuple[float, ...],
    normalized_candidate_areas: tuple[float, ...],
    labels: tuple[Literal[0, 1], ...],
    scratch_probability_threshold: float,
    pretrained_probability_threshold: float,
    minimum_normalized_candidate_area: float,
) -> BallReacquisitionConsensusEventScore:
    """Apply the frozen consensus rule without smoothing or retuning."""

    lengths = {
        len(source_frame_indices),
        len(scratch_probabilities),
        len(pretrained_probabilities),
        len(normalized_candidate_areas),
        len(labels),
    }
    if lengths == {0} or len(lengths) != 1:
        raise ValueError("qualification event columns differ in length")
    predictions = tuple(
        BallReacquisitionConsensusEventPrediction(
            source_frame_index=frame_index,
            scratch_probability=scratch,
            pretrained_probability=pretrained,
            normalized_candidate_area=area,
            label=label,
            accepted=(
                scratch >= scratch_probability_threshold
                and pretrained >= pretrained_probability_threshold
                and area >= minimum_normalized_candidate_area
            ),
        )
        for frame_index, scratch, pretrained, area, label in zip(
            source_frame_indices,
            scratch_probabilities,
            pretrained_probabilities,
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
    return BallReacquisitionConsensusEventScore(
        predictions=predictions,
        metrics=binary_classification_metrics(
            probabilities=decisions,
            labels=metric_labels,
            threshold=0.5,
        ),
    )
