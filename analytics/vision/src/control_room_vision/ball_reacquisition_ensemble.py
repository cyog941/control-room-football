"""Leakage-safe consensus between complementary ball verifiers."""

from __future__ import annotations

from typing import Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.ball_reacquisition_training import (
    BinaryClassificationMetrics,
    binary_classification_metrics,
)


class BallReacquisitionConsensusModel(BaseModel):
    """Immutable base for v14 consensus contracts and evidence."""

    model_config = ConfigDict(frozen=True)


class BallReacquisitionConsensusContract(
    BallReacquisitionConsensusModel
):
    """Frozen v14 component lineage, grid, and release isolation."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v14"] = (
        "ball-reacquisition-verifier-v14"
    )
    scratch_cross_validation_path: str = Field(min_length=1)
    scratch_cross_validation_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    pretrained_cross_validation_path: str = Field(min_length=1)
    pretrained_cross_validation_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    predecessor_failure_path: str = Field(min_length=1)
    predecessor_failure_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_evidence_path: str = Field(min_length=1)
    dataset_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    component_combination: Literal["logical_and"] = "logical_and"
    scratch_probability_threshold: float = Field(
        default=0.07,
        ge=0,
        le=1,
    )
    pretrained_probability_thresholds: tuple[float, ...] = tuple(
        index / 100 for index in range(5, 55, 5)
    )
    minimum_normalized_candidate_area: float = Field(
        default=7.233796296296296e-05,
        ge=0,
    )
    candidate_area_policy: Literal[
        "bbox_area_divided_by_frame_area"
    ] = "bbox_area_divided_by_frame_area"
    selection_policy: Literal[
        "maximize_minimum_fold_recall_subject_to_every_fold_gates_then_"
        "pooled_f1"
    ] = (
        "maximize_minimum_fold_recall_subject_to_every_fold_gates_then_"
        "pooled_f1"
    )
    minimum_precision: float = Field(default=0.9, ge=0, le=1)
    minimum_recall: float = Field(default=0.5, ge=0, le=1)
    gate_scope: Literal["every_fold_and_pooled_oof"] = (
        "every_fold_and_pooled_oof"
    )
    qualification_sequence: str = Field(min_length=1)
    test_sequence: str = Field(min_length=1)
    qualification_access_status: Literal[
        "not_downloaded_not_inspected"
    ] = "not_downloaded_not_inspected"
    test_access_status: Literal["not_downloaded_not_inspected"] = (
        "not_downloaded_not_inspected"
    )

    @model_validator(mode="after")
    def validate_frozen_consensus(self) -> Self:
        if self.qualification_sequence == self.test_sequence:
            raise ValueError(
                "qualification and test sequences must remain distinct"
            )
        expected_thresholds = tuple(
            index / 100 for index in range(5, 55, 5)
        )
        if (
            self.scratch_probability_threshold,
            self.pretrained_probability_thresholds,
            self.minimum_normalized_candidate_area,
            self.minimum_precision,
            self.minimum_recall,
        ) != (
            0.07,
            expected_thresholds,
            150 / (1920 * 1080),
            0.9,
            0.5,
        ):
            raise ValueError("v14 consensus policy must remain frozen")
        return self


class BallReacquisitionConsensusFold(BallReacquisitionConsensusModel):
    """Paired out-of-fold predictions with one shared truth vector."""

    fold_index: int = Field(ge=0)
    held_out_sequences: tuple[str, ...] = Field(min_length=1)
    scratch_probabilities: tuple[float, ...] = Field(min_length=1)
    pretrained_probabilities: tuple[float, ...] = Field(min_length=1)
    labels: tuple[Literal[0, 1], ...] = Field(min_length=1)
    normalized_candidate_areas: tuple[float, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rows(self) -> Self:
        lengths = {
            len(self.scratch_probabilities),
            len(self.pretrained_probabilities),
            len(self.labels),
            len(self.normalized_candidate_areas),
        }
        if len(lengths) != 1:
            raise ValueError("consensus fold columns differ in length")
        if any(
            not 0 <= probability <= 1
            for probability in (
                *self.scratch_probabilities,
                *self.pretrained_probabilities,
            )
        ):
            raise ValueError("consensus probabilities must be in range")
        if any(area < 0 for area in self.normalized_candidate_areas):
            raise ValueError("candidate areas must be non-negative")
        return self


class BallReacquisitionConsensusScore(BallReacquisitionConsensusModel):
    """Pooled and per-fold metrics for one consensus threshold."""

    scratch_probability_threshold: float = Field(ge=0, le=1)
    pretrained_probability_threshold: float = Field(ge=0, le=1)
    minimum_normalized_candidate_area: float = Field(ge=0)
    pooled: BinaryClassificationMetrics
    folds: tuple[BinaryClassificationMetrics, ...] = Field(min_length=1)


def _decisions(
    fold: BallReacquisitionConsensusFold,
    *,
    scratch_probability_threshold: float,
    pretrained_probability_threshold: float,
    minimum_normalized_candidate_area: float,
) -> tuple[float, ...]:
    return tuple(
        1.0
        if scratch >= scratch_probability_threshold
        and pretrained >= pretrained_probability_threshold
        and area >= minimum_normalized_candidate_area
        else 0.0
        for scratch, pretrained, area in zip(
            fold.scratch_probabilities,
            fold.pretrained_probabilities,
            fold.normalized_candidate_areas,
            strict=True,
        )
    )


def score_consensus_policy(
    *,
    folds: tuple[BallReacquisitionConsensusFold, ...],
    scratch_probability_threshold: float,
    pretrained_probability_threshold: float,
    minimum_normalized_candidate_area: float,
) -> BallReacquisitionConsensusScore:
    """Score one conjunctive consensus rule."""

    if not folds:
        raise ValueError("consensus scoring requires folds")
    fold_metrics = tuple(
        binary_classification_metrics(
            probabilities=_decisions(
                fold,
                scratch_probability_threshold=(
                    scratch_probability_threshold
                ),
                pretrained_probability_threshold=(
                    pretrained_probability_threshold
                ),
                minimum_normalized_candidate_area=(
                    minimum_normalized_candidate_area
                ),
            ),
            labels=fold.labels,
            threshold=0.5,
        )
        for fold in folds
    )
    pooled_decisions = tuple(
        decision
        for fold in folds
        for decision in _decisions(
            fold,
            scratch_probability_threshold=scratch_probability_threshold,
            pretrained_probability_threshold=(
                pretrained_probability_threshold
            ),
            minimum_normalized_candidate_area=(
                minimum_normalized_candidate_area
            ),
        )
    )
    pooled_labels = cast(
        tuple[Literal[0, 1], ...],
        tuple(label for fold in folds for label in fold.labels),
    )
    return BallReacquisitionConsensusScore(
        scratch_probability_threshold=scratch_probability_threshold,
        pretrained_probability_threshold=(
            pretrained_probability_threshold
        ),
        minimum_normalized_candidate_area=(
            minimum_normalized_candidate_area
        ),
        pooled=binary_classification_metrics(
            probabilities=pooled_decisions,
            labels=pooled_labels,
            threshold=0.5,
        ),
        folds=fold_metrics,
    )


def select_robust_consensus_policy(
    *,
    folds: tuple[BallReacquisitionConsensusFold, ...],
    scratch_probability_threshold: float,
    pretrained_probability_thresholds: tuple[float, ...],
    minimum_normalized_candidate_area: float,
    minimum_precision: float,
    minimum_recall: float,
) -> BallReacquisitionConsensusScore:
    """Select only a consensus rule passing pooled and every-fold gates."""

    scores = tuple(
        score_consensus_policy(
            folds=folds,
            scratch_probability_threshold=scratch_probability_threshold,
            pretrained_probability_threshold=threshold,
            minimum_normalized_candidate_area=(
                minimum_normalized_candidate_area
            ),
        )
        for threshold in pretrained_probability_thresholds
    )
    passing = tuple(
        score
        for score in scores
        if score.pooled.precision >= minimum_precision
        and score.pooled.recall >= minimum_recall
        and all(
            fold.precision >= minimum_precision
            and fold.recall >= minimum_recall
            for fold in score.folds
        )
    )
    if not passing:
        raise ValueError("no consensus policy passes every development fold")
    return max(
        passing,
        key=lambda score: (
            min(fold.recall for fold in score.folds),
            score.pooled.f1,
            min(fold.precision for fold in score.folds),
            score.pooled.precision,
            -score.pretrained_probability_threshold,
        ),
    )
