"""Transparent size safety gate for owned ball-verifier decisions."""

from __future__ import annotations

from itertools import product
from typing import Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.ball_reacquisition_training import (
    BinaryClassificationMetrics,
    binary_classification_metrics,
)


class BallReacquisitionSizePolicyModel(BaseModel):
    """Immutable base for v11 policy contracts and evidence."""

    model_config = ConfigDict(frozen=True)


class BallReacquisitionSizePolicyContract(
    BallReacquisitionSizePolicyModel
):
    """Frozen v11 grid and lineage before transparent policy selection."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v11"] = (
        "ball-reacquisition-verifier-v11"
    )
    base_contract_path: str = Field(min_length=1)
    base_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_evidence_path: str = Field(min_length=1)
    dataset_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    development_evidence_path: str = Field(min_length=1)
    development_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_development_status_required: Literal["failed"] = "failed"
    probability_thresholds: tuple[float, ...] = Field(min_length=1)
    minimum_normalized_candidate_areas: tuple[float, ...] = Field(
        min_length=1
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
    final_training_epoch_policy: Literal[
        "median_cross_validation_best_epoch"
    ] = "median_cross_validation_best_epoch"
    qualification_sequence: str = Field(min_length=1)
    test_sequence: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_frozen_policy(self) -> Self:
        if self.qualification_sequence == self.test_sequence:
            raise ValueError(
                "qualification and test sequences must remain distinct"
            )
        if (
            tuple(sorted(set(self.probability_thresholds)))
            != self.probability_thresholds
            or any(
                not 0 <= threshold <= 1
                for threshold in self.probability_thresholds
            )
        ):
            raise ValueError(
                "probability thresholds must be unique and increasing"
            )
        if (
            tuple(sorted(set(self.minimum_normalized_candidate_areas)))
            != self.minimum_normalized_candidate_areas
            or any(
                area < 0
                for area in self.minimum_normalized_candidate_areas
            )
        ):
            raise ValueError(
                "candidate-area thresholds must be unique and increasing"
            )
        if (self.minimum_precision, self.minimum_recall) != (0.9, 0.5):
            raise ValueError("v11 development gates must remain frozen")
        return self


class BallReacquisitionFixedSizePolicyContract(
    BallReacquisitionSizePolicyModel
):
    """Frozen carry-forward rule registered before cross-validation."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal[
        "ball-reacquisition-verifier-v12",
        "ball-reacquisition-verifier-v13",
    ] = "ball-reacquisition-verifier-v12"
    development_contract_path: str = Field(min_length=1)
    development_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_evidence_path: str = Field(min_length=1)
    dataset_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    predecessor_policy_evidence_path: str = Field(min_length=1)
    predecessor_policy_evidence_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    probability_threshold: float = Field(default=0.07, ge=0, le=1)
    minimum_normalized_candidate_area: float = Field(
        default=7.233796296296296e-05,
        ge=0,
    )
    candidate_area_policy: Literal[
        "bbox_area_divided_by_frame_area"
    ] = "bbox_area_divided_by_frame_area"
    policy: Literal["carried_forward_unchanged_no_selection"] = (
        "carried_forward_unchanged_no_selection"
    )
    minimum_precision: float = Field(default=0.9, ge=0, le=1)
    minimum_recall: float = Field(default=0.5, ge=0, le=1)
    gate_scope: Literal["every_fold_and_pooled_oof"] = (
        "every_fold_and_pooled_oof"
    )
    final_training_epoch_policy: Literal[
        "median_cross_validation_best_epoch"
    ] = "median_cross_validation_best_epoch"
    qualification_sequence: Literal["SNGS-081"] = "SNGS-081"
    test_sequence: Literal["SNGS-083"] = "SNGS-083"
    qualification_access_status: Literal[
        "not_downloaded_not_inspected"
    ] = "not_downloaded_not_inspected"
    test_access_status: Literal["not_downloaded_not_inspected"] = (
        "not_downloaded_not_inspected"
    )

    @model_validator(mode="after")
    def validate_fixed_policy(self) -> Self:
        if (
            self.probability_threshold,
            self.minimum_normalized_candidate_area,
            self.minimum_precision,
            self.minimum_recall,
        ) != (0.07, 150 / (1920 * 1080), 0.9, 0.5):
            raise ValueError("carry-forward policy must remain frozen")
        return self


class BallReacquisitionSizePolicyFold(BallReacquisitionSizePolicyModel):
    """One v10 out-of-fold result with resolution-normalized candidate size."""

    fold_index: int = Field(ge=0)
    held_out_sequences: tuple[str, ...] = Field(min_length=1)
    probabilities: tuple[float, ...] = Field(min_length=1)
    labels: tuple[Literal[0, 1], ...] = Field(min_length=1)
    normalized_candidate_areas: tuple[float, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rows(self) -> Self:
        lengths = {
            len(self.probabilities),
            len(self.labels),
            len(self.normalized_candidate_areas),
        }
        if len(lengths) != 1:
            raise ValueError("size-policy fold columns differ in length")
        if any(not 0 <= value <= 1 for value in self.probabilities):
            raise ValueError("probabilities must be between zero and one")
        if any(value < 0 for value in self.normalized_candidate_areas):
            raise ValueError("normalized candidate areas must be non-negative")
        return self


class BallReacquisitionSizePolicyScore(BallReacquisitionSizePolicyModel):
    """Pooled and per-fold metrics for one transparent gate."""

    probability_threshold: float = Field(ge=0, le=1)
    minimum_normalized_candidate_area: float = Field(ge=0)
    pooled: BinaryClassificationMetrics
    folds: tuple[BinaryClassificationMetrics, ...] = Field(min_length=1)


def _decisions(
    fold: BallReacquisitionSizePolicyFold,
    *,
    probability_threshold: float,
    minimum_normalized_candidate_area: float,
) -> tuple[float, ...]:
    return tuple(
        1.0
        if probability >= probability_threshold
        and area >= minimum_normalized_candidate_area
        else 0.0
        for probability, area in zip(
            fold.probabilities,
            fold.normalized_candidate_areas,
            strict=True,
        )
    )


def score_size_policy(
    *,
    folds: tuple[BallReacquisitionSizePolicyFold, ...],
    probability_threshold: float,
    minimum_normalized_candidate_area: float,
) -> BallReacquisitionSizePolicyScore:
    """Score one conjunctive probability-and-size gate."""

    if not folds:
        raise ValueError("size-policy scoring requires folds")
    metrics = tuple(
        binary_classification_metrics(
            probabilities=_decisions(
                fold,
                probability_threshold=probability_threshold,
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
            probability_threshold=probability_threshold,
            minimum_normalized_candidate_area=(
                minimum_normalized_candidate_area
            ),
        )
    )
    pooled_labels = cast(
        tuple[Literal[0, 1], ...],
        tuple(label for fold in folds for label in fold.labels),
    )
    return BallReacquisitionSizePolicyScore(
        probability_threshold=probability_threshold,
        minimum_normalized_candidate_area=(
            minimum_normalized_candidate_area
        ),
        pooled=binary_classification_metrics(
            probabilities=pooled_decisions,
            labels=pooled_labels,
            threshold=0.5,
        ),
        folds=metrics,
    )


def select_robust_size_policy(
    *,
    folds: tuple[BallReacquisitionSizePolicyFold, ...],
    probability_thresholds: tuple[float, ...],
    minimum_normalized_candidate_areas: tuple[float, ...],
    minimum_precision: float,
    minimum_recall: float,
) -> BallReacquisitionSizePolicyScore:
    """Select only among gates that pass pooled and every-fold requirements."""

    scores = tuple(
        score_size_policy(
            folds=folds,
            probability_threshold=probability_threshold,
            minimum_normalized_candidate_area=minimum_area,
        )
        for probability_threshold, minimum_area in product(
            probability_thresholds,
            minimum_normalized_candidate_areas,
        )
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
        raise ValueError("no size policy passes every development fold")
    return max(
        passing,
        key=lambda score: (
            min(fold.recall for fold in score.folds),
            score.pooled.f1,
            min(fold.precision for fold in score.folds),
            score.pooled.precision,
            -score.minimum_normalized_candidate_area,
            -score.probability_threshold,
        ),
    )
