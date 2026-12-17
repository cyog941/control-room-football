"""Development-only selection for confidence-gated ball reacquisition."""

from statistics import fmean
from typing import Literal, Self

from pydantic import Field, model_validator

from control_room_vision.ball_policy_selection import (
    BallPolicySelectionModel,
    BallPolicySequenceScore,
)
from control_room_vision.ball_tracking import BallTemporalConfig


class BallReacquisitionDevelopmentContract(BallPolicySelectionModel):
    """Hash-bound inputs and finite search registered before scoring."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-v8-development"] = (
        "ball-reacquisition-v8-development"
    )
    source_contract_path: str = Field(min_length=1)
    source_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_policy_contract_path: str = Field(min_length=1)
    base_policy_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    maximum_center_error_px: float = Field(default=25, gt=0)
    minimum_precision: float = Field(default=0.8, ge=0, le=1)
    minimum_recall: float = Field(default=0.7, ge=0, le=1)
    reacquisition_thresholds: tuple[float, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_finite_grid(self) -> Self:
        if any(
            threshold < 0 or threshold > 1
            for threshold in self.reacquisition_thresholds
        ):
            raise ValueError("reacquisition thresholds must be within [0, 1]")
        if tuple(sorted(set(self.reacquisition_thresholds))) != (
            self.reacquisition_thresholds
        ):
            raise ValueError(
                "reacquisition thresholds must be unique and increasing"
            )
        return self


class BallReacquisitionCandidateScore(BallPolicySelectionModel):
    """One reacquisition policy measured across development sequences."""

    temporal_config: BallTemporalConfig
    sequences: tuple[BallPolicySequenceScore, ...] = Field(min_length=1)


def build_reacquisition_policy_grid(
    *,
    base_config: BallTemporalConfig,
    reacquisition_thresholds: tuple[float, ...],
) -> tuple[BallTemporalConfig, ...]:
    """Vary only reacquisition while preserving the released base policy."""

    if not reacquisition_thresholds:
        raise ValueError("reacquisition threshold grid is empty")
    return tuple(
        BallTemporalConfig(
            activation_threshold=base_config.activation_threshold,
            continuation_threshold=base_config.continuation_threshold,
            reacquisition_threshold=threshold,
            maximum_displacement_px_per_sample=(
                base_config.maximum_displacement_px_per_sample
            ),
            nominal_frame_step=base_config.nominal_frame_step,
            maximum_gap_samples=base_config.maximum_gap_samples,
            continuity_weight=base_config.continuity_weight,
            use_velocity=base_config.use_velocity,
        )
        for threshold in reacquisition_thresholds
    )


def select_robust_reacquisition_policy(
    candidates: tuple[BallReacquisitionCandidateScore, ...],
    *,
    minimum_precision: float,
    minimum_recall: float,
) -> BallReacquisitionCandidateScore:
    """Maximize worst-sequence F1 after every sequence clears both gates."""

    passing = tuple(
        candidate
        for candidate in candidates
        if all(
            score.precision >= minimum_precision
            and score.recall >= minimum_recall
            for score in candidate.sequences
        )
    )
    if not passing:
        raise ValueError(
            "no reacquisition policy passes every development sequence"
        )

    def rank(
        candidate: BallReacquisitionCandidateScore,
    ) -> tuple[float, ...]:
        threshold = candidate.temporal_config.reacquisition_threshold
        if threshold is None:
            raise ValueError("reacquisition candidate has no threshold")
        return (
            min(score.f1 for score in candidate.sequences),
            fmean(score.f1 for score in candidate.sequences),
            min(score.precision for score in candidate.sequences),
            min(score.recall for score in candidate.sequences),
            threshold,
        )

    return max(passing, key=rank)
