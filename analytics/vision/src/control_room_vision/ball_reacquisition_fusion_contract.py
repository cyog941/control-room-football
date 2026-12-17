"""Frozen development contract for perspective-aware ball fusion."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.ball_reacquisition_fusion import (
    FUSION_FEATURE_NAMES,
)


class BallReacquisitionFusionContractModel(BaseModel):
    """Immutable base for v15 development lineage."""

    model_config = ConfigDict(frozen=True)


class BallReacquisitionFusionDevelopmentContract(
    BallReacquisitionFusionContractModel
):
    """Hash-bound inputs and fixed policy for v15 development."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v15"] = (
        "ball-reacquisition-verifier-v15"
    )
    registration_policy: Literal[
        "lineage_features_optimizer_folds_and_gates_frozen_before_training"
    ] = (
        "lineage_features_optimizer_folds_and_gates_frozen_before_training"
    )
    predecessor_qualification_path: str = Field(min_length=1)
    predecessor_qualification_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    predecessor_failure_path: str = Field(min_length=1)
    predecessor_failure_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    consensus_contract_path: str = Field(min_length=1)
    consensus_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    final_component_training_path: str = Field(min_length=1)
    final_component_training_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    scratch_cross_validation_path: str = Field(min_length=1)
    scratch_cross_validation_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    pretrained_cross_validation_path: str = Field(min_length=1)
    pretrained_cross_validation_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    development_dataset_path: str = Field(min_length=1)
    development_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    qualification_manifest_path: str = Field(min_length=1)
    qualification_manifest_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    scratch_checkpoint_path: str = Field(min_length=1)
    scratch_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pretrained_checkpoint_path: str = Field(min_length=1)
    pretrained_checkpoint_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    development_groups: tuple[tuple[str, ...], ...] = Field(
        min_length=6,
        max_length=6,
    )
    feature_names: tuple[str, ...] = FUSION_FEATURE_NAMES
    probability_clip_minimum: float = Field(default=0.0001, gt=0, lt=1)
    probability_clip_maximum: float = Field(default=0.9999, gt=0, lt=1)
    normalized_area_floor: float = Field(default=1e-09, gt=0)
    candidate_dimension_floor: float = Field(default=1e-09, gt=0)
    normalization_policy: Literal[
        "training_fold_population_mean_and_standard_deviation"
    ] = "training_fold_population_mean_and_standard_deviation"
    model_type: Literal["single_linear_layer_with_sigmoid"] = (
        "single_linear_layer_with_sigmoid"
    )
    trainable_parameter_count: Literal[7] = 7
    seed: Literal[41] = 41
    loss: Literal["balanced_binary_cross_entropy"] = (
        "balanced_binary_cross_entropy"
    )
    l2_penalty: float = Field(default=0.1, ge=0)
    l2_scope: Literal["weights_only_not_bias"] = "weights_only_not_bias"
    optimizer: Literal["torch_lbfgs"] = "torch_lbfgs"
    optimizer_max_iterations: Literal[200] = 200
    optimizer_history_size: Literal[20] = 20
    optimizer_line_search: Literal["strong_wolfe"] = "strong_wolfe"
    optimizer_gradient_tolerance: float = Field(default=1e-09, gt=0)
    optimizer_change_tolerance: float = Field(default=1e-12, gt=0)
    decision_thresholds: tuple[float, ...] = tuple(
        index / 20 for index in range(1, 20)
    )
    minimum_precision: float = Field(default=0.9, ge=0, le=1)
    minimum_recall: float = Field(default=0.65, ge=0, le=1)
    gate_scope: Literal["every_fold_and_pooled_oof"] = (
        "every_fold_and_pooled_oof"
    )
    selection_policy: Literal[
        "maximize_minimum_fold_recall_then_pooled_f1_then_minimum_fold_"
        "precision_then_pooled_precision_then_threshold"
    ] = (
        "maximize_minimum_fold_recall_then_pooled_f1_then_minimum_fold_"
        "precision_then_pooled_precision_then_threshold"
    )
    qualification_sequence: Literal["SNGS-082"] = "SNGS-082"
    test_sequence: Literal["SNGS-083"] = "SNGS-083"
    qualification_access_status: Literal[
        "not_downloaded_not_inspected"
    ] = "not_downloaded_not_inspected"
    test_access_status: Literal["not_downloaded_not_inspected"] = (
        "not_downloaded_not_inspected"
    )
    data_policy: str = (
        "SoccerNet assets and all derived frames, video, labels, "
        "candidates, calibration, manifests, rows, and checkpoints remain "
        "local under the dataset terms."
    )

    @model_validator(mode="after")
    def validate_frozen_policy(self) -> Self:
        if (
            self.feature_names,
            self.probability_clip_minimum,
            self.probability_clip_maximum,
            self.normalized_area_floor,
            self.candidate_dimension_floor,
            self.seed,
            self.l2_penalty,
            self.optimizer_gradient_tolerance,
            self.optimizer_change_tolerance,
            self.decision_thresholds,
            self.minimum_precision,
            self.minimum_recall,
        ) != (
            FUSION_FEATURE_NAMES,
            0.0001,
            0.9999,
            1e-09,
            1e-09,
            41,
            0.1,
            1e-09,
            1e-12,
            tuple(index / 20 for index in range(1, 20)),
            0.9,
            0.65,
        ):
            raise ValueError("v15 fusion policy must remain frozen")
        sequences = tuple(
            sequence
            for group in self.development_groups
            for sequence in group
        )
        if len(sequences) != len(set(sequences)):
            raise ValueError(
                "v15 development sequences must remain unique"
            )
        if self.development_groups[-1] != ("SNGS-081",):
            raise ValueError(
                "SNGS-081 must remain the sixth development group"
            )
        if {
            self.qualification_sequence,
            self.test_sequence,
        } & set(sequences):
            raise ValueError(
                "v15 held-out sequences overlap development"
            )
        return self
