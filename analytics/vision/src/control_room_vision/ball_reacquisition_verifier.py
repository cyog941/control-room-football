"""Owned visual verifier contract for ball reacquisition candidates."""

from __future__ import annotations

from collections import Counter
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BallReacquisitionVerifierModel(BaseModel):
    """Immutable base for verifier contracts and evidence."""

    model_config = ConfigDict(frozen=True)


class BallReacquisitionVerifierSource(BallReacquisitionVerifierModel):
    """One development-visible match and its exact local inputs."""

    sequence: str = Field(min_length=1)
    candidate_sequence: str | None = None
    labels_path: str = Field(min_length=1)
    labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    frames_root: str = Field(min_length=1)
    first_source_frame: int = Field(ge=1)
    frame_count: int = Field(ge=1)
    candidate_cache_path: str = Field(min_length=1)
    candidate_cache_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    homographies_path: str = Field(min_length=1)
    homographies_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BallReacquisitionVerifierArchitecture(
    BallReacquisitionVerifierModel
):
    """Frozen visual and scalar architecture for one verifier experiment."""

    visual_encoder: Literal[
        "scratch_cnn",
        "mobilenet_v3_small_dual_scale",
    ] = "scratch_cnn"
    crop_size_px: Literal[96] = 96
    image_color_space: Literal["rgb"] = "rgb"
    image_normalization: Literal["unit_interval", "imagenet"] = (
        "unit_interval"
    )
    minimum_context_px: Literal[64] = 64
    context_scale: float = Field(default=6.0, gt=0)
    convolution_channels: tuple[Literal[16], Literal[32], Literal[64]] = (
        16,
        32,
        64,
    )
    scalar_feature_count: Literal[6] = 6
    scalar_feature_names: tuple[
        Literal["detector_log_confidence"],
        Literal["predicted_distance_ratio"],
        Literal["last_distance_ratio"],
        Literal["prior_velocity_ratio"],
        Literal["confidence_margin"],
        Literal["normalized_image_y"],
    ] = (
        "detector_log_confidence",
        "predicted_distance_ratio",
        "last_distance_ratio",
        "prior_velocity_ratio",
        "confidence_margin",
        "normalized_image_y",
    )
    hidden_features: Literal[32] = 32
    dropout: float = Field(default=0.1, ge=0, lt=1)
    wide_minimum_context_px: int | None = Field(default=None, gt=0)
    wide_context_scale: float | None = Field(default=None, gt=0)
    pretrained_visual_weights: bool = False
    pretrained_visual_weights_path: str | None = None
    pretrained_visual_weights_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    pretrained_visual_weights_url: str | None = None
    fine_tuning_policy: Literal[
        "from_scratch_all_layers_trainable",
        "pretrained_all_layers_trainable",
    ] = "from_scratch_all_layers_trainable"

    @model_validator(mode="after")
    def validate_frozen_architecture(self) -> Self:
        if self.context_scale != 6.0 or self.dropout != 0.1:
            raise ValueError("verifier architecture must remain frozen")
        pretrained_fields = (
            self.pretrained_visual_weights_path,
            self.pretrained_visual_weights_sha256,
            self.pretrained_visual_weights_url,
        )
        if self.visual_encoder == "scratch_cnn":
            if (
                self.image_normalization != "unit_interval"
                or self.pretrained_visual_weights
                or self.wide_minimum_context_px is not None
                or self.wide_context_scale is not None
                or any(value is not None for value in pretrained_fields)
                or self.fine_tuning_policy
                != "from_scratch_all_layers_trainable"
            ):
                raise ValueError("scratch verifier architecture differs")
        elif (
            self.image_normalization != "imagenet"
            or not self.pretrained_visual_weights
            or self.wide_minimum_context_px != 128
            or self.wide_context_scale != 12
            or any(value is None for value in pretrained_fields)
            or self.fine_tuning_policy
            != "pretrained_all_layers_trainable"
        ):
            raise ValueError("pretrained verifier architecture differs")
        return self


class BallReacquisitionVerifierTraining(BallReacquisitionVerifierModel):
    """Frozen optimizer and candidate-example construction policy."""

    training_strategy: Literal[
        "scratch_balanced_binary_cross_entropy",
        "pretrained_full_finetune_balanced_binary_cross_entropy",
    ] = "scratch_balanced_binary_cross_entropy"
    seed: Literal[41] = 41
    candidate_confidence_floor: float = Field(default=0.05, ge=0, le=1)
    maximum_center_error_px: float = Field(default=25.0, gt=0)
    training_example_policy: Literal[
        "all_candidates_weighted_loss"
    ] = "all_candidates_weighted_loss"
    evaluation_example_policy: Literal[
        "reacquisition_events_only"
    ] = "reacquisition_events_only"
    class_weight_policy: Literal[
        "per_fold_balanced_binary_cross_entropy"
    ] = "per_fold_balanced_binary_cross_entropy"
    horizontal_flip_probability: float = Field(default=0.5, ge=0, le=1)
    brightness_jitter: float = Field(default=0.1, ge=0, le=1)
    contrast_jitter: float = Field(default=0.1, ge=0, le=1)
    epochs: Literal[30] = 30
    patience: Literal[5] = 5
    batch_size: int = Field(default=128, gt=0)
    learning_rate: float = Field(default=0.001, gt=0)
    weight_decay: float = Field(default=0.0001, ge=0)
    minimum_cross_validated_precision: float = Field(
        default=0.9,
        ge=0,
        le=1,
    )
    minimum_cross_validated_recall: float = Field(
        default=0.5,
        ge=0,
        le=1,
    )
    threshold_selection_policy: Literal[
        "maximize_minimum_fold_recall_subject_to_every_fold_gates_then_"
        "pooled_f1"
    ] = (
        "maximize_minimum_fold_recall_subject_to_every_fold_gates_then_"
        "pooled_f1"
    )
    cross_validation_gate_scope: Literal[
        "every_fold_and_pooled_oof"
    ] = "every_fold_and_pooled_oof"
    decision_thresholds: tuple[float, ...] = tuple(
        index / 20 for index in range(1, 20)
    )

    @model_validator(mode="after")
    def validate_frozen_training(self) -> Self:
        expected_learning_rate = (
            0.0003
            if self.training_strategy
            == "pretrained_full_finetune_balanced_binary_cross_entropy"
            else 0.001
        )
        expected_batch_size = (
            64
            if self.training_strategy
            == "pretrained_full_finetune_balanced_binary_cross_entropy"
            else 128
        )
        expected = (
            0.05,
            25.0,
            0.5,
            0.1,
            0.1,
            expected_batch_size,
            expected_learning_rate,
            0.0001,
            0.9,
            0.5,
            tuple(index / 20 for index in range(1, 20)),
        )
        actual = (
            self.candidate_confidence_floor,
            self.maximum_center_error_px,
            self.horizontal_flip_probability,
            self.brightness_jitter,
            self.contrast_jitter,
            self.batch_size,
            self.learning_rate,
            self.weight_decay,
            self.minimum_cross_validated_precision,
            self.minimum_cross_validated_recall,
            self.decision_thresholds,
        )
        if actual != expected:
            raise ValueError("verifier training policy must remain frozen")
        return self


class BallReacquisitionVerifierContract(BallReacquisitionVerifierModel):
    """Hash-bound v9 design, splits, sources, and frozen release gates."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal[
        "ball-reacquisition-verifier-v9",
        "ball-reacquisition-verifier-v10",
        "ball-reacquisition-verifier-v12",
        "ball-reacquisition-verifier-v13",
    ] = (
        "ball-reacquisition-verifier-v9"
    )
    image_truth_policy: Literal[
        "pitch_valid_game_state_annotations",
        "bbox_image_independent_of_pitch_validity",
        "bbox_image_independent_of_pitch_validity_plus_or_minus_one_frame",
    ] = "pitch_valid_game_state_annotations"
    image_truth_temporal_radius_frames: Literal[0, 1] = 0
    predecessor_failure_evidence_path: str | None = None
    predecessor_failure_evidence_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    base_policy_contract_path: str = Field(min_length=1)
    base_policy_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    architecture: BallReacquisitionVerifierArchitecture = Field(
        default_factory=BallReacquisitionVerifierArchitecture
    )
    training: BallReacquisitionVerifierTraining = Field(
        default_factory=BallReacquisitionVerifierTraining
    )
    sources: tuple[BallReacquisitionVerifierSource, ...] = Field(
        min_length=2
    )
    cross_validation_folds: tuple[tuple[str, ...], ...] = Field(
        min_length=2
    )
    qualification_sequence: str = Field(min_length=1)
    test_sequence: str = Field(min_length=1)
    qualification_minimum_precision: float = Field(
        default=0.8,
        ge=0,
        le=1,
    )
    qualification_minimum_recall: float = Field(
        default=0.7,
        ge=0,
        le=1,
    )
    test_minimum_precision: float = Field(default=0.8, ge=0, le=1)
    test_minimum_recall: float = Field(default=0.7, ge=0, le=1)
    product_non_regression_required: Literal[True] = True

    @model_validator(mode="after")
    def validate_allocation(self) -> Self:
        expected_truth_policy = {
            "ball-reacquisition-verifier-v9": (
                "pitch_valid_game_state_annotations"
            ),
            "ball-reacquisition-verifier-v10": (
                "bbox_image_independent_of_pitch_validity"
            ),
            "ball-reacquisition-verifier-v12": (
                "bbox_image_independent_of_pitch_validity_"
                "plus_or_minus_one_frame"
            ),
            "ball-reacquisition-verifier-v13": (
                "bbox_image_independent_of_pitch_validity_"
                "plus_or_minus_one_frame"
            ),
        }[self.experiment_id]
        expected_radius = (
            1
            if self.experiment_id
            in {
                "ball-reacquisition-verifier-v12",
                "ball-reacquisition-verifier-v13",
            }
            else 0
        )
        if (
            self.image_truth_policy != expected_truth_policy
            or self.image_truth_temporal_radius_frames != expected_radius
        ):
            raise ValueError(
                "image truth policy differs from the experiment version"
            )
        predecessor_fields = (
            self.predecessor_failure_evidence_path,
            self.predecessor_failure_evidence_sha256,
        )
        if self.experiment_id in {
            "ball-reacquisition-verifier-v12",
            "ball-reacquisition-verifier-v13",
        }:
            if any(value is None for value in predecessor_fields):
                raise ValueError(
                    "later verifier versions require predecessor failure "
                    "evidence"
                )
        elif any(value is not None for value in predecessor_fields):
            raise ValueError(
                "predecessor failure evidence is only for later versions"
            )
        expects_pretrained = (
            self.experiment_id == "ball-reacquisition-verifier-v13"
        )
        if expects_pretrained != (
            self.architecture.visual_encoder
            == "mobilenet_v3_small_dual_scale"
            and self.training.training_strategy
            == "pretrained_full_finetune_balanced_binary_cross_entropy"
        ):
            raise ValueError(
                "verifier visual encoder differs from experiment version"
            )
        if (
            self.qualification_minimum_precision,
            self.qualification_minimum_recall,
            self.test_minimum_precision,
            self.test_minimum_recall,
        ) != (0.8, 0.7, 0.8, 0.7):
            raise ValueError("verifier release gates must remain frozen")
        source_names = tuple(source.sequence for source in self.sources)
        if len(set(source_names)) != len(source_names):
            raise ValueError("development sources must be unique")
        fold_names = tuple(
            sequence
            for fold in self.cross_validation_folds
            for sequence in fold
        )
        if (
            Counter(fold_names) != Counter(source_names)
            or any(count != 1 for count in Counter(fold_names).values())
        ):
            raise ValueError(
                "every development source must appear exactly once across "
                "cross-validation folds"
            )
        if (
            self.qualification_sequence == self.test_sequence
            or self.qualification_sequence in source_names
            or self.test_sequence in source_names
        ):
            raise ValueError(
                "qualification and test sequences must remain held out"
            )
        return self
