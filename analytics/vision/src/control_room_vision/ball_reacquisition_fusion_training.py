"""Outer-fold orchestration and checkpoints for ball fusion."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from control_room_vision.ball_reacquisition_fusion import (
    FUSION_FEATURE_NAMES,
    BallReacquisitionFusionFoldPredictions,
    BallReacquisitionFusionNetwork,
    FusionNormalization,
    TrainedBallReacquisitionFusion,
    predict_fusion_probabilities,
    train_fusion_model,
)
from control_room_vision.ball_reacquisition_fusion_dataset import (
    BallReacquisitionFusionFoldRows,
)


def train_fusion_outer_folds(
    *,
    groups: tuple[BallReacquisitionFusionFoldRows, ...],
    seed: int,
    l2_penalty: float,
) -> tuple[BallReacquisitionFusionFoldPredictions, ...]:
    """Fit only on other groups and predict each held-out group."""

    if len(groups) < 2:
        raise ValueError("fusion outer training requires two groups")
    folds: list[BallReacquisitionFusionFoldPredictions] = []
    for held_out_index, held_out in enumerate(groups):
        training_groups = tuple(
            group
            for index, group in enumerate(groups)
            if index != held_out_index
        )
        training_rows = tuple(
            row for group in training_groups for row in group.rows
        )
        trained = train_fusion_model(
            rows=training_rows,
            seed=seed,
            l2_penalty=l2_penalty,
        )
        probabilities = predict_fusion_probabilities(
            trained=trained,
            rows=held_out.rows,
        )
        folds.append(
            BallReacquisitionFusionFoldPredictions(
                fold_index=held_out.fold_index,
                training_sequences=tuple(
                    sequence
                    for group in training_groups
                    for sequence in group.sequences
                ),
                held_out_sequences=held_out.sequences,
                probabilities=probabilities,
                labels=tuple(row.label for row in held_out.rows),
            )
        )
    return tuple(folds)


def save_final_fusion_checkpoint(
    *,
    path: Path,
    trained: TrainedBallReacquisitionFusion,
    contract_sha256: str,
    dataset_sha256: str,
    cross_validation_sha256: str,
    probability_threshold: float,
    seed: int,
    l2_penalty: float,
) -> None:
    """Persist the final seven-parameter model without replacement."""

    if path.exists():
        raise FileExistsError(f"fusion checkpoint already exists: {path}")
    parameter_count = sum(
        parameter.numel() for parameter in trained.model.parameters()
    )
    if parameter_count != 7:
        raise ValueError("fusion model must contain seven parameters")
    state = {
        name: value.detach().cpu()
        for name, value in trained.model.state_dict().items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(  # pyright: ignore[reportUnknownMemberType]
        {
            "schema_version": "1.0",
            "experiment_id": "ball-reacquisition-verifier-v15",
            "contract_sha256": contract_sha256,
            "dataset_sha256": dataset_sha256,
            "cross_validation_sha256": cross_validation_sha256,
            "feature_names": FUSION_FEATURE_NAMES,
            "model_type": "single_linear_layer_with_sigmoid",
            "trainable_parameter_count": parameter_count,
            "normalization": trained.normalization.model_dump(mode="json"),
            "probability_threshold": probability_threshold,
            "seed": seed,
            "l2_penalty": l2_penalty,
            "l2_scope": "weights_only_not_bias",
            "final_loss": trained.final_loss,
            "training_example_count": trained.training_example_count,
            "positive_example_count": trained.positive_example_count,
            "negative_example_count": trained.negative_example_count,
            "model_state_dict": state,
        },
        path,
    )


def load_final_fusion_checkpoint(
    path: Path,
) -> tuple[dict[str, Any], TrainedBallReacquisitionFusion]:
    """Load a strict seven-parameter v15 checkpoint."""

    if not path.is_file():
        raise FileNotFoundError(f"fusion checkpoint is missing: {path}")
    checkpoint = cast(
        dict[str, Any],
        torch.load(  # pyright: ignore[reportUnknownMemberType]
            path,
            map_location="cpu",
            weights_only=True,
        ),
    )
    required = {
        "schema_version",
        "experiment_id",
        "contract_sha256",
        "dataset_sha256",
        "cross_validation_sha256",
        "feature_names",
        "model_type",
        "trainable_parameter_count",
        "normalization",
        "probability_threshold",
        "seed",
        "l2_penalty",
        "l2_scope",
        "final_loss",
        "training_example_count",
        "positive_example_count",
        "negative_example_count",
        "model_state_dict",
    }
    if (
        set(checkpoint) != required
        or checkpoint.get("schema_version") != "1.0"
        or checkpoint.get("experiment_id")
        != "ball-reacquisition-verifier-v15"
        or checkpoint.get("feature_names") != FUSION_FEATURE_NAMES
        or checkpoint.get("model_type")
        != "single_linear_layer_with_sigmoid"
        or checkpoint.get("trainable_parameter_count") != 7
        or checkpoint.get("seed") != 41
        or checkpoint.get("l2_penalty") != 0.1
        or checkpoint.get("l2_scope") != "weights_only_not_bias"
    ):
        raise ValueError("fusion checkpoint policy differs")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("fusion checkpoint state differs")
    model = BallReacquisitionFusionNetwork().to(dtype=torch.float64)
    model.load_state_dict(cast(Mapping[str, Tensor], state))
    if sum(parameter.numel() for parameter in model.parameters()) != 7:
        raise ValueError("fusion checkpoint parameter count differs")
    normalization = FusionNormalization.model_validate(
        checkpoint.get("normalization")
    )
    trained = TrainedBallReacquisitionFusion(
        model=model.eval(),
        normalization=normalization,
        final_loss=float(checkpoint["final_loss"]),
        training_example_count=int(
            checkpoint["training_example_count"]
        ),
        positive_example_count=int(
            checkpoint["positive_example_count"]
        ),
        negative_example_count=int(
            checkpoint["negative_example_count"]
        ),
    )
    return checkpoint, trained
