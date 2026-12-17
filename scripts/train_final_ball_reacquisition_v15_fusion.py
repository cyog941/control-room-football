#!/usr/bin/env python3
"""Train the final v15 fusion layer after passing development gates."""

import argparse
import json
import sys
from pathlib import Path
from typing import cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_fusion import (  # noqa: E402
    BallReacquisitionFusionThresholdScore,
    train_fusion_model,
)
from control_room_vision.ball_reacquisition_fusion_contract import (  # noqa: E402
    BallReacquisitionFusionDevelopmentContract,
)
from control_room_vision.ball_reacquisition_fusion_dataset import (  # noqa: E402
    BallReacquisitionFusionDatasetEvidence,
    read_fusion_dataset_artifact,
)
from control_room_vision.ball_reacquisition_fusion_training import (  # noqa: E402
    save_final_fusion_checkpoint,
)
from control_room_vision.validation import (  # noqa: E402
    dependency_versions,
    hardware_summary,
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _assert_sealed(sequence: str) -> None:
    labels_root = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "soccernet"
        / "gamestate-2024"
        / sequence
    )
    video = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "video"
        / "soccernet"
        / f"{sequence}.mp4"
    )
    if labels_root.exists() or video.exists():
        raise ValueError(f"held-out sequence is already local: {sequence}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cross-validation", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    contract_path = _resolve(arguments.contract)
    dataset_path = _resolve(arguments.dataset)
    cross_validation_path = _resolve(arguments.cross_validation)
    rows_path = _resolve(arguments.rows)
    checkpoint_path = _resolve(arguments.checkpoint)
    output_path = _resolve(arguments.output)
    if checkpoint_path.exists() or output_path.exists():
        raise FileExistsError("v15 final training output already exists")

    contract = (
        BallReacquisitionFusionDevelopmentContract.model_validate_json(
            contract_path.read_text()
        )
    )
    dataset = (
        BallReacquisitionFusionDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    cross_validation = cast(
        dict[str, object],
        json.loads(cross_validation_path.read_text()),
    )
    if (
        dataset.contract_sha256 != sha256_file(contract_path)
        or dataset.rows_sha256 != sha256_file(rows_path)
        or cross_validation.get("status") != "passed"
        or cross_validation.get("contract_sha256")
        != sha256_file(contract_path)
        or cross_validation.get("dataset_sha256")
        != sha256_file(dataset_path)
        or cross_validation.get("rows_sha256") != sha256_file(rows_path)
    ):
        raise ValueError("v15 final-training lineage differs")
    selected = BallReacquisitionFusionThresholdScore.model_validate(
        cross_validation.get("selected")
    )
    if (
        selected.threshold not in contract.decision_thresholds
        or selected.pooled.precision < contract.minimum_precision
        or selected.pooled.recall < contract.minimum_recall
        or any(
            fold.precision < contract.minimum_precision
            or fold.recall < contract.minimum_recall
            for fold in selected.folds
        )
    ):
        raise ValueError("v15 selected threshold does not pass gates")
    artifact = read_fusion_dataset_artifact(rows_path)
    if (
        artifact.contract_sha256 != dataset.contract_sha256
        or artifact.event_count != dataset.event_count
    ):
        raise ValueError("v15 final-training rows differ")
    for sequence in (
        contract.qualification_sequence,
        contract.test_sequence,
    ):
        _assert_sealed(sequence)

    rows = tuple(
        row for group in artifact.groups for row in group.rows
    )
    trained = train_fusion_model(
        rows=rows,
        seed=contract.seed,
        l2_penalty=contract.l2_penalty,
    )
    save_final_fusion_checkpoint(
        path=checkpoint_path,
        trained=trained,
        contract_sha256=sha256_file(contract_path),
        dataset_sha256=sha256_file(dataset_path),
        cross_validation_sha256=sha256_file(cross_validation_path),
        probability_threshold=selected.threshold,
        seed=contract.seed,
        l2_penalty=contract.l2_penalty,
    )
    weights = tuple(
        float(value)
        for value in trained.model.linear.weight.detach().cpu().flatten()
    )
    bias = float(
        trained.model.linear.bias.detach().cpu().item()
    )
    payload = {
        "schema_version": "1.0",
        "experiment_id": contract.experiment_id,
        "status": "trained_development_only",
        "contract_path": str(arguments.contract),
        "contract_sha256": sha256_file(contract_path),
        "dataset_path": str(arguments.dataset),
        "dataset_sha256": sha256_file(dataset_path),
        "rows_path": str(arguments.rows),
        "rows_sha256": sha256_file(rows_path),
        "cross_validation_path": str(arguments.cross_validation),
        "cross_validation_sha256": sha256_file(cross_validation_path),
        "checkpoint_path": str(arguments.checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "feature_names": contract.feature_names,
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in trained.model.parameters()
        ),
        "normalization": trained.normalization.model_dump(mode="json"),
        "weights": weights,
        "bias": bias,
        "seed": contract.seed,
        "l2_penalty": contract.l2_penalty,
        "final_loss": trained.final_loss,
        "probability_threshold": selected.threshold,
        "training_example_count": trained.training_example_count,
        "positive_example_count": trained.positive_example_count,
        "negative_example_count": trained.negative_example_count,
        "dependency_versions": dependency_versions(),
        "hardware": hardware_summary(),
        "qualification_sequence": contract.qualification_sequence,
        "qualification_access_status": (
            contract.qualification_access_status
        ),
        "test_sequence": contract.test_sequence,
        "test_access_status": contract.test_access_status,
        "limitations": [
            "The fusion checkpoint has not seen qualification or test data.",
            "The v14 component checkpoints remain frozen.",
            "Qualification must pass before final-test access.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "probability_threshold": selected.threshold,
                "training_example_count": trained.training_example_count,
                "trainable_parameter_count": payload[
                    "trainable_parameter_count"
                ],
                "checkpoint_sha256": payload["checkpoint_sha256"],
                "output": str(arguments.output),
                "output_sha256": sha256_file(output_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
