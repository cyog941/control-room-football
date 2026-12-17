#!/usr/bin/env python3
"""Run frozen six-group cross-validation for v15 fusion."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_fusion import (  # noqa: E402
    score_fusion_threshold,
    select_fusion_threshold,
)
from control_room_vision.ball_reacquisition_fusion_contract import (  # noqa: E402
    BallReacquisitionFusionDevelopmentContract,
)
from control_room_vision.ball_reacquisition_fusion_dataset import (  # noqa: E402
    BallReacquisitionFusionDatasetEvidence,
    read_fusion_dataset_artifact,
)
from control_room_vision.ball_reacquisition_fusion_training import (  # noqa: E402
    train_fusion_outer_folds,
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
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    contract_path = _resolve(arguments.contract)
    dataset_path = _resolve(arguments.dataset)
    rows_path = _resolve(arguments.rows)
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(
            f"v15 cross-validation evidence exists: {output_path}"
        )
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
    if (
        dataset.contract_sha256 != sha256_file(contract_path)
        or dataset.rows_path != str(arguments.rows)
        or dataset.rows_sha256 != sha256_file(rows_path)
    ):
        raise ValueError("v15 dataset lineage differs")
    artifact = read_fusion_dataset_artifact(rows_path)
    if (
        artifact.contract_sha256 != dataset.contract_sha256
        or artifact.group_count != dataset.group_count
        or artifact.sequence_count != dataset.sequence_count
        or artifact.event_count != dataset.event_count
        or tuple(group.sequences for group in artifact.groups)
        != contract.development_groups
    ):
        raise ValueError("v15 local fusion rows differ")
    for sequence in (
        contract.qualification_sequence,
        contract.test_sequence,
    ):
        _assert_sealed(sequence)

    folds = train_fusion_outer_folds(
        groups=artifact.groups,
        seed=contract.seed,
        l2_penalty=contract.l2_penalty,
    )
    scores = tuple(
        score_fusion_threshold(
            folds=folds,
            threshold=threshold,
        )
        for threshold in contract.decision_thresholds
    )
    try:
        selected = select_fusion_threshold(
            folds=folds,
            thresholds=contract.decision_thresholds,
            minimum_precision=contract.minimum_precision,
            minimum_recall=contract.minimum_recall,
        )
    except ValueError:
        selected = None
    payload = {
        "schema_version": "1.0",
        "experiment_id": contract.experiment_id,
        "status": "passed" if selected is not None else "failed",
        "contract_path": str(arguments.contract),
        "contract_sha256": sha256_file(contract_path),
        "dataset_path": str(arguments.dataset),
        "dataset_sha256": sha256_file(dataset_path),
        "rows_path": str(arguments.rows),
        "rows_sha256": sha256_file(rows_path),
        "feature_names": contract.feature_names,
        "seed": contract.seed,
        "l2_penalty": contract.l2_penalty,
        "fold_count": len(folds),
        "event_count": artifact.event_count,
        "positive_event_count": artifact.positive_event_count,
        "negative_event_count": artifact.negative_event_count,
        "minimum_precision": contract.minimum_precision,
        "minimum_recall": contract.minimum_recall,
        "gate_scope": contract.gate_scope,
        "selection_policy": contract.selection_policy,
        "selected": (
            selected.model_dump(mode="json")
            if selected is not None
            else None
        ),
        "scores": [
            score.model_dump(mode="json") for score in scores
        ],
        "folds": [
            fold.model_dump(mode="json") for fold in folds
        ],
        "dependency_versions": dependency_versions(),
        "hardware": hardware_summary(),
        "qualification_sequence": contract.qualification_sequence,
        "qualification_access_status": (
            contract.qualification_access_status
        ),
        "test_sequence": contract.test_sequence,
        "test_access_status": contract.test_access_status,
        "limitations": [
            "This is development cross-validation, not qualification.",
            "Every fusion prediction is match-held-out.",
            "The v14 component checkpoints remain frozen.",
            "A failed every-fold gate forbids qualification access.",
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
                "selected": payload["selected"],
                "fold_count": len(folds),
                "event_count": artifact.event_count,
                "output": str(arguments.output),
                "output_sha256": sha256_file(output_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
