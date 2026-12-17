#!/usr/bin/env python3
"""Carry the v12 decision rule into v13 before model training."""

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BallReacquisitionDevelopmentDatasetEvidence,
)
from control_room_vision.ball_reacquisition_size_policy import (  # noqa: E402
    BallReacquisitionFixedSizePolicyContract,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierContract,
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
    parser.add_argument("--development-contract", type=Path, required=True)
    parser.add_argument("--dataset-evidence", type=Path, required=True)
    parser.add_argument("--predecessor-policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(f"v13 fixed policy exists: {output_path}")

    development_path = _resolve(arguments.development_contract)
    dataset_path = _resolve(arguments.dataset_evidence)
    predecessor_path = _resolve(arguments.predecessor_policy)
    development = BallReacquisitionVerifierContract.model_validate_json(
        development_path.read_text()
    )
    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    predecessor = (
        BallReacquisitionFixedSizePolicyContract.model_validate_json(
            predecessor_path.read_text()
        )
    )
    if (
        development.experiment_id != "ball-reacquisition-verifier-v13"
        or dataset.experiment_id != development.experiment_id
        or dataset.contract_sha256 != sha256_file(development_path)
        or predecessor.experiment_id
        != "ball-reacquisition-verifier-v12"
        or predecessor.probability_threshold != 0.07
        or predecessor.minimum_normalized_candidate_area
        != 150 / (1920 * 1080)
        or predecessor.policy != "carried_forward_unchanged_no_selection"
    ):
        raise ValueError("v13 fixed-policy lineage differs")
    for held_out in (
        development.qualification_sequence,
        development.test_sequence,
    ):
        _assert_sealed(held_out)

    contract = BallReacquisitionFixedSizePolicyContract(
        experiment_id="ball-reacquisition-verifier-v13",
        development_contract_path=str(arguments.development_contract),
        development_contract_sha256=sha256_file(development_path),
        dataset_evidence_path=str(arguments.dataset_evidence),
        dataset_evidence_sha256=sha256_file(dataset_path),
        predecessor_policy_evidence_path=str(arguments.predecessor_policy),
        predecessor_policy_evidence_sha256=sha256_file(predecessor_path),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(contract.model_dump_json(indent=2) + "\n")
    print(contract.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
