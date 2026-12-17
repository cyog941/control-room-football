#!/usr/bin/env python3
"""Freeze the v11 transparent size-policy search before selection."""

import argparse
import json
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
    BallReacquisitionSizePolicyContract,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierContract,
)

BASE_CONTRACT = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v10-development-contract.json"
)
DATASET_EVIDENCE = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v10-dataset.json"
)
DEVELOPMENT_EVIDENCE = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v10-development.json"
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = _resolve(arguments.output)
    if output.exists():
        raise FileExistsError(f"size-policy contract already exists: {output}")
    base_path = _resolve(BASE_CONTRACT)
    dataset_path = _resolve(DATASET_EVIDENCE)
    development_path = _resolve(DEVELOPMENT_EVIDENCE)
    base = BallReacquisitionVerifierContract.model_validate_json(
        base_path.read_text()
    )
    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    development = json.loads(development_path.read_text())
    if base.experiment_id != "ball-reacquisition-verifier-v10":
        raise ValueError("v11 must use the corrected v10 verifier")
    if (
        dataset.experiment_id != base.experiment_id
        or dataset.contract_sha256 != sha256_file(base_path)
    ):
        raise ValueError("v10 dataset evidence differs from its contract")
    if (
        development.get("experiment_id") != base.experiment_id
        or development.get("contract_sha256") != sha256_file(base_path)
        or development.get("dataset_evidence_sha256")
        != sha256_file(dataset_path)
        or development.get("status") != "failed"
        or development.get("selected") is not None
    ):
        raise ValueError(
            "v10 development evidence is not the declared failed source"
        )
    frame_area = 1920 * 1080
    contract = BallReacquisitionSizePolicyContract(
        base_contract_path=str(BASE_CONTRACT),
        base_contract_sha256=sha256_file(base_path),
        dataset_evidence_path=str(DATASET_EVIDENCE),
        dataset_evidence_sha256=sha256_file(dataset_path),
        development_evidence_path=str(DEVELOPMENT_EVIDENCE),
        development_evidence_sha256=sha256_file(development_path),
        probability_thresholds=tuple(
            index / 100 for index in range(5, 16)
        ),
        minimum_normalized_candidate_areas=tuple(
            area / frame_area for area in (0, 50, 100, 150, 200, 300)
        ),
        qualification_sequence=base.qualification_sequence,
        test_sequence=base.test_sequence,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(contract.model_dump_json(indent=2) + "\n")
    print(contract.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
