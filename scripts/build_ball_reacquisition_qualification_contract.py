#!/usr/bin/env python3
"""Freeze the v11 one-shot qualification protocol before SNGS080 access."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_release import (  # noqa: E402
    BallReacquisitionCalibrationProtocol,
    BallReacquisitionCandidateProtocol,
    BallReacquisitionQualificationContract,
)
from control_room_vision.ball_reacquisition_size_policy import (  # noqa: E402
    BallReacquisitionSizePolicyContract,
    BallReacquisitionSizePolicyScore,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierContract,
)
from control_room_vision.spatial_ball_policy import (  # noqa: E402
    SpatialBallPolicyExperimentContract,
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _sealed(sequence: str) -> bool:
    return not (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "soccernet"
        / "gamestate-2024"
        / sequence
    ).exists() and not (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "video"
        / "soccernet"
        / f"{sequence}.mp4"
    ).exists()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-contract", type=Path, required=True)
    parser.add_argument("--policy-evidence", type=Path, required=True)
    parser.add_argument("--training-evidence", type=Path, required=True)
    parser.add_argument("--pnl-checkout", type=Path, required=True)
    parser.add_argument("--keypoint-weights", type=Path, required=True)
    parser.add_argument("--line-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(f"qualification contract exists: {output_path}")

    policy_contract_path = _resolve(arguments.policy_contract)
    policy_evidence_path = _resolve(arguments.policy_evidence)
    training_evidence_path = _resolve(arguments.training_evidence)
    policy_contract = (
        BallReacquisitionSizePolicyContract.model_validate_json(
            policy_contract_path.read_text()
        )
    )
    policy_evidence = json.loads(policy_evidence_path.read_text())
    training_evidence = json.loads(training_evidence_path.read_text())
    policy_evidence_sha256 = sha256_file(policy_evidence_path)
    if (
        policy_evidence.get("status") != "passed"
        or policy_evidence.get("contract_sha256")
        != sha256_file(policy_contract_path)
        or training_evidence.get("status") != "trained_development_only"
        or training_evidence.get("policy_contract_sha256")
        != sha256_file(policy_contract_path)
        or training_evidence.get("policy_evidence_sha256")
        != policy_evidence_sha256
        or training_evidence.get("qualification_access_status")
        != "not_downloaded_not_inspected"
        or training_evidence.get("test_access_status")
        != "not_downloaded_not_inspected"
    ):
        raise ValueError("v11 development lineage is not qualification-ready")
    selected = BallReacquisitionSizePolicyScore.model_validate(
        policy_evidence.get("selected")
    )
    checkpoint_path = _resolve(training_evidence["checkpoint_path"])
    if (
        not checkpoint_path.is_file()
        or sha256_file(checkpoint_path)
        != training_evidence.get("checkpoint_sha256")
    ):
        raise ValueError("final verifier checkpoint hash differs")

    base_contract_path = _resolve(policy_contract.base_contract_path)
    if (
        sha256_file(base_contract_path)
        != policy_contract.base_contract_sha256
    ):
        raise ValueError("base verifier contract hash differs")
    base_contract = BallReacquisitionVerifierContract.model_validate_json(
        base_contract_path.read_text()
    )
    spatial_contract_path = _resolve(
        base_contract.base_policy_contract_path
    )
    if (
        sha256_file(spatial_contract_path)
        != base_contract.base_policy_contract_sha256
    ):
        raise ValueError("base spatial contract hash differs")
    SpatialBallPolicyExperimentContract.model_validate_json(
        spatial_contract_path.read_text()
    )
    detector_checkpoint_path = _resolve(base_contract.checkpoint_path)
    if (
        sha256_file(detector_checkpoint_path)
        != base_contract.checkpoint_sha256
    ):
        raise ValueError("proposal detector checkpoint hash differs")

    pnl_checkout = _resolve(arguments.pnl_checkout)
    keypoint_weights = _resolve(arguments.keypoint_weights)
    line_weights = _resolve(arguments.line_weights)
    if not (pnl_checkout / "inference.py").is_file():
        raise FileNotFoundError("PnLCalib checkout is incomplete")
    pnl_commit = subprocess.check_output(
        ["git", "-C", str(pnl_checkout), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if not _sealed(policy_contract.qualification_sequence):
        raise ValueError("qualification sequence was already accessed")
    if not _sealed(policy_contract.test_sequence):
        raise ValueError("test sequence was already accessed")

    contract = BallReacquisitionQualificationContract(
        policy_contract_path=str(arguments.policy_contract),
        policy_contract_sha256=sha256_file(policy_contract_path),
        policy_evidence_path=str(arguments.policy_evidence),
        policy_evidence_sha256=policy_evidence_sha256,
        final_training_evidence_path=str(arguments.training_evidence),
        final_training_evidence_sha256=sha256_file(training_evidence_path),
        verifier_checkpoint_path=training_evidence["checkpoint_path"],
        verifier_checkpoint_sha256=training_evidence["checkpoint_sha256"],
        base_spatial_contract_path=base_contract.base_policy_contract_path,
        base_spatial_contract_sha256=(
            base_contract.base_policy_contract_sha256
        ),
        candidate_protocol=BallReacquisitionCandidateProtocol(
            detector_checkpoint_path=base_contract.checkpoint_path,
            detector_checkpoint_sha256=base_contract.checkpoint_sha256,
        ),
        calibration_protocol=BallReacquisitionCalibrationProtocol(
            checkout_path=arguments.pnl_checkout,
            checkout_commit=pnl_commit,
            keypoint_weights_path=arguments.keypoint_weights,
            keypoint_weights_sha256=sha256_file(keypoint_weights),
            line_weights_path=arguments.line_weights,
            line_weights_sha256=sha256_file(line_weights),
        ),
        probability_threshold=selected.probability_threshold,
        minimum_normalized_candidate_area=(
            selected.minimum_normalized_candidate_area
        ),
        maximum_center_error_px=(
            base_contract.training.maximum_center_error_px
        ),
        minimum_precision=base_contract.qualification_minimum_precision,
        minimum_recall=base_contract.qualification_minimum_recall,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            contract.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": "qualification_authorized",
                "sequence": contract.qualification_sequence,
                "test_status": contract.test_access_status,
                "output": str(arguments.output),
                "output_sha256": sha256_file(output_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
