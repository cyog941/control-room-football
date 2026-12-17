#!/usr/bin/env python3
"""Freeze v14 one-shot qualification before SNGS081 asset access."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_consensus_release import (  # noqa: E402
    BallReacquisitionConsensusQualificationContract,
)
from control_room_vision.ball_reacquisition_ensemble import (  # noqa: E402
    BallReacquisitionConsensusContract,
    BallReacquisitionConsensusScore,
)
from control_room_vision.ball_reacquisition_release import (  # noqa: E402
    BallReacquisitionQualificationContract,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierContract,
)

CALIBRATION_LINEAGE = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v11-"
    "qualification-contract.json"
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


def _required_mapping(
    payload: dict[str, object],
    key: str,
) -> dict[str, object]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} is not a mapping")
    return cast(dict[str, object], value)


def _required_string(
    payload: dict[str, object],
    key: str,
) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} is not a string")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus-contract", type=Path, required=True)
    parser.add_argument("--consensus-evidence", type=Path, required=True)
    parser.add_argument("--training-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(
            f"v14 qualification contract exists: {output_path}"
        )

    consensus_path = _resolve(arguments.consensus_contract)
    selection_path = _resolve(arguments.consensus_evidence)
    training_path = _resolve(arguments.training_evidence)
    consensus = BallReacquisitionConsensusContract.model_validate_json(
        consensus_path.read_text()
    )
    selection = cast(
        dict[str, object],
        json.loads(selection_path.read_text()),
    )
    training = cast(
        dict[str, object],
        json.loads(training_path.read_text()),
    )
    if (
        selection.get("status") != "passed"
        or selection.get("contract_sha256")
        != sha256_file(consensus_path)
        or training.get("status") != "trained_development_only"
        or training.get("contract_sha256")
        != sha256_file(consensus_path)
        or training.get("selection_evidence_sha256")
        != sha256_file(selection_path)
        or training.get("qualification_access_status")
        != "not_downloaded_not_inspected"
        or training.get("test_access_status")
        != "not_downloaded_not_inspected"
    ):
        raise ValueError("v14 lineage is not qualification-ready")
    selected = BallReacquisitionConsensusScore.model_validate(
        selection.get("selected")
    )
    scratch = _required_mapping(training, "scratch")
    pretrained = _required_mapping(training, "pretrained")
    scratch_checkpoint = _resolve(
        _required_string(scratch, "checkpoint_path")
    )
    pretrained_checkpoint = _resolve(
        _required_string(pretrained, "checkpoint_path")
    )
    scratch_checkpoint_sha256 = _required_string(
        scratch,
        "checkpoint_sha256",
    )
    pretrained_checkpoint_sha256 = _required_string(
        pretrained,
        "checkpoint_sha256",
    )
    if (
        sha256_file(scratch_checkpoint) != scratch_checkpoint_sha256
        or sha256_file(pretrained_checkpoint)
        != pretrained_checkpoint_sha256
    ):
        raise ValueError("final consensus checkpoint hash differs")

    pretrained_cv_path = _resolve(
        consensus.pretrained_cross_validation_path
    )
    pretrained_cv = cast(
        dict[str, object],
        json.loads(pretrained_cv_path.read_text()),
    )
    verifier_contract_path = _resolve(
        _required_string(pretrained_cv, "contract_path")
    )
    verifier_contract = (
        BallReacquisitionVerifierContract.model_validate_json(
            verifier_contract_path.read_text()
        )
    )
    if (
        sha256_file(verifier_contract_path)
        != _required_string(pretrained_cv, "contract_sha256")
        or verifier_contract.experiment_id
        != "ball-reacquisition-verifier-v13"
    ):
        raise ValueError("v13 verifier lineage differs")

    calibration_lineage_path = _resolve(CALIBRATION_LINEAGE)
    calibration_lineage = (
        BallReacquisitionQualificationContract.model_validate_json(
            calibration_lineage_path.read_text()
        )
    )
    calibration = calibration_lineage.calibration_protocol
    pnl_checkout = _resolve(calibration.checkout_path)
    keypoint_weights = _resolve(calibration.keypoint_weights_path)
    line_weights = _resolve(calibration.line_weights_path)
    if (
        sha256_file(keypoint_weights)
        != calibration.keypoint_weights_sha256
        or sha256_file(line_weights) != calibration.line_weights_sha256
    ):
        raise ValueError("calibration weight hash differs")
    pnl_commit = subprocess.check_output(
        ["git", "-C", str(pnl_checkout), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if pnl_commit != calibration.checkout_commit:
        raise ValueError("calibration checkout commit differs")
    if not _sealed(consensus.qualification_sequence):
        raise ValueError("qualification sequence was already accessed")
    if not _sealed(consensus.test_sequence):
        raise ValueError("test sequence was already accessed")

    contract = BallReacquisitionConsensusQualificationContract(
        consensus_contract_path=str(arguments.consensus_contract),
        consensus_contract_sha256=sha256_file(consensus_path),
        consensus_evidence_path=str(arguments.consensus_evidence),
        consensus_evidence_sha256=sha256_file(selection_path),
        final_training_evidence_path=str(arguments.training_evidence),
        final_training_evidence_sha256=sha256_file(training_path),
        scratch_checkpoint_path=_required_string(
            scratch,
            "checkpoint_path",
        ),
        scratch_checkpoint_sha256=scratch_checkpoint_sha256,
        pretrained_checkpoint_path=_required_string(
            pretrained,
            "checkpoint_path",
        ),
        pretrained_checkpoint_sha256=pretrained_checkpoint_sha256,
        base_spatial_contract_path=(
            verifier_contract.base_policy_contract_path
        ),
        base_spatial_contract_sha256=(
            verifier_contract.base_policy_contract_sha256
        ),
        candidate_protocol=calibration_lineage.candidate_protocol,
        calibration_protocol=calibration,
        scratch_probability_threshold=(
            selected.scratch_probability_threshold
        ),
        pretrained_probability_threshold=(
            selected.pretrained_probability_threshold
        ),
        minimum_normalized_candidate_area=(
            selected.minimum_normalized_candidate_area
        ),
        maximum_center_error_px=(
            verifier_contract.training.maximum_center_error_px
        ),
        minimum_precision=verifier_contract.qualification_minimum_precision,
        minimum_recall=verifier_contract.qualification_minimum_recall,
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
