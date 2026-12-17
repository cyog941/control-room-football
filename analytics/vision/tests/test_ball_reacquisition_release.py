from pathlib import Path

import pytest
from control_room_vision.ball_reacquisition_release import (
    BallReacquisitionCalibrationProtocol,
    BallReacquisitionCandidateProtocol,
    BallReacquisitionQualificationContract,
    score_ball_reacquisition_events,
)


def _contract(**changes: object) -> BallReacquisitionQualificationContract:
    values: dict[str, object] = {
        "policy_contract_path": "policy.json",
        "policy_contract_sha256": "a" * 64,
        "policy_evidence_path": "development.json",
        "policy_evidence_sha256": "b" * 64,
        "final_training_evidence_path": "training.json",
        "final_training_evidence_sha256": "c" * 64,
        "verifier_checkpoint_path": "verifier.pt",
        "verifier_checkpoint_sha256": "d" * 64,
        "base_spatial_contract_path": "spatial.json",
        "base_spatial_contract_sha256": "e" * 64,
        "candidate_protocol": BallReacquisitionCandidateProtocol(
            detector_checkpoint_path="detector.pt",
            detector_checkpoint_sha256="f" * 64,
        ),
        "calibration_protocol": BallReacquisitionCalibrationProtocol(
            checkout_path=Path("PnLCalib"),
            checkout_commit="1" * 40,
            keypoint_weights_path=Path("kp.pt"),
            keypoint_weights_sha256="2" * 64,
            line_weights_path=Path("line.pt"),
            line_weights_sha256="3" * 64,
        ),
    }
    values.update(changes)
    return BallReacquisitionQualificationContract.model_validate(values)


def test_qualification_contract_freezes_one_shot_component_gate() -> None:
    contract = _contract()

    assert contract.qualification_sequence == "SNGS-080"
    assert contract.test_sequence == "SNGS-083"
    assert contract.frame_count == 750
    assert contract.probability_threshold == 0.07
    assert (
        contract.minimum_normalized_candidate_area
        == 150 / (1920 * 1080)
    )
    assert contract.minimum_precision == 0.8
    assert contract.minimum_recall == 0.7
    assert contract.policy == "qualification_only_no_parameter_selection"


def test_qualification_contract_rejects_changed_release_gate() -> None:
    with pytest.raises(ValueError, match="release gate must remain frozen"):
        _contract(minimum_precision=0.7)


def test_qualification_contract_keeps_test_sequence_frozen() -> None:
    with pytest.raises(ValueError, match="Input should be 'SNGS-083'"):
        _contract(test_sequence="SNGS-080")


def test_event_scoring_requires_probability_and_resolution_normalized_size() -> None:
    score = score_ball_reacquisition_events(
        source_frame_indices=(1, 2, 3, 4),
        probabilities=(0.9, 0.8, 0.06, 0.9),
        normalized_candidate_areas=(0.001, 0.00001, 0.001, 0.001),
        labels=(1, 0, 0, 1),
        probability_threshold=0.07,
        minimum_normalized_candidate_area=0.0001,
    )

    assert tuple(item.accepted for item in score.predictions) == (
        True,
        False,
        False,
        True,
    )
    assert score.metrics.precision == 1
    assert score.metrics.recall == 1
