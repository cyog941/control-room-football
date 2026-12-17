import pytest
from control_room_vision.ball_reacquisition_fusion import (
    FUSION_FEATURE_NAMES,
)
from control_room_vision.ball_reacquisition_fusion_contract import (
    BallReacquisitionFusionDevelopmentContract,
)


def _contract() -> BallReacquisitionFusionDevelopmentContract:
    return BallReacquisitionFusionDevelopmentContract(
        predecessor_qualification_path="qualification.json",
        predecessor_qualification_sha256="a" * 64,
        predecessor_failure_path="failure.json",
        predecessor_failure_sha256="b" * 64,
        consensus_contract_path="consensus.json",
        consensus_contract_sha256="c" * 64,
        final_component_training_path="training.json",
        final_component_training_sha256="d" * 64,
        scratch_cross_validation_path="scratch-cv.json",
        scratch_cross_validation_sha256="e" * 64,
        pretrained_cross_validation_path="pretrained-cv.json",
        pretrained_cross_validation_sha256="f" * 64,
        development_dataset_path="dataset.json",
        development_dataset_sha256="1" * 64,
        qualification_manifest_path="manifest.json.gz",
        qualification_manifest_sha256="2" * 64,
        scratch_checkpoint_path="scratch.pt",
        scratch_checkpoint_sha256="3" * 64,
        pretrained_checkpoint_path="pretrained.pt",
        pretrained_checkpoint_sha256="4" * 64,
        development_groups=(
            ("SNGS-033",),
            ("SNGS-085",),
            ("SNGS-086",),
            ("SNGS-087",),
            ("SNGS-088",),
            ("SNGS-081",),
        ),
    )


def test_v15_contract_freezes_model_and_isolation() -> None:
    contract = _contract()

    assert contract.feature_names == FUSION_FEATURE_NAMES
    assert contract.seed == 41
    assert contract.l2_penalty == 0.1
    assert contract.decision_thresholds == tuple(
        index / 20 for index in range(1, 20)
    )
    assert contract.minimum_precision == 0.9
    assert contract.minimum_recall == 0.65
    assert contract.qualification_sequence == "SNGS-082"
    assert contract.test_sequence == "SNGS-083"


def test_v15_contract_rejects_gate_change() -> None:
    payload = _contract().model_dump(mode="json")
    payload["minimum_recall"] = 0.64

    with pytest.raises(ValueError, match="v15 fusion policy"):
        BallReacquisitionFusionDevelopmentContract.model_validate(payload)


def test_v15_contract_requires_sngs081_as_sixth_group() -> None:
    payload = _contract().model_dump(mode="json")
    payload["development_groups"][-1] = ["SNGS-080"]

    with pytest.raises(ValueError, match="SNGS-081"):
        BallReacquisitionFusionDevelopmentContract.model_validate(payload)


def test_v15_contract_rejects_duplicate_development_sequence() -> None:
    payload = _contract().model_dump(mode="json")
    payload["development_groups"][1] = ["SNGS-033"]

    with pytest.raises(ValueError, match="unique"):
        BallReacquisitionFusionDevelopmentContract.model_validate(payload)
