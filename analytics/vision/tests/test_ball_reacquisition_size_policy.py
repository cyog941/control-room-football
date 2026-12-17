import pytest
from control_room_vision.ball_reacquisition_size_policy import (
    BallReacquisitionFixedSizePolicyContract,
    BallReacquisitionSizePolicyContract,
    BallReacquisitionSizePolicyFold,
    select_robust_size_policy,
)


def test_size_policy_removes_tiny_false_reacquisitions_in_every_fold() -> None:
    selected = select_robust_size_policy(
        folds=(
            BallReacquisitionSizePolicyFold(
                fold_index=0,
                held_out_sequences=("A",),
                probabilities=(0.8, 0.8, 0.7),
                labels=(1, 0, 1),
                normalized_candidate_areas=(0.2, 0.01, 0.15),
            ),
            BallReacquisitionSizePolicyFold(
                fold_index=1,
                held_out_sequences=("B",),
                probabilities=(0.9, 0.7, 0.6),
                labels=(1, 0, 1),
                normalized_candidate_areas=(0.18, 0.02, 0.12),
            ),
        ),
        probability_thresholds=(0.5,),
        minimum_normalized_candidate_areas=(0.0, 0.1),
        minimum_precision=0.9,
        minimum_recall=0.5,
    )

    assert selected.probability_threshold == 0.5
    assert selected.minimum_normalized_candidate_area == 0.1
    assert selected.pooled.precision == 1
    assert selected.pooled.recall == 1


def test_size_policy_contract_keeps_release_matches_distinct() -> None:
    with pytest.raises(ValueError, match="must remain distinct"):
        BallReacquisitionSizePolicyContract(
            base_contract_path="contract.json",
            base_contract_sha256="a" * 64,
            dataset_evidence_path="dataset.json",
            dataset_evidence_sha256="b" * 64,
            development_evidence_path="development.json",
            development_evidence_sha256="c" * 64,
            probability_thresholds=(0.05, 0.06, 0.07),
            minimum_normalized_candidate_areas=(0, 0.0001),
            qualification_sequence="Q",
            test_sequence="Q",
        )


def test_v12_fixed_policy_carries_forward_v11_decision_without_selection() -> None:
    contract = BallReacquisitionFixedSizePolicyContract(
        development_contract_path="v12-contract.json",
        development_contract_sha256="a" * 64,
        dataset_evidence_path="v12-dataset.json",
        dataset_evidence_sha256="b" * 64,
        predecessor_policy_evidence_path="v11-policy.json",
        predecessor_policy_evidence_sha256="c" * 64,
    )

    assert contract.probability_threshold == 0.07
    assert (
        contract.minimum_normalized_candidate_area
        == 150 / (1920 * 1080)
    )
    assert contract.policy == "carried_forward_unchanged_no_selection"


def test_v13_fixed_policy_carries_forward_v12_decision_without_selection() -> None:
    contract = BallReacquisitionFixedSizePolicyContract(
        experiment_id="ball-reacquisition-verifier-v13",
        development_contract_path="v13-contract.json",
        development_contract_sha256="a" * 64,
        dataset_evidence_path="v13-dataset.json",
        dataset_evidence_sha256="b" * 64,
        predecessor_policy_evidence_path="v12-policy.json",
        predecessor_policy_evidence_sha256="c" * 64,
    )

    assert contract.experiment_id == "ball-reacquisition-verifier-v13"
    assert contract.probability_threshold == 0.07
    assert (
        contract.minimum_normalized_candidate_area
        == 150 / (1920 * 1080)
    )
