import pytest
from control_room_vision.ball_reacquisition_ensemble import (
    BallReacquisitionConsensusContract,
    BallReacquisitionConsensusFold,
    select_robust_consensus_policy,
)


def test_v14_contract_freezes_complementary_component_policy() -> None:
    contract = BallReacquisitionConsensusContract(
        scratch_cross_validation_path="v12.json",
        scratch_cross_validation_sha256="a" * 64,
        pretrained_cross_validation_path="v13.json",
        pretrained_cross_validation_sha256="b" * 64,
        predecessor_failure_path="v13-failure.json",
        predecessor_failure_sha256="c" * 64,
        dataset_evidence_path="dataset.json",
        dataset_evidence_sha256="d" * 64,
        qualification_sequence="SNGS-081",
        test_sequence="SNGS-083",
    )

    assert contract.component_combination == "logical_and"
    assert contract.scratch_probability_threshold == 0.07
    assert contract.pretrained_probability_thresholds == tuple(
        index / 100 for index in range(5, 55, 5)
    )
    assert contract.minimum_normalized_candidate_area == (
        150 / (1920 * 1080)
    )


def test_v14_contract_keeps_release_sequences_distinct() -> None:
    with pytest.raises(ValueError, match="must remain distinct"):
        BallReacquisitionConsensusContract(
            scratch_cross_validation_path="v12.json",
            scratch_cross_validation_sha256="a" * 64,
            pretrained_cross_validation_path="v13.json",
            pretrained_cross_validation_sha256="b" * 64,
            predecessor_failure_path="v13-failure.json",
            predecessor_failure_sha256="c" * 64,
            dataset_evidence_path="dataset.json",
            dataset_evidence_sha256="d" * 64,
            qualification_sequence="SNGS-081",
            test_sequence="SNGS-081",
        )


def test_consensus_selection_requires_every_fold_to_pass() -> None:
    selected = select_robust_consensus_policy(
        folds=(
            BallReacquisitionConsensusFold(
                fold_index=0,
                held_out_sequences=("A",),
                scratch_probabilities=(0.9, 0.8, 0.9),
                pretrained_probabilities=(0.9, 0.01, 0.6),
                labels=(1, 0, 1),
                normalized_candidate_areas=(0.2, 0.2, 0.2),
            ),
            BallReacquisitionConsensusFold(
                fold_index=1,
                held_out_sequences=("B",),
                scratch_probabilities=(0.8, 0.7, 0.8),
                pretrained_probabilities=(0.8, 0.02, 0.4),
                labels=(1, 0, 1),
                normalized_candidate_areas=(0.2, 0.2, 0.2),
            ),
        ),
        scratch_probability_threshold=0.07,
        pretrained_probability_thresholds=(0.05, 0.5),
        minimum_normalized_candidate_area=0.1,
        minimum_precision=0.9,
        minimum_recall=0.5,
    )

    assert selected.pretrained_probability_threshold == 0.05
    assert selected.pooled.precision == 1
    assert selected.pooled.recall == 1
