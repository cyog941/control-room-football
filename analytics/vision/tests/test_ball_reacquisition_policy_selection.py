import pytest
from control_room_vision.ball_policy_selection import BallPolicySequenceScore
from control_room_vision.ball_reacquisition_policy_selection import (
    BallReacquisitionCandidateScore,
    BallReacquisitionDevelopmentContract,
    build_reacquisition_policy_grid,
    select_robust_reacquisition_policy,
)
from control_room_vision.ball_tracking import BallTemporalConfig


def _base_config() -> BallTemporalConfig:
    return BallTemporalConfig(
        activation_threshold=0.05,
        continuation_threshold=0.001,
        maximum_displacement_px_per_sample=120,
        nominal_frame_step=5,
        maximum_gap_samples=2,
        continuity_weight=1,
    )


def _score(
    threshold: float,
    sequence_scores: tuple[tuple[float, float], ...],
) -> BallReacquisitionCandidateScore:
    return BallReacquisitionCandidateScore(
        temporal_config=_base_config().model_copy(
            update={"reacquisition_threshold": threshold}
        ),
        sequences=tuple(
            BallPolicySequenceScore(
                sequence=f"SNGS-{index:03d}",
                frame_stride=1,
                precision=precision,
                recall=recall,
                f1=(
                    2 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0
                ),
            )
            for index, (precision, recall) in enumerate(sequence_scores)
        ),
    )


def test_reacquisition_grid_preserves_base_policy() -> None:
    policies = build_reacquisition_policy_grid(
        base_config=_base_config(),
        reacquisition_thresholds=(0.075, 0.1),
    )

    assert tuple(
        policy.reacquisition_threshold for policy in policies
    ) == (0.075, 0.1)
    assert all(policy.activation_threshold == 0.05 for policy in policies)
    assert all(policy.maximum_gap_samples == 2 for policy in policies)


def test_reacquisition_selection_maximizes_worst_sequence_f1() -> None:
    conservative = _score(0.1, ((0.95, 0.72), (0.90, 0.80)))
    balanced = _score(0.075, ((0.90, 0.80), (0.88, 0.82)))

    selected = select_robust_reacquisition_policy(
        (conservative, balanced),
        minimum_precision=0.8,
        minimum_recall=0.7,
    )

    assert selected == balanced


def test_reacquisition_selection_rejects_any_sequence_gate_failure() -> None:
    failing = _score(0.1, ((0.95, 0.69), (0.90, 0.80)))

    with pytest.raises(
        ValueError,
        match="no reacquisition policy passes every development sequence",
    ):
        select_robust_reacquisition_policy(
            (failing,),
            minimum_precision=0.8,
            minimum_recall=0.7,
        )


def test_reacquisition_contract_rejects_an_unordered_grid() -> None:
    with pytest.raises(
        ValueError,
        match="thresholds must be unique and increasing",
    ):
        BallReacquisitionDevelopmentContract(
            source_contract_path="source.json",
            source_contract_sha256="a" * 64,
            base_policy_contract_path="base.json",
            base_policy_contract_sha256="b" * 64,
            reacquisition_thresholds=(0.1, 0.075),
        )
