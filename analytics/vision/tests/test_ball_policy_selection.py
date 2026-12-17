from pathlib import Path

import pytest
from control_room_vision.ball_policy_selection import (
    BallCandidateCache,
    BallPolicyDevelopmentContract,
    BallPolicyDevelopmentGrid,
    BallPolicyDevelopmentScore,
    BallPolicyDevelopmentSource,
    BallPolicySequenceScore,
    build_ball_policy_grid,
    development_source_frame_indices,
    read_ball_candidate_cache,
    score_ball_policy_development_sequence,
    select_robust_ball_policy,
    write_ball_candidate_cache,
)
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


def _config(
    *,
    activation: float,
    continuation: float = 0.001,
    displacement: float = 120,
    gap: int = 3,
) -> BallTemporalConfig:
    return BallTemporalConfig(
        activation_threshold=activation,
        continuation_threshold=continuation,
        maximum_displacement_px_per_sample=displacement,
        nominal_frame_step=5,
        maximum_gap_samples=gap,
        continuity_weight=1,
        use_velocity=True,
    )


def _score(
    config: BallTemporalConfig,
    *sequence_metrics: tuple[str, float, float, float],
) -> BallPolicyDevelopmentScore:
    return BallPolicyDevelopmentScore(
        temporal_config=config,
        sequences=tuple(
            BallPolicySequenceScore(
                sequence=name,
                frame_stride=frame_stride,
                precision=precision,
                recall=recall,
                f1=(
                    2 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0
                ),
            )
            for name, frame_stride, precision, recall in sequence_metrics
        ),
    )


def _candidate(
    x: float,
    confidence: float,
) -> ImageDetection:
    return ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=confidence,
        box=BoundingBox(
            x_min=x - 2,
            y_min=48,
            x_max=x + 2,
            y_max=52,
        ),
    )


def test_development_score_measures_the_causal_policy_on_one_sequence() -> None:
    score = score_ball_policy_development_sequence(
        sequence="development-a",
        frame_stride=1,
        candidates_by_frame={
            0: (_candidate(100, 0.90),),
            1: (_candidate(110, 0.01),),
            2: (_candidate(500, 0.95),),
        },
        truth_by_frame={
            0: (_candidate(100, 1).box,),
            1: (_candidate(110, 1).box,),
            2: (_candidate(120, 1).box,),
        },
        temporal_config=_config(activation=0.10),
        maximum_center_error_px=25,
    )

    assert score == BallPolicySequenceScore(
        sequence="development-a",
        frame_stride=1,
        precision=1,
        recall=2 / 3,
        f1=0.8,
    )


def test_development_source_indices_preserve_absolute_source_frames() -> None:
    source = BallPolicyDevelopmentSource(
        sequence="SNGS-033-window",
        labels_path="labels.json",
        frames_root="img1",
        first_source_frame=601,
        frame_count=6,
        frame_stride=2,
    )

    assert development_source_frame_indices(source) == (601, 603, 605)


def test_development_grid_emits_only_valid_unique_causal_policies() -> None:
    contract = BallPolicyDevelopmentContract(
        experiment_id="ball-v5-development",
        checkpoint_path="best.pt",
        checkpoint_sha256="a" * 64,
        training_evidence_path="training.json",
        training_evidence_sha256="b" * 64,
        candidate_floor=0.001,
        tile_size=640,
        maximum_center_error_px=25,
        minimum_precision=0.8,
        minimum_recall=0.7,
        nominal_frame_step=5,
        continuity_weight=1,
        use_velocity=True,
        sources=(
            BallPolicyDevelopmentSource(
                sequence="development-a",
                labels_path="labels.json",
                frames_root="img1",
                first_source_frame=1,
                frame_count=10,
                frame_stride=1,
            ),
        ),
        grid=BallPolicyDevelopmentGrid(
            activation_thresholds=(0.1, 0.2),
            continuation_thresholds=(0.001, 0.15),
            maximum_displacements_px_per_sample=(60,),
            maximum_gap_samples=(0, 1),
        ),
    )

    policies = build_ball_policy_grid(contract)

    assert len(policies) == 6
    assert policies[0].activation_threshold == 0.1
    assert policies[0].continuation_threshold == 0.001
    assert policies[-1].activation_threshold == 0.2
    assert policies[-1].continuation_threshold == 0.15
    assert all(
        policy.continuation_threshold <= policy.activation_threshold
        for policy in policies
    )


def test_ball_candidate_cache_round_trips_audited_detector_outputs(
    tmp_path: Path,
) -> None:
    cache = BallCandidateCache(
        sequence="development-a",
        checkpoint_sha256="a" * 64,
        candidate_floor=0.001,
        tile_size=640,
        source_frame_indices=(1, 2),
        candidates_by_frame={
            0: (_candidate(100, 0.9),),
            1: (),
        },
    )
    path = tmp_path / "development-a.json.gz"

    write_ball_candidate_cache(cache, path)

    assert read_ball_candidate_cache(path) == cache


def test_ball_candidate_cache_does_not_overwrite_existing_evidence(
    tmp_path: Path,
) -> None:
    cache = BallCandidateCache(
        sequence="development-a",
        checkpoint_sha256="a" * 64,
        candidate_floor=0.001,
        tile_size=640,
        source_frame_indices=(1,),
        candidates_by_frame={0: ()},
    )
    path = tmp_path / "development-a.json.gz"
    write_ball_candidate_cache(cache, path)

    with pytest.raises(FileExistsError, match="already exists"):
        write_ball_candidate_cache(cache, path)


def test_policy_selection_maximizes_the_worst_sequence_f1() -> None:
    fragile = _score(
        _config(activation=0.25),
        ("development-a", 1, 0.99, 0.99),
        ("development-b", 1, 0.80, 0.70),
    )
    robust = _score(
        _config(activation=0.15),
        ("development-a", 1, 0.91, 0.82),
        ("development-b", 1, 0.90, 0.80),
    )

    selected = select_robust_ball_policy(
        (fragile, robust),
        minimum_precision=0.8,
        minimum_recall=0.7,
    )

    assert selected == robust


def test_policy_selection_rejects_a_candidate_that_fails_any_sequence() -> None:
    failing = _score(
        _config(activation=0.10),
        ("development-a", 1, 0.95, 0.90),
        ("development-b", 1, 0.79, 0.88),
    )
    passing = _score(
        _config(activation=0.20),
        ("development-a", 1, 0.88, 0.75),
        ("development-b", 1, 0.84, 0.72),
    )

    selected = select_robust_ball_policy(
        (failing, passing),
        minimum_precision=0.8,
        minimum_recall=0.7,
    )

    assert selected == passing


def test_policy_selection_prefers_the_tighter_policy_when_metrics_tie() -> None:
    loose = _score(
        _config(activation=0.10, displacement=220, gap=3),
        ("development-a", 1, 0.90, 0.80),
    )
    tight = _score(
        _config(activation=0.15, displacement=120, gap=1),
        ("development-a", 1, 0.90, 0.80),
    )

    selected = select_robust_ball_policy(
        (loose, tight),
        minimum_precision=0.8,
        minimum_recall=0.7,
    )

    assert selected == tight


def test_policy_selection_requires_at_least_one_candidate_to_pass_every_gate() -> None:
    failing = _score(
        _config(activation=0.10),
        ("development-a", 1, 0.95, 0.69),
    )

    with pytest.raises(ValueError, match="no temporal policy passes"):
        select_robust_ball_policy(
            (failing,),
            minimum_precision=0.8,
            minimum_recall=0.7,
        )
