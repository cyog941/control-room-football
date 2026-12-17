from pathlib import Path

import pytest
from control_room_vision.assets import sha256_file
from control_room_vision.ball_policy_selection import BallPolicySequenceScore
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
    HomographyGenerationProvenance,
)
from control_room_vision.spatial_ball_policy import CalibrationModelLineage
from control_room_vision.spatial_ball_policy_selection import (
    SpatialBallPolicyCandidate,
    SpatialBallPolicyDevelopmentContract,
    SpatialBallPolicyDevelopmentGrid,
    SpatialBallPolicyDevelopmentScore,
    SpatialBallPolicyDevelopmentSource,
    build_spatial_ball_policy_grid,
    score_spatial_ball_policy_development_sequence,
    select_robust_spatial_ball_policy,
    validate_spatial_development_calibration,
)


def _candidate(
    x: float,
    y: float,
    confidence: float,
) -> ImageDetection:
    return ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=confidence,
        box=BoundingBox(
            x_min=x - 2,
            y_min=y - 2,
            x_max=x + 2,
            y_max=y + 2,
        ),
    )


def _source() -> SpatialBallPolicyDevelopmentSource:
    return SpatialBallPolicyDevelopmentSource(
        sequence="development-a",
        labels_path="labels.json",
        frames_root="img1",
        video_path="match.mp4",
        homographies_path="homographies.json",
        first_source_frame=1,
        frame_count=10,
        frame_stride=1,
    )


def _contract() -> SpatialBallPolicyDevelopmentContract:
    return SpatialBallPolicyDevelopmentContract(
        experiment_id="ball-v7-spatial-development",
        checkpoint_path="best.pt",
        checkpoint_sha256="a" * 64,
        training_evidence_path="training.json",
        training_evidence_sha256="b" * 64,
        candidate_floor=0.001,
        tile_size=640,
        maximum_detections=50,
        maximum_center_error_px=25,
        minimum_precision=0.8,
        minimum_recall=0.7,
        nominal_frame_step=5,
        continuity_weight=1,
        use_velocity=True,
        calibration_lineage=CalibrationModelLineage(
            provider="PnLCalib external research comparator",
            checkout_commit="c" * 40,
            keypoint_weights_sha256="d" * 64,
            line_weights_sha256="e" * 64,
            calibration_frame_stride=5,
        ),
        minimum_calibration_sample_coverage=0.9,
        sources=(_source(),),
        grid=SpatialBallPolicyDevelopmentGrid(
            activation_thresholds=(0.1, 0.2),
            continuation_thresholds=(0.001, 0.15),
            maximum_displacements_px_per_sample=(60,),
            maximum_gap_samples=(1,),
            pitch_margins_m=(0, 2),
            maximum_homography_ages_frames=(4,),
        ),
    )


def _temporal_config(activation: float = 0.2) -> BallTemporalConfig:
    return BallTemporalConfig(
        activation_threshold=activation,
        continuation_threshold=0.001,
        maximum_displacement_px_per_sample=120,
        nominal_frame_step=5,
        maximum_gap_samples=3,
        continuity_weight=1,
        use_velocity=True,
    )


def _policy(
    *,
    activation: float = 0.2,
    pitch_margin_m: float = 0,
) -> SpatialBallPolicyCandidate:
    return SpatialBallPolicyCandidate(
        temporal_config=_temporal_config(activation),
        pitch_margin_m=pitch_margin_m,
        maximum_homography_age_frames=4,
    )


def _score(
    policy: SpatialBallPolicyCandidate,
    *metrics: tuple[str, float, float],
) -> SpatialBallPolicyDevelopmentScore:
    return SpatialBallPolicyDevelopmentScore(
        policy=policy,
        sequences=tuple(
            BallPolicySequenceScore(
                sequence=sequence,
                frame_stride=1,
                precision=precision,
                recall=recall,
                f1=(
                    2 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0
                ),
            )
            for sequence, precision, recall in metrics
        ),
    )


def _homographies(video_sha256: str) -> GroundHomographySequence:
    return GroundHomographySequence(
        provider="PnLCalib external research comparator",
        coordinate_system="pitch_center_metres",
        generation=HomographyGenerationProvenance(
            source_video_sha256=video_sha256,
            calibration_checkout_commit="c" * 40,
            keypoint_weights_sha256="d" * 64,
            line_weights_sha256="e" * 64,
            start_frame=0,
            sample_count=2,
            frame_stride=5,
        ),
        projections=(
            FrameGroundHomography(
                frame_index=0,
                ground_homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            ),
            FrameGroundHomography(
                frame_index=5,
                ground_homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            ),
        ),
    )


def test_spatial_grid_expands_only_valid_temporal_and_pitch_policies() -> None:
    policies = build_spatial_ball_policy_grid(_contract())

    assert len(policies) == 6
    assert policies[0].pitch_margin_m == 0
    assert policies[-1].pitch_margin_m == 2
    assert all(
        policy.temporal_config.continuation_threshold
        <= policy.temporal_config.activation_threshold
        for policy in policies
    )


def test_spatial_development_score_filters_distractors_before_tracking() -> None:
    on_pitch_first = _candidate(10, 10, 0.9)
    on_pitch_second = _candidate(15, 10, 0.01)
    outside = _candidate(100, 100, 0.99)

    score = score_spatial_ball_policy_development_sequence(
        sequence="development-a",
        frame_stride=1,
        candidates_by_frame={
            0: (outside, on_pitch_first),
            1: (outside, on_pitch_second),
        },
        truth_by_frame={
            0: (on_pitch_first.box,),
            1: (on_pitch_second.box,),
        },
        homographies=GroundHomographySequence(
            provider="test",
            coordinate_system="pitch_center_metres",
            projections=(
                FrameGroundHomography(
                    frame_index=0,
                    ground_homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                ),
            ),
        ),
        policy=_policy(),
        maximum_center_error_px=25,
    )

    assert score.precision == 1
    assert score.recall == 1


def test_spatial_selection_requires_every_sequence_to_pass() -> None:
    fragile = _score(
        _policy(activation=0.1),
        ("development-a", 0.95, 0.9),
        ("development-b", 0.79, 0.9),
    )
    robust = _score(
        _policy(activation=0.2),
        ("development-a", 0.9, 0.8),
        ("development-b", 0.85, 0.75),
    )

    selected = select_robust_spatial_ball_policy(
        (fragile, robust),
        minimum_precision=0.8,
        minimum_recall=0.7,
    )

    assert selected == robust


def test_spatial_selection_prefers_tighter_pitch_margin_when_metrics_tie() -> None:
    loose = _score(_policy(pitch_margin_m=2), ("development-a", 0.9, 0.8))
    tight = _score(_policy(pitch_margin_m=0), ("development-a", 0.9, 0.8))

    selected = select_robust_spatial_ball_policy(
        (loose, tight),
        minimum_precision=0.8,
        minimum_recall=0.7,
    )

    assert selected == tight


def test_spatial_calibration_verifies_lineage_video_and_coverage(
    tmp_path: Path,
) -> None:
    video = tmp_path / "match.mp4"
    video.write_bytes(b"video")

    coverage = validate_spatial_development_calibration(
        contract=_contract(),
        homographies=_homographies(sha256_file(video)),
        source_video_path=video,
    )

    assert coverage == 1


def test_spatial_calibration_rejects_missing_generation_provenance(
    tmp_path: Path,
) -> None:
    video = tmp_path / "match.mp4"
    video.write_bytes(b"video")
    homographies = _homographies(sha256_file(video)).model_copy(
        update={"generation": None}
    )

    with pytest.raises(ValueError, match="provenance is missing"):
        validate_spatial_development_calibration(
            contract=_contract(),
            homographies=homographies,
            source_video_path=video,
        )


def test_spatial_calibration_rejects_different_source_video(
    tmp_path: Path,
) -> None:
    video = tmp_path / "match.mp4"
    video.write_bytes(b"video")

    with pytest.raises(ValueError, match="source video hash"):
        validate_spatial_development_calibration(
            contract=_contract(),
            homographies=_homographies("f" * 64),
            source_video_path=video,
        )
