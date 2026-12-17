import json
from pathlib import Path

import pytest
from control_room_vision.assets import sha256_file
from control_room_vision.ball_evaluation import BallFullFrameTestMetrics
from control_room_vision.ball_policy import build_ball_policy_gate_evidence
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.contracts import (
    BoundingBox,
    FrameQuality,
    ImageDetection,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
)
from control_room_vision.spatial_ball_policy import SpatialBallFilterPolicy
from control_room_vision.spatial_ball_release import (
    replace_spatial_ball_track_window,
    validate_spatial_ball_release_lineage,
)


def _frame(frame_index: int) -> TrackFrame:
    return TrackFrame(
        match_id="match",
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        source_width=96,
        source_height=64,
        quality=FrameQuality(
            perception=0.8,
            calibration=0,
            visibility=0.5,
            usable=False,
            reasons=("calibration_quality_below_threshold",),
        ),
        objects=(
            TrackedObject(
                track_id=10,
                object_class=ObjectClass.PLAYER,
                confidence=0.9,
                image_box=BoundingBox(
                    x_min=10,
                    y_min=10,
                    x_max=20,
                    y_max=30,
                ),
                image_x=15,
                image_y=30,
            ),
        ),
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


def test_spatial_release_filters_off_pitch_candidates_before_tracking(
    video_fixture: Path,
) -> None:
    first = _candidate(10, 10, 0.8)
    continuation = _candidate(12, 10, 0.01)
    outside = _candidate(60, 60, 0.99)
    outputs = iter(
        (
            (outside, first),
            (),
            (outside, continuation),
            (),
        )
    )

    released = replace_spatial_ball_track_window(
        frames=[_frame(1), _frame(2)],
        video_path=video_fixture,
        predictor=lambda image: (
            next(outputs)
            if image.shape == (64, 64, 3)
            else pytest.fail("unexpected tile shape")
        ),
        tile_size=64,
        candidate_floor=0.001,
        temporal_config=BallTemporalConfig(
            activation_threshold=0.05,
            continuation_threshold=0.001,
            maximum_displacement_px_per_sample=120,
            nominal_frame_step=5,
            maximum_gap_samples=2,
            continuity_weight=1,
            use_velocity=True,
        ),
        homographies=GroundHomographySequence(
            provider="test",
            coordinate_system="pitch_center_metres",
            projections=(
                FrameGroundHomography(
                    frame_index=1,
                    ground_homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                ),
                FrameGroundHomography(
                    frame_index=2,
                    ground_homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                ),
            ),
        ),
        spatial_filter_policy=SpatialBallFilterPolicy(
            pitch_margin_m=0,
            maximum_homography_age_frames=4,
            missing_calibration_policy="preserve_candidates",
            minimum_calibration_sample_coverage=0.9,
        ),
    )

    balls = [
        next(
            item
            for item in frame.objects
            if item.object_class is ObjectClass.BALL
        )
        for frame in released
    ]
    assert balls[0].image_box == first.box
    assert balls[1].image_box == continuation.box
    assert all(
        [item.object_class for item in frame.objects].count(ObjectClass.PLAYER)
        == 1
        for frame in released
    )


def test_spatial_release_lineage_requires_unchanged_passing_test_evidence(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    training = tmp_path / "training.json"
    training.write_text(
        json.dumps(
            {
                "run_id": "ball-v7",
                "best_checkpoint_sha256": sha256_file(checkpoint),
            }
        )
    )
    development = tmp_path / "development.json"
    development.write_text('{"status":"passed"}')
    contract = tmp_path / "contract.json"
    contract.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "experiment_id": "ball-v7-spatial",
                "model_lineage": {
                    "training_run_id": "ball-v7",
                    "training_evidence_sha256": sha256_file(training),
                    "checkpoint_sha256": sha256_file(checkpoint),
                },
                "maximum_detections": 50,
                "frozen_temporal_policy": {
                    "selection_mode": "causal_constant_velocity",
                    "activation_threshold": 0.05,
                    "candidate_floor": 0.001,
                    "continuation_threshold": 0.001,
                    "maximum_displacement_px_per_sample": 120,
                    "nominal_frame_step": 5,
                    "maximum_gap_samples": 2,
                    "continuity_weight": 1,
                    "use_velocity": True,
                },
                "calibration_lineage": {
                    "provider": "PnLCalib external research comparator",
                    "checkout_commit": "a" * 40,
                    "keypoint_weights_sha256": "b" * 64,
                    "line_weights_sha256": "c" * 64,
                    "calibration_frame_stride": 5,
                },
                "spatial_filter_policy": {
                    "pitch_margin_m": 0,
                    "maximum_homography_age_frames": 4,
                    "missing_calibration_policy": "preserve_candidates",
                    "minimum_calibration_sample_coverage": 0.9,
                },
                "development_selection_evidence": {
                    "path": "development.json",
                    "sha256": sha256_file(development),
                },
                "validation_gate": {
                    "sequence": "SNGS-092",
                    "frame_stride": 1,
                    "maximum_center_error_px": 25,
                    "minimum_full_frame_precision": 0.8,
                    "minimum_full_frame_recall": 0.7,
                    "policy": "qualification_only_no_parameter_selection",
                },
                "release_gate": {
                    "sequence": "SNGS-093",
                    "frame_stride": 1,
                    "maximum_center_error_px": 25,
                    "minimum_full_frame_precision": 0.8,
                    "minimum_full_frame_recall": 0.7,
                    "policy": "one_shot_held_out_sequence",
                },
            }
        )
    )
    from control_room_vision.spatial_ball_policy import (
        validate_spatial_ball_policy_lineage,
    )

    lineage = validate_spatial_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training,
        checkpoint_path=checkpoint,
        development_evidence_path=development,
    )
    metrics = BallFullFrameTestMetrics(
        frame_count=750,
        ground_truth_ball_frames=600,
        threshold=0.05,
        true_positives=550,
        false_positives=20,
        false_negatives=50,
        precision=550 / 570,
        recall=550 / 600,
        f1=1100 / 1170,
        end_to_end_ms_per_frame=70,
    )
    qualification = tmp_path / "qualification.json"
    qualification_evidence = build_ball_policy_gate_evidence(
            run_id="qualification",
            phase="validation",
            lineage=lineage.ball_policy,
            sequence="SNGS-092",
            metrics=metrics,
            dependency_versions={},
            hardware="Darwin arm64",
        )
    qualification.write_text(
        json.dumps(
            qualification_evidence.model_dump(mode="json")
            | {
                "policy_mode": "pitch_aware_causal_constant_velocity",
                "spatial_filter_policy": (
                    lineage.contract.spatial_filter_policy.model_dump(
                        mode="json"
                    )
                ),
            }
        )
    )
    test_evidence = build_ball_policy_gate_evidence(
        run_id="one-shot-test",
        phase="test",
        lineage=lineage.ball_policy,
        sequence="SNGS-093",
        metrics=metrics,
        dependency_versions={},
        hardware="Darwin arm64",
    )
    test_path = tmp_path / "test.json"
    test_path.write_text(
        json.dumps(
            test_evidence.model_dump(mode="json")
            | {
                "policy_mode": "pitch_aware_causal_constant_velocity",
                "spatial_filter_policy": (
                    lineage.contract.spatial_filter_policy.model_dump(
                        mode="json"
                    )
                ),
            }
        )
    )

    released = validate_spatial_ball_release_lineage(
        contract_path=contract,
        training_evidence_path=training,
        development_evidence_path=development,
        checkpoint_path=checkpoint,
        qualification_evidence_path=qualification,
        qualification_evidence_sha256=sha256_file(qualification),
        test_evidence_path=test_path,
        test_evidence_sha256=sha256_file(test_path),
    )

    assert released.test_evidence.sequence == "SNGS-093"
    assert released.policy.contract.maximum_detections == 50
    with pytest.raises(ValueError, match="test evidence hash"):
        validate_spatial_ball_release_lineage(
            contract_path=contract,
            training_evidence_path=training,
            development_evidence_path=development,
            checkpoint_path=checkpoint,
            qualification_evidence_path=qualification,
            qualification_evidence_sha256=sha256_file(qualification),
            test_evidence_path=test_path,
            test_evidence_sha256="0" * 64,
        )
