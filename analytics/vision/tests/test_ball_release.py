from pathlib import Path
from typing import Literal

import pytest
from control_room_vision.assets import sha256_file
from control_room_vision.ball_evaluation import (
    BallFullFrameTestMetrics,
    BallTestEvidence,
    BallTileTestMetrics,
    write_ball_test_evidence,
)
from control_room_vision.ball_policy import (
    BallPolicyGateEvidence,
    write_ball_policy_gate_evidence,
)
from control_room_vision.ball_release import (
    replace_ball_track_window,
    validate_ball_release_contract,
)
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.contracts import (
    BoundingBox,
    FrameQuality,
    ImageDetection,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)


def _write_test_evidence(
    tmp_path: Path,
    *,
    status: Literal["passed", "failed"],
    temporal: bool = False,
) -> tuple[Path, Path]:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"trained")
    reasons = (
        ("full_frame_recall_below_threshold",)
        if status == "failed"
        else ()
    )
    evidence = BallTestEvidence(
        schema_version="3.0" if temporal else "2.0",
        run_id="ball-v2-test",
        training_run_id="ball-v2",
        dataset_manifest_path=str(tmp_path / "manifest.json"),
        dataset_manifest_sha256="1" * 64,
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=sha256_file(checkpoint),
        threshold_evidence_path=str(tmp_path / "threshold-evidence.json"),
        threshold_evidence_sha256="2" * 64,
        tile_size=64,
        maximum_center_error_px=25,
        test_sequences=("SNGS-test",),
        temporal_config=(
            BallTemporalConfig(
                activation_threshold=0.37,
                continuation_threshold=0.001,
                maximum_displacement_px_per_sample=80,
                nominal_frame_step=5,
                maximum_gap_samples=1,
                continuity_weight=1,
                use_velocity=True,
            )
            if temporal
            else None
        ),
        status=status,
        minimum_full_frame_precision=0.8,
        minimum_full_frame_recall=0.7,
        reasons=reasons,
        tile_metrics=BallTileTestMetrics(
            image_count=10,
            instance_count=5,
            precision_at_best_f1=0.9,
            recall_at_best_f1=0.8,
            map50=0.85,
            map50_95=0.4,
            inference_ms_per_image=10,
        ),
        full_frame_metrics=BallFullFrameTestMetrics(
            frame_count=10,
            ground_truth_ball_frames=5,
            threshold=0.37,
            true_positives=4 if status == "passed" else 2,
            false_positives=0,
            false_negatives=1 if status == "passed" else 3,
            precision=1,
            recall=0.8 if status == "passed" else 0.4,
            f1=8 / 9 if status == "passed" else 4 / 7,
        ),
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )
    evidence_path = tmp_path / "test-evidence.json"
    write_ball_test_evidence(evidence, evidence_path)
    return evidence_path, checkpoint


def _write_policy_test_evidence(
    tmp_path: Path,
    *,
    phase: Literal["validation", "test"] = "test",
    status: Literal["passed", "failed"] = "passed",
) -> tuple[Path, Path]:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"trained-v4")
    reasons = (
        ("full_frame_precision_below_threshold",)
        if status == "failed"
        else ()
    )
    evidence = BallPolicyGateEvidence(
        run_id="ball-v4-test",
        phase=phase,
        experiment_id="ball-v4-policy",
        contract_path="docs/benchmarks/ball-v4-policy-contract.json",
        contract_sha256="1" * 64,
        training_run_id="ball-v3",
        training_evidence_sha256="2" * 64,
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=sha256_file(checkpoint),
        sequence="SNGS-test",
        frame_stride=5,
        candidate_floor=0.001,
        temporal_config=BallTemporalConfig(
            activation_threshold=0.25,
            continuation_threshold=0.08,
            maximum_displacement_px_per_sample=60,
            nominal_frame_step=5,
            maximum_gap_samples=0,
            continuity_weight=1,
            use_velocity=True,
        ),
        maximum_center_error_px=25,
        minimum_full_frame_precision=0.8,
        minimum_full_frame_recall=0.7,
        status=status,
        reasons=reasons,
        full_frame_metrics=BallFullFrameTestMetrics(
            frame_count=150,
            ground_truth_ball_frames=100,
            threshold=0.25,
            true_positives=74,
            false_positives=15 if status == "passed" else 30,
            false_negatives=26,
            precision=0.831 if status == "passed" else 0.712,
            recall=0.74,
            f1=0.783,
            end_to_end_ms_per_frame=72,
        ),
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )
    evidence_path = tmp_path / f"policy-{phase}-{status}.json"
    write_ball_policy_gate_evidence(evidence, evidence_path)
    return evidence_path, checkpoint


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
            TrackedObject(
                track_id=900_000,
                object_class=ObjectClass.BALL,
                confidence=0.2,
                image_box=BoundingBox(
                    x_min=30,
                    y_min=30,
                    x_max=35,
                    y_max=35,
                ),
                image_x=32.5,
                image_y=35,
            ),
        ),
    )


def test_release_contract_rejects_a_failed_held_out_gate(tmp_path: Path) -> None:
    evidence, checkpoint = _write_test_evidence(tmp_path, status="failed")

    with pytest.raises(ValueError, match="did not pass"):
        validate_ball_release_contract(
            test_evidence_path=evidence,
            checkpoint_path=checkpoint,
        )


def test_release_contract_freezes_the_passing_checkpoint_and_threshold(
    tmp_path: Path,
) -> None:
    evidence, checkpoint = _write_test_evidence(tmp_path, status="passed")

    contract = validate_ball_release_contract(
        test_evidence_path=evidence,
        checkpoint_path=checkpoint,
    )

    assert contract.test_run_id == "ball-v2-test"
    assert contract.checkpoint_sha256 == sha256_file(checkpoint)
    assert contract.frozen_threshold == 0.37
    assert contract.tile_size == 64


def test_release_contract_rejects_a_checkpoint_changed_after_test(
    tmp_path: Path,
) -> None:
    evidence, checkpoint = _write_test_evidence(tmp_path, status="passed")
    checkpoint.write_bytes(b"different checkpoint")

    with pytest.raises(ValueError, match="checkpoint hash"):
        validate_ball_release_contract(
            test_evidence_path=evidence,
            checkpoint_path=checkpoint,
        )


def test_release_contract_freezes_the_passing_temporal_policy(
    tmp_path: Path,
) -> None:
    evidence, checkpoint = _write_test_evidence(
        tmp_path,
        status="passed",
        temporal=True,
    )

    contract = validate_ball_release_contract(
        test_evidence_path=evidence,
        checkpoint_path=checkpoint,
    )

    assert contract.temporal_config is not None
    assert contract.temporal_config.activation_threshold == 0.37
    assert contract.temporal_config.maximum_gap_samples == 1


def test_release_contract_accepts_a_passing_v4_policy_test(
    tmp_path: Path,
) -> None:
    evidence, checkpoint = _write_policy_test_evidence(tmp_path)

    contract = validate_ball_release_contract(
        test_evidence_path=evidence,
        checkpoint_path=checkpoint,
        policy_tile_size=640,
    )

    assert contract.test_run_id == "ball-v4-test"
    assert contract.test_sequences == ("SNGS-test",)
    assert contract.frozen_threshold == 0.25
    assert contract.tile_size == 640
    assert contract.temporal_config is not None
    assert contract.temporal_config.continuation_threshold == 0.08


@pytest.mark.parametrize(
    ("phase", "status", "message"),
    (
        ("validation", "passed", "not a held-out test"),
        ("test", "failed", "did not pass"),
    ),
)
def test_release_contract_rejects_unqualified_v4_policy_evidence(
    tmp_path: Path,
    phase: Literal["validation", "test"],
    status: Literal["passed", "failed"],
    message: str,
) -> None:
    evidence, checkpoint = _write_policy_test_evidence(
        tmp_path,
        phase=phase,
        status=status,
    )

    with pytest.raises(ValueError, match=message):
        validate_ball_release_contract(
            test_evidence_path=evidence,
            checkpoint_path=checkpoint,
            policy_tile_size=640,
        )


def test_release_replaces_only_ball_tracks_for_requested_video_frames(
    video_fixture: Path,
) -> None:
    outputs = iter(
        (
            (
                ImageDetection(
                    object_class=ObjectClass.BALL,
                    confidence=0.87,
                    box=BoundingBox(
                        x_min=10,
                        y_min=20,
                        x_max=15,
                        y_max=25,
                    ),
                ),
            ),
            (),
            (),
            (),
        )
    )

    result = replace_ball_track_window(
        frames=[_frame(1), _frame(2)],
        video_path=video_fixture,
        predictor=lambda image: (
            next(outputs)
            if image.shape == (64, 64, 3)
            else pytest.fail("unexpected tile shape")
        ),
        tile_size=64,
        confidence_threshold=0.37,
    )

    assert [item.object_class for item in result[0].objects] == [
        ObjectClass.PLAYER,
        ObjectClass.BALL,
    ]
    assert result[0].objects[0].track_id == 10
    assert result[0].objects[1].confidence == 0.87
    assert result[0].objects[1].image_box == BoundingBox(
        x_min=10,
        y_min=20,
        x_max=15,
        y_max=25,
    )
    assert [item.object_class for item in result[1].objects] == [
        ObjectClass.PLAYER
    ]


def test_release_uses_temporal_candidates_when_the_policy_is_frozen(
    video_fixture: Path,
) -> None:
    first = ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=0.87,
        box=BoundingBox(
            x_min=10,
            y_min=20,
            x_max=15,
            y_max=25,
        ),
    )
    continuation = ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=0.01,
        box=BoundingBox(
            x_min=12,
            y_min=20,
            x_max=17,
            y_max=25,
        ),
    )
    distractor = ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=0.95,
        box=BoundingBox(
            x_min=80,
            y_min=20,
            x_max=85,
            y_max=25,
        ),
    )
    outputs = iter(
        (
            (first,),
            (),
            (distractor, continuation),
            (),
        )
    )

    result = replace_ball_track_window(
        frames=[_frame(1), _frame(2)],
        video_path=video_fixture,
        predictor=lambda image: (
            next(outputs)
            if image.shape == (64, 64, 3)
            else pytest.fail("unexpected tile shape")
        ),
        tile_size=64,
        confidence_threshold=0.37,
        temporal_config=BallTemporalConfig(
            activation_threshold=0.37,
            continuation_threshold=0.001,
            maximum_displacement_px_per_sample=80,
            nominal_frame_step=5,
            maximum_gap_samples=1,
            continuity_weight=1,
            use_velocity=True,
        ),
    )

    balls = [
        next(
            item
            for item in frame.objects
            if item.object_class is ObjectClass.BALL
        )
        for frame in result
    ]
    assert balls[0].confidence == 0.87
    assert balls[1].confidence == 0.01
    assert balls[1].image_box == continuation.box
