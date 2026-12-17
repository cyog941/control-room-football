import json
from pathlib import Path

import pytest
from control_room_vision.assets import sha256_file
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
from control_room_vision.spatial_ball_policy import (
    evaluate_spatial_ball_policy_candidates,
    validate_spatial_ball_policy_lineage,
    validate_spatial_calibration_evidence,
)


def _write_policy_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    training_evidence = tmp_path / "training-evidence.json"
    training_evidence.write_text(
        json.dumps(
            {
                "run_id": "ball-v3",
                "best_checkpoint_sha256": sha256_file(checkpoint),
            }
        )
    )
    contract = tmp_path / "policy-contract.json"
    contract.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "experiment_id": "ball-v5-spatial-policy",
                "maximum_detections": 37,
                "tile_size": 320,
                "model_lineage": {
                    "training_run_id": "ball-v3",
                    "training_evidence_sha256": sha256_file(training_evidence),
                    "checkpoint_sha256": sha256_file(checkpoint),
                },
                "frozen_temporal_policy": {
                    "selection_mode": "causal_constant_velocity",
                    "activation_threshold": 0.2,
                    "candidate_floor": 0.001,
                    "continuation_threshold": 0.001,
                    "maximum_displacement_px_per_sample": 160,
                    "nominal_frame_step": 5,
                    "maximum_gap_samples": 5,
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
                "validation_gate": {
                    "sequence": "SNGS-088",
                    "frame_stride": 1,
                    "maximum_center_error_px": 25,
                    "minimum_full_frame_precision": 0.8,
                    "minimum_full_frame_recall": 0.7,
                    "policy": "qualification_only_no_parameter_selection",
                },
                "release_gate": {
                    "sequence": "SNGS-089",
                    "frame_stride": 1,
                    "maximum_center_error_px": 25,
                    "minimum_full_frame_precision": 0.8,
                    "minimum_full_frame_recall": 0.7,
                    "policy": "one_shot_held_out_sequence",
                },
            }
        )
    )
    return contract, training_evidence, checkpoint


def _homographies(video_sha256: str) -> GroundHomographySequence:
    generation = HomographyGenerationProvenance(
        source_video_sha256=video_sha256,
        calibration_checkout_commit="a" * 40,
        keypoint_weights_sha256="b" * 64,
        line_weights_sha256="c" * 64,
        start_frame=0,
        sample_count=2,
        frame_stride=5,
    )
    return GroundHomographySequence(
        provider="PnLCalib external research comparator",
        coordinate_system="pitch_center_metres",
        generation=generation,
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


def test_spatial_policy_lineage_freezes_detector_tracker_and_calibration(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)

    lineage = validate_spatial_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )

    assert lineage.ball_policy.temporal_config.activation_threshold == 0.2
    assert lineage.contract.calibration_lineage.checkout_commit == "a" * 40
    assert lineage.contract.spatial_filter_policy.pitch_margin_m == 0
    assert lineage.contract.maximum_detections == 37
    assert lineage.contract.tile_size == 320
    assert lineage.ball_policy.validation_sequence == "SNGS-088"
    assert lineage.ball_policy.test_sequence == "SNGS-089"


def test_spatial_policy_lineage_verifies_frozen_development_evidence(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    development_evidence = tmp_path / "development.json"
    development_evidence.write_text('{"status":"passed"}')
    payload = json.loads(contract.read_text())
    payload["development_selection_evidence"] = {
        "path": "docs/benchmarks/development.json",
        "sha256": sha256_file(development_evidence),
    }
    contract.write_text(json.dumps(payload))

    lineage = validate_spatial_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
        development_evidence_path=development_evidence,
    )

    assert lineage.contract.development_selection_evidence is not None
    with pytest.raises(ValueError, match="development evidence is required"):
        validate_spatial_ball_policy_lineage(
            contract_path=contract,
            training_evidence_path=training_evidence,
            checkpoint_path=checkpoint,
        )


def test_spatial_calibration_evidence_verifies_source_models_and_coverage(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    lineage = validate_spatial_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )
    video = tmp_path / "match.mp4"
    video.write_bytes(b"video")

    coverage = validate_spatial_calibration_evidence(
        lineage=lineage,
        homographies=_homographies(sha256_file(video)),
        source_video_path=video,
    )

    assert coverage == 1


def test_spatial_calibration_evidence_rejects_a_different_model_weight(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    lineage = validate_spatial_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )
    video = tmp_path / "match.mp4"
    video.write_bytes(b"video")
    homographies = _homographies(sha256_file(video))
    assert homographies.generation is not None
    changed = homographies.model_copy(
        update={
            "generation": homographies.generation.model_copy(
                update={"keypoint_weights_sha256": "d" * 64}
            )
        }
    )

    with pytest.raises(ValueError, match="keypoint weights"):
        validate_spatial_calibration_evidence(
            lineage=lineage,
            homographies=changed,
            source_video_path=video,
        )


def test_spatial_policy_filters_off_pitch_distractors_before_tracking(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    lineage = validate_spatial_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )
    on_pitch_first = _candidate(10, 10, 0.9)
    on_pitch_second = _candidate(15, 10, 0.01)
    outside = _candidate(100, 100, 0.99)
    truth = {
        0: (on_pitch_first.box,),
        1: (on_pitch_second.box,),
    }

    metrics = evaluate_spatial_ball_policy_candidates(
        lineage=lineage,
        phase="validation",
        sequence="SNGS-088",
        candidates_by_frame={
            0: (outside, on_pitch_first),
            1: (outside, on_pitch_second),
        },
        truth_by_frame=truth,
        homographies=GroundHomographySequence(
            provider="PnLCalib external research comparator",
            coordinate_system="pitch_center_metres",
            projections=(
                FrameGroundHomography(
                    frame_index=0,
                    ground_homography=(
                        (1, 0, 0),
                        (0, 1, 0),
                        (0, 0, 1),
                    ),
                ),
                FrameGroundHomography(
                    frame_index=1,
                    ground_homography=(
                        (1, 0, 0),
                        (0, 1, 0),
                        (0, 0, 1),
                    ),
                ),
            ),
        ),
    )

    assert metrics.precision == 1
    assert metrics.recall == 1
