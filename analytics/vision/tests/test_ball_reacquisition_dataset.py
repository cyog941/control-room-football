from math import isclose, log
from pathlib import Path

import pytest
from control_room_vision.ball_reacquisition_dataset import (
    BallReacquisitionDevelopmentDatasetEvidence,
    BallReacquisitionManifestReference,
    build_ball_reacquisition_examples,
    build_ball_reacquisition_manifest,
    expand_ball_truth_temporally,
    read_ball_reacquisition_manifest,
    write_ball_reacquisition_manifest,
)
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


def _candidate(
    x: float,
    y: float,
    confidence: float,
    *,
    size: float = 10,
) -> ImageDetection:
    half = size / 2
    return ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=confidence,
        box=BoundingBox(
            x_min=x - half,
            y_min=y - half,
            x_max=x + half,
            y_max=y + half,
        ),
    )


def _truth(x: float, y: float) -> BoundingBox:
    return _candidate(x, y, 1).box


def _config() -> BallTemporalConfig:
    return BallTemporalConfig(
        activation_threshold=0.10,
        continuation_threshold=0.001,
        maximum_displacement_px_per_sample=80,
        nominal_frame_step=5,
        maximum_gap_samples=1,
        continuity_weight=1,
        use_velocity=True,
    )


def test_far_true_candidate_is_a_positive_reacquisition_example() -> None:
    examples = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={
            0: (_candidate(100, 100, 0.90),),
            5: (
                _candidate(500, 100, 0.80),
                _candidate(700, 100, 0.20),
            ),
        },
        truth_by_frame={
            0: (_truth(100, 100),),
            5: (_truth(500, 100),),
        },
        temporal_config=_config(),
        frame_width=1920,
        frame_height=1080,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
    )

    reacquisition = examples[1]
    assert reacquisition.source_frame_index == 6
    assert reacquisition.reacquisition_event is True
    assert reacquisition.label == 1
    assert reacquisition.ground_truth_center_error_px == 0
    assert isclose(reacquisition.features.detector_log_confidence, log(0.8))
    assert reacquisition.features.predicted_distance_ratio == 5
    assert reacquisition.features.last_distance_ratio == 5
    assert reacquisition.features.prior_velocity_ratio == 0
    assert isclose(reacquisition.features.confidence_margin, 0.6)
    assert isclose(
        reacquisition.features.normalized_image_y,
        100 / 1080,
    )


def test_on_path_candidate_is_not_marked_as_reacquisition() -> None:
    examples = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={
            0: (_candidate(100, 100, 0.90),),
            5: (_candidate(110, 100, 0.08),),
        },
        truth_by_frame={
            0: (_truth(100, 100),),
            5: (_truth(110, 100),),
        },
        temporal_config=_config(),
        frame_width=1920,
        frame_height=1080,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
    )

    assert examples[1].reacquisition_event is False
    assert examples[1].label == 1


def test_context_crop_is_square_and_clamped_to_the_source_frame() -> None:
    example = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={0: (_candidate(4, 4, 0.9, size=8),)},
        truth_by_frame={0: ()},
        temporal_config=_config(),
        frame_width=160,
        frame_height=96,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
    )[0]

    assert example.label == 0
    assert example.ground_truth_center_error_px is None
    assert example.crop.x_min == 0
    assert example.crop.y_min == 0
    assert example.crop.x_max - example.crop.x_min == 64
    assert example.crop.y_max - example.crop.y_min == 64


def test_dual_scale_example_freezes_wider_semantic_context() -> None:
    example = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={0: (_candidate(80, 48, 0.9, size=8),)},
        truth_by_frame={0: ()},
        temporal_config=_config(),
        frame_width=160,
        frame_height=96,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
        wide_minimum_context_px=128,
        wide_context_scale=12,
    )[0]

    assert example.crop.x_max - example.crop.x_min == 64
    assert example.wide_crop is not None
    assert example.wide_crop.x_min == 32
    assert example.wide_crop.x_max == 128
    assert example.wide_crop.y_min == 0
    assert example.wide_crop.y_max == 96


def test_v14_qualification_manifest_is_supported() -> None:
    manifest = build_ball_reacquisition_manifest(
        experiment_id="ball-reacquisition-verifier-v14",
        experiment_contract_sha256="a" * 64,
        sequence="SNGS-081",
        frames_root="frames",
        frame_width=1920,
        frame_height=1080,
        examples=(),
    )

    assert manifest.experiment_id == "ball-reacquisition-verifier-v14"


def test_dual_scale_context_parameters_must_be_paired() -> None:
    with pytest.raises(ValueError, match="wide crop settings"):
        build_ball_reacquisition_examples(
            sequence="SNGS-test",
            candidates_by_frame={0: (_candidate(80, 48, 0.9),)},
            truth_by_frame={0: ()},
            temporal_config=_config(),
            frame_width=160,
            frame_height=96,
            candidate_confidence_floor=0.05,
            maximum_center_error_px=25,
            minimum_context_px=64,
            context_scale=6,
            wide_minimum_context_px=128,
        )


def test_frames_without_candidates_do_not_create_examples() -> None:
    examples = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={
            0: (),
            5: (_candidate(100, 100, 0.04),),
        },
        truth_by_frame={0: (), 5: (_truth(100, 100),)},
        temporal_config=_config(),
        frame_width=1920,
        frame_height=1080,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
    )

    assert examples == ()


def test_sequence_manifest_counts_reacquisition_training_examples() -> None:
    examples = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={
            0: (_candidate(100, 100, 0.90),),
            5: (_candidate(500, 100, 0.80),),
            10: (_candidate(600, 100, 0.70),),
        },
        truth_by_frame={
            0: (_truth(100, 100),),
            5: (_truth(500, 100),),
            10: (),
        },
        temporal_config=_config(),
        frame_width=1920,
        frame_height=1080,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
    )

    manifest = build_ball_reacquisition_manifest(
        experiment_id="ball-reacquisition-verifier-v10",
        experiment_contract_sha256="a" * 64,
        sequence="SNGS-test",
        frames_root="SNGS-test/img1",
        frame_width=1920,
        frame_height=1080,
        examples=examples,
    )

    assert manifest.experiment_id == "ball-reacquisition-verifier-v10"
    assert manifest.example_count == 3
    assert manifest.positive_count == 2
    assert manifest.reacquisition_event_count == 2
    assert manifest.positive_reacquisition_event_count == 1


def test_sequence_manifest_round_trip_refuses_overwrite(
    tmp_path: Path,
) -> None:
    manifest = build_ball_reacquisition_manifest(
        experiment_contract_sha256="a" * 64,
        sequence="SNGS-test",
        frames_root="SNGS-test/img1",
        frame_width=1920,
        frame_height=1080,
        examples=(),
    )
    path = tmp_path / "manifest.json.gz"

    write_ball_reacquisition_manifest(manifest, path)

    assert read_ball_reacquisition_manifest(path) == manifest
    with pytest.raises(FileExistsError, match="already exists"):
        write_ball_reacquisition_manifest(manifest, path)


def test_development_dataset_evidence_rejects_mismatched_totals() -> None:
    reference = BallReacquisitionManifestReference(
        sequence="SNGS-test",
        manifest_path="manifest.json.gz",
        manifest_sha256="b" * 64,
        example_count=3,
        positive_count=2,
        reacquisition_event_count=2,
        positive_reacquisition_event_count=1,
    )

    with pytest.raises(ValueError, match="totals differ"):
        BallReacquisitionDevelopmentDatasetEvidence(
            contract_path="contract.json",
            contract_sha256="a" * 64,
            source_count=1,
            example_count=4,
            positive_count=2,
            reacquisition_event_count=2,
            positive_reacquisition_event_count=1,
            sources=(reference,),
        )


def test_temporal_truth_expansion_handles_one_frame_fast_ball_alignment() -> None:
    truth = {
        10: (_truth(100, 100),),
        11: (_truth(140, 100),),
    }

    expanded = expand_ball_truth_temporally(
        truth,
        frame_indices=(10, 11),
        radius_frames=1,
    )

    assert expanded[10] == (*truth[10], *truth[11])
    assert expanded[11] == (*truth[10], *truth[11])
