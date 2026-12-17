import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from control_room_vision.assets import sha256_file
from control_room_vision.ball_calibration import (
    ball_truth_by_frame,
    build_ball_threshold_evidence,
    calibrate_ball_threshold,
    calibrate_temporal_ball_threshold,
    infer_ball_source_frames,
    validate_ball_validation_contract,
    validation_source_frame_indices,
    write_ball_threshold_evidence,
)
from control_room_vision.ball_dataset import MatchSeparatedBallDatasetManifest
from control_room_vision.ball_threshold import BallThresholdMetrics
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.ball_training import (
    BallTrainingEvidence,
    BallValidationMetrics,
    write_ball_training_evidence,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)
from control_room_vision.gamestate import (
    GameStateAnnotation,
    GameStateSequence,
)


def _write_validation_contract(
    tmp_path: Path,
    *,
    validation_sequences: tuple[str, ...] = ("SNGS-validation",),
    test_sequences: tuple[str, ...] = ("SNGS-test",),
) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "dataset": "SoccerNet Game State",
                "dataset_versions": {
                    "SNGS-train": "1.3",
                    **{sequence: "1.3" for sequence in validation_sequences},
                    **{sequence: "1.3" for sequence in test_sequences},
                },
                "tile_size": 640,
                "frame_stride": 5,
                "split_sequences": {
                    "train": ["SNGS-train"],
                    "validation": list(validation_sequences),
                    "test": list(test_sequences),
                },
                "split_frame_counts": {
                    "train": 150,
                    "validation": 150,
                    "test": 150,
                },
                "split_sample_counts": {
                    "train": 900,
                    "validation": 900,
                    "test": 900,
                },
                "entries": [
                    {
                        "sequence": "SNGS-validation",
                        "split": "validation",
                        "sample_kind": "positive",
                        "source_frame_index": 1,
                        "image_path": "images/validation/frame-1-grid-0.jpg",
                        "label_path": "labels/validation/frame-1-grid-0.txt",
                        "tile_box": [0, 0, 640, 640],
                        "ball_count": 1,
                    },
                    {
                        "sequence": "SNGS-validation",
                        "split": "validation",
                        "sample_kind": "negative",
                        "source_frame_index": 1,
                        "image_path": "images/validation/frame-1-grid-1.jpg",
                        "label_path": "labels/validation/frame-1-grid-1.txt",
                        "tile_box": [640, 0, 640, 640],
                        "ball_count": 0,
                    },
                    {
                        "sequence": "SNGS-validation",
                        "split": "validation",
                        "sample_kind": "positive",
                        "source_frame_index": 6,
                        "image_path": "images/validation/frame-6-grid-0.jpg",
                        "label_path": "labels/validation/frame-6-grid-0.txt",
                        "tile_box": [0, 0, 640, 640],
                        "ball_count": 1,
                    },
                ],
                "limitations": [],
            }
        )
        + "\n"
    )
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"trained")
    training = BallTrainingEvidence(
        run_id="ball-v2",
        architecture="yolo26n-p2.yaml",
        dataset_manifest_path=str(manifest),
        dataset_manifest_sha256=sha256_file(manifest),
        pretrained_weights_path=str(tmp_path / "base.pt"),
        pretrained_weights_sha256="0" * 64,
        best_checkpoint_path=str(checkpoint),
        best_checkpoint_sha256=sha256_file(checkpoint),
        training_arguments={"split": "val"},
        selected_validation=BallValidationMetrics(
            epoch=4,
            precision=0.8,
            recall=0.7,
            map50=0.75,
            map50_95=0.32,
        ),
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )
    training_path = tmp_path / "training-evidence.json"
    write_ball_training_evidence(training, training_path)
    return manifest, checkpoint, training_path


def _annotation(
    *,
    frame_index: int,
    object_class: ObjectClass,
    x: float,
) -> GameStateAnnotation:
    return GameStateAnnotation(
        frame_index=frame_index,
        detection_id=f"{frame_index}-{object_class}",
        track_id=1,
        object_class=object_class,
        box=BoundingBox(
            x_min=x,
            y_min=100,
            x_max=x + 10,
            y_max=110,
        ),
        pitch_x=52.5,
        pitch_y=34,
    )


def test_validation_contract_rejects_a_sequence_shared_with_test(
    tmp_path: Path,
) -> None:
    manifest, checkpoint, training = _write_validation_contract(
        tmp_path,
        validation_sequences=("SNGS-shared",),
        test_sequences=("SNGS-shared",),
    )

    with pytest.raises(ValueError, match="leaks sequences"):
        validate_ball_validation_contract(
            training_evidence_path=training,
            dataset_manifest_path=manifest,
            checkpoint_path=checkpoint,
        )


def test_ball_truth_uses_only_requested_validation_frames() -> None:
    sequence = GameStateSequence(
        name="SNGS-validation",
        version="1.3",
        annotations=(
            _annotation(frame_index=0, object_class=ObjectClass.BALL, x=100),
            _annotation(frame_index=0, object_class=ObjectClass.PLAYER, x=200),
            _annotation(frame_index=5, object_class=ObjectClass.BALL, x=300),
            _annotation(frame_index=6, object_class=ObjectClass.BALL, x=400),
        ),
    )

    truth = ball_truth_by_frame(sequence, frame_indices=(0, 5))

    assert truth == {
        0: (
            BoundingBox(
                x_min=100,
                y_min=100,
                x_max=110,
                y_max=110,
            ),
        ),
        5: (
            BoundingBox(
                x_min=300,
                y_min=100,
                x_max=310,
                y_max=110,
            ),
        ),
    }


def test_validation_frame_indices_are_deduplicated_and_keep_source_numbering(
    tmp_path: Path,
) -> None:
    manifest_path, _, _ = _write_validation_contract(tmp_path)
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        manifest_path.read_text()
    )

    result = validation_source_frame_indices(
        manifest,
        sequence="SNGS-validation",
    )

    assert result == (1, 6)
    with pytest.raises(ValueError, match="not a validation sequence"):
        validation_source_frame_indices(manifest, sequence="SNGS-test")


def test_source_frame_inference_reads_only_requested_images_and_uses_zero_based_keys(
    tmp_path: Path,
) -> None:
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    assert cv2.imwrite(str(frames_root / "000001.jpg"), image)
    assert cv2.imwrite(str(frames_root / "000006.jpg"), image)
    calls = 0

    def predictor(frame: np.ndarray) -> tuple[ImageDetection, ...]:
        nonlocal calls
        calls += 1
        return (
            ImageDetection(
                object_class=ObjectClass.BALL,
                confidence=0.42,
                box=BoundingBox(
                    x_min=100,
                    y_min=200,
                    x_max=110,
                    y_max=210,
                ),
            ),
        )

    predictions = infer_ball_source_frames(
        frames_root=frames_root,
        source_frame_indices=(1, 6),
        predictor=predictor,
        tile_size=640,
        confidence_threshold=0.005,
    )

    assert calls == 2
    assert tuple(predictions) == (0, 5)
    assert predictions[0] is not None
    assert predictions[0].confidence == 0.42


def test_full_frame_calibration_selects_threshold_on_validation_only(
    tmp_path: Path,
) -> None:
    manifest_path, _, _ = _write_validation_contract(tmp_path)
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        manifest_path.read_text()
    )
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    assert cv2.imwrite(str(frames_root / "000001.jpg"), image)
    assert cv2.imwrite(str(frames_root / "000006.jpg"), image)
    sequence = GameStateSequence(
        name="SNGS-validation",
        version="1.3",
        annotations=(
            _annotation(frame_index=0, object_class=ObjectClass.BALL, x=100),
            _annotation(frame_index=5, object_class=ObjectClass.BALL, x=300),
        ),
    )
    outputs = iter(
        (
            ImageDetection(
                object_class=ObjectClass.BALL,
                confidence=0.90,
                box=BoundingBox(
                    x_min=100,
                    y_min=100,
                    x_max=110,
                    y_max=110,
                ),
            ),
            ImageDetection(
                object_class=ObjectClass.BALL,
                confidence=0.40,
                box=BoundingBox(
                    x_min=500,
                    y_min=100,
                    x_max=510,
                    y_max=110,
                ),
            ),
        )
    )

    selected = calibrate_ball_threshold(
        manifest=manifest,
        sequence=sequence,
        frames_root=frames_root,
        predictor=lambda _: (next(outputs),),
        candidate_floor=0.005,
        maximum_center_error_px=25,
    )

    assert selected.threshold == 0.90
    assert selected.true_positives == 1
    assert selected.false_positives == 0
    assert selected.false_negatives == 1


def test_threshold_evidence_names_only_validation_and_freezes_hashes(
    tmp_path: Path,
) -> None:
    manifest, checkpoint, training = _write_validation_contract(tmp_path)
    contract = validate_ball_validation_contract(
        training_evidence_path=training,
        dataset_manifest_path=manifest,
        checkpoint_path=checkpoint,
    )
    selected = BallThresholdMetrics(
        threshold=0.37,
        true_positives=100,
        false_positives=10,
        false_negatives=20,
        precision=100 / 110,
        recall=100 / 120,
        f1=200 / 230,
    )

    evidence = build_ball_threshold_evidence(
        run_id="ball-v2-threshold",
        contract=contract,
        frame_count=150,
        candidate_floor=0.005,
        maximum_center_error_px=25,
        selected=selected,
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )
    output = tmp_path / "threshold-evidence.json"
    write_ball_threshold_evidence(evidence, output)

    payload = json.loads(output.read_text())
    assert payload["selection_policy"] == "validation_full_frame_f1"
    assert payload["validation_sequences"] == ["SNGS-validation"]
    assert "test_sequences" not in payload
    assert payload["dataset_manifest_sha256"] == sha256_file(manifest)
    assert payload["checkpoint_sha256"] == sha256_file(checkpoint)
    assert payload["tile_size"] == 640
    assert payload["selected"]["threshold"] == 0.37


def test_temporal_calibration_freezes_activation_after_reranking_candidates(
    tmp_path: Path,
) -> None:
    manifest_path, _, _ = _write_validation_contract(tmp_path)
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        manifest_path.read_text()
    )
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    for source_frame_index in (1, 6):
        assert cv2.imwrite(
            str(frames_root / f"{source_frame_index:06d}.jpg"),
            image,
        )
    sequence = GameStateSequence(
        name="SNGS-validation",
        version="1.3",
        annotations=(
            _annotation(frame_index=0, object_class=ObjectClass.BALL, x=100),
            _annotation(frame_index=5, object_class=ObjectClass.BALL, x=110),
        ),
    )
    outputs = iter(
        (
            (
                ImageDetection(
                    object_class=ObjectClass.BALL,
                    confidence=0.90,
                    box=BoundingBox(
                        x_min=100,
                        y_min=100,
                        x_max=110,
                        y_max=110,
                    ),
                ),
            ),
            (
                ImageDetection(
                    object_class=ObjectClass.BALL,
                    confidence=0.95,
                    box=BoundingBox(
                        x_min=500,
                        y_min=100,
                        x_max=510,
                        y_max=110,
                    ),
                ),
                ImageDetection(
                    object_class=ObjectClass.BALL,
                    confidence=0.01,
                    box=BoundingBox(
                        x_min=110,
                        y_min=100,
                        x_max=120,
                        y_max=110,
                    ),
                ),
            ),
        )
    )
    template = BallTemporalConfig(
        activation_threshold=0,
        continuation_threshold=0.001,
        maximum_displacement_px_per_sample=80,
        nominal_frame_step=5,
        maximum_gap_samples=1,
        continuity_weight=1,
        use_velocity=True,
    )

    selected, config = calibrate_temporal_ball_threshold(
        manifest=manifest,
        sequence=sequence,
        frames_root=frames_root,
        predictor=lambda _: next(outputs),
        candidate_floor=0.001,
        maximum_center_error_px=25,
        temporal_template=template,
    )

    assert selected.threshold == 0.90
    assert selected.true_positives == 2
    assert selected.false_positives == 0
    assert selected.false_negatives == 0
    assert config.activation_threshold == selected.threshold


def test_threshold_evidence_freezes_the_temporal_policy(
    tmp_path: Path,
) -> None:
    manifest, checkpoint, training = _write_validation_contract(tmp_path)
    contract = validate_ball_validation_contract(
        training_evidence_path=training,
        dataset_manifest_path=manifest,
        checkpoint_path=checkpoint,
    )
    selected = BallThresholdMetrics(
        threshold=0.37,
        true_positives=100,
        false_positives=10,
        false_negatives=20,
        precision=100 / 110,
        recall=100 / 120,
        f1=200 / 230,
    )
    temporal_config = BallTemporalConfig(
        activation_threshold=0.37,
        continuation_threshold=0.001,
        maximum_displacement_px_per_sample=80,
        nominal_frame_step=5,
        maximum_gap_samples=1,
        continuity_weight=1,
        use_velocity=True,
    )

    evidence = build_ball_threshold_evidence(
        run_id="ball-v3-threshold",
        contract=contract,
        frame_count=150,
        candidate_floor=0.001,
        maximum_center_error_px=25,
        selected=selected,
        temporal_config=temporal_config,
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )

    assert evidence.schema_version == "2.0"
    assert (
        evidence.selection_policy
        == "validation_independent_activation_then_temporal_evaluation"
    )
    assert evidence.temporal_config == temporal_config
