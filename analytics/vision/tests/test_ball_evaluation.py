import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from control_room_vision.assets import sha256_file
from control_room_vision.ball_calibration import (
    build_ball_threshold_evidence,
    validate_ball_validation_contract,
    write_ball_threshold_evidence,
)
from control_room_vision.ball_dataset import MatchSeparatedBallDatasetManifest
from control_room_vision.ball_evaluation import (
    BallFullFrameTestMetrics,
    BallTileTestMetrics,
    build_ball_test_evidence,
    evaluate_ball_test_sequence,
    validate_ball_test_contract,
    write_ball_test_evidence,
)
from control_room_vision.ball_threshold import BallThresholdMetrics
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.ball_training import (
    BallTrainingConfig,
    build_ball_training_evidence,
    write_ball_training_evidence,
)
from control_room_vision.contracts import BoundingBox, ImageDetection, ObjectClass
from control_room_vision.gamestate import GameStateAnnotation, GameStateSequence
from test_ball_training import write_results_fixture


def _write_test_contract(
    tmp_path: Path,
    *,
    temporal: bool = False,
) -> tuple[Path, Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "dataset": "SoccerNet Game State",
                "dataset_versions": {
                    "SNGS-train": "1.3",
                    "SNGS-validation": "1.3",
                    "SNGS-test": "1.3",
                },
                "tile_size": 640,
                "frame_stride": 5,
                "split_sequences": {
                    "train": ["SNGS-train"],
                    "validation": ["SNGS-validation"],
                    "test": ["SNGS-test"],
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
                        "sequence": "SNGS-test",
                        "split": "test",
                        "sample_kind": "positive",
                        "source_frame_index": 1,
                        "image_path": "images/test/frame-1-grid-0.jpg",
                        "label_path": "labels/test/frame-1-grid-0.txt",
                        "tile_box": [0, 0, 640, 640],
                        "ball_count": 1,
                    },
                    {
                        "sequence": "SNGS-test",
                        "split": "test",
                        "sample_kind": "positive",
                        "source_frame_index": 6,
                        "image_path": "images/test/frame-6-grid-0.jpg",
                        "label_path": "labels/test/frame-6-grid-0.txt",
                        "tile_box": [0, 0, 640, 640],
                        "ball_count": 1,
                    },
                ],
                "limitations": [],
            }
        )
        + "\n"
    )
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text("test: images/test\n")
    pretrained = tmp_path / "base.pt"
    pretrained.write_bytes(b"base")
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"trained")
    results = tmp_path / "results.csv"
    write_results_fixture(results)
    config = BallTrainingConfig(
        run_id="ball-v2",
        dataset_yaml=dataset,
        dataset_manifest=manifest,
        pretrained_weights=pretrained,
        output_root=tmp_path / "runs",
        epochs=2,
        batch_size=8,
        device="cpu",
    )
    training = build_ball_training_evidence(
        config=config,
        results_csv=results,
        best_checkpoint=checkpoint,
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )
    training_path = tmp_path / "training-evidence.json"
    write_ball_training_evidence(training, training_path)
    validation_contract = validate_ball_validation_contract(
        training_evidence_path=training_path,
        dataset_manifest_path=manifest,
        checkpoint_path=checkpoint,
    )
    threshold_evidence = build_ball_threshold_evidence(
        run_id="ball-v2-threshold",
        contract=validation_contract,
        frame_count=150,
        candidate_floor=0.005,
        maximum_center_error_px=25,
        selected=BallThresholdMetrics(
            threshold=0.37,
            true_positives=100,
            false_positives=10,
            false_negatives=20,
            precision=100 / 110,
            recall=100 / 120,
            f1=200 / 230,
        ),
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
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )
    threshold_path = tmp_path / "threshold-evidence.json"
    write_ball_threshold_evidence(threshold_evidence, threshold_path)
    return manifest, checkpoint, training_path, threshold_path


def test_test_contract_requires_the_recorded_checkpoint_hash(tmp_path: Path) -> None:
    manifest, checkpoint, training, threshold = _write_test_contract(tmp_path)
    checkpoint.write_bytes(b"different trained model")

    with pytest.raises(ValueError, match="checkpoint hash"):
        validate_ball_test_contract(
            training_evidence_path=training,
            threshold_evidence_path=threshold,
            threshold_evidence_sha256=sha256_file(threshold),
            dataset_manifest_path=manifest,
            checkpoint_path=checkpoint,
        )


def test_test_contract_freezes_the_validation_selected_temporal_policy(
    tmp_path: Path,
) -> None:
    manifest, checkpoint, training, threshold = _write_test_contract(
        tmp_path,
        temporal=True,
    )

    contract = validate_ball_test_contract(
        training_evidence_path=training,
        threshold_evidence_path=threshold,
        threshold_evidence_sha256=sha256_file(threshold),
        dataset_manifest_path=manifest,
        checkpoint_path=checkpoint,
    )

    assert contract.temporal_config is not None
    assert contract.temporal_config.activation_threshold == 0.37
    assert contract.temporal_config.maximum_displacement_px_per_sample == 80


def test_test_contract_requires_the_frozen_validation_threshold(
    tmp_path: Path,
) -> None:
    manifest, checkpoint, training, threshold = _write_test_contract(tmp_path)
    payload = json.loads(threshold.read_text())
    payload["selected"]["threshold"] = 0.99
    threshold.write_text(json.dumps(payload) + "\n")

    with pytest.raises(ValueError, match="threshold evidence hash"):
        validate_ball_test_contract(
            training_evidence_path=training,
            threshold_evidence_path=threshold,
            threshold_evidence_sha256="0" * 64,
            dataset_manifest_path=manifest,
            checkpoint_path=checkpoint,
        )


def test_test_contract_rejects_threshold_selected_on_the_test_sequence(
    tmp_path: Path,
) -> None:
    manifest, checkpoint, training, threshold = _write_test_contract(tmp_path)
    payload = json.loads(threshold.read_text())
    payload["validation_sequences"] = ["SNGS-test"]
    threshold.write_text(json.dumps(payload) + "\n")

    with pytest.raises(ValueError, match="validation split"):
        validate_ball_test_contract(
            training_evidence_path=training,
            threshold_evidence_path=threshold,
            threshold_evidence_sha256=sha256_file(threshold),
            dataset_manifest_path=manifest,
            checkpoint_path=checkpoint,
        )


def test_test_evidence_rejects_a_threshold_changed_after_validation(
    tmp_path: Path,
) -> None:
    manifest, checkpoint, training, threshold = _write_test_contract(tmp_path)
    contract = validate_ball_test_contract(
        training_evidence_path=training,
        threshold_evidence_path=threshold,
        threshold_evidence_sha256=sha256_file(threshold),
        dataset_manifest_path=manifest,
        checkpoint_path=checkpoint,
    )

    with pytest.raises(ValueError, match="frozen validation threshold"):
        build_ball_test_evidence(
            run_id="ball-v2-test",
            contract=contract,
            tile_metrics=BallTileTestMetrics(
                image_count=900,
                instance_count=150,
                precision_at_best_f1=0.72,
                recall_at_best_f1=0.68,
                map50=0.70,
                map50_95=0.31,
                inference_ms_per_image=14.2,
            ),
            full_frame_metrics=BallFullFrameTestMetrics(
                frame_count=150,
                ground_truth_ball_frames=120,
                threshold=0.99,
                true_positives=90,
                false_positives=12,
                false_negatives=30,
                precision=90 / 102,
                recall=0.75,
                f1=180 / 222,
            ),
            dependency_versions={"ultralytics": "8.4.104"},
            hardware="Darwin arm64",
        )


def test_full_frame_test_uses_the_frozen_threshold_without_reselection(
    tmp_path: Path,
) -> None:
    manifest_path, _, _, _ = _write_test_contract(tmp_path)
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        manifest_path.read_text()
    )
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    assert cv2.imwrite(str(frames_root / "000001.jpg"), image)
    assert cv2.imwrite(str(frames_root / "000006.jpg"), image)
    sequence = GameStateSequence(
        name="SNGS-test",
        version="1.3",
        annotations=(
            GameStateAnnotation(
                frame_index=0,
                detection_id="ball-0",
                track_id=1,
                object_class=ObjectClass.BALL,
                box=BoundingBox(
                    x_min=100,
                    y_min=100,
                    x_max=110,
                    y_max=110,
                ),
                pitch_x=52.5,
                pitch_y=34,
            ),
            GameStateAnnotation(
                frame_index=5,
                detection_id="ball-5",
                track_id=1,
                object_class=ObjectClass.BALL,
                box=BoundingBox(
                    x_min=300,
                    y_min=100,
                    x_max=310,
                    y_max=110,
                ),
                pitch_x=52.5,
                pitch_y=34,
            ),
        ),
    )
    outputs = iter(
        (
            ImageDetection(
                object_class=ObjectClass.BALL,
                confidence=0.80,
                box=BoundingBox(
                    x_min=100,
                    y_min=100,
                    x_max=110,
                    y_max=110,
                ),
            ),
            ImageDetection(
                object_class=ObjectClass.BALL,
                confidence=0.90,
                box=BoundingBox(
                    x_min=500,
                    y_min=100,
                    x_max=510,
                    y_max=110,
                ),
            ),
        )
    )

    metrics = evaluate_ball_test_sequence(
        manifest=manifest,
        sequence=sequence,
        frames_root=frames_root,
        predictor=lambda _: (next(outputs),),
        frozen_threshold=0.50,
        maximum_center_error_px=25,
    )

    assert metrics.frame_count == 2
    assert metrics.ground_truth_ball_frames == 2
    assert metrics.threshold == 0.50
    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5
    assert metrics.end_to_end_ms_per_frame > 0


def test_full_frame_test_applies_the_frozen_temporal_policy(
    tmp_path: Path,
) -> None:
    manifest_path, _, _, _ = _write_test_contract(tmp_path, temporal=True)
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        manifest_path.read_text()
    )
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    assert cv2.imwrite(str(frames_root / "000001.jpg"), image)
    assert cv2.imwrite(str(frames_root / "000006.jpg"), image)
    sequence = GameStateSequence(
        name="SNGS-test",
        version="1.3",
        annotations=(
            GameStateAnnotation(
                frame_index=0,
                detection_id="ball-0",
                track_id=1,
                object_class=ObjectClass.BALL,
                box=BoundingBox(
                    x_min=100,
                    y_min=100,
                    x_max=110,
                    y_max=110,
                ),
                pitch_x=52.5,
                pitch_y=34,
            ),
            GameStateAnnotation(
                frame_index=5,
                detection_id="ball-5",
                track_id=1,
                object_class=ObjectClass.BALL,
                box=BoundingBox(
                    x_min=110,
                    y_min=100,
                    x_max=120,
                    y_max=110,
                ),
                pitch_x=52.5,
                pitch_y=34,
            ),
        ),
    )
    outputs = iter(
        (
            (
                ImageDetection(
                    object_class=ObjectClass.BALL,
                    confidence=0.80,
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
                    confidence=0.90,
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
    temporal_config = BallTemporalConfig(
        activation_threshold=0.50,
        continuation_threshold=0.001,
        maximum_displacement_px_per_sample=80,
        nominal_frame_step=5,
        maximum_gap_samples=1,
        continuity_weight=1,
        use_velocity=True,
    )

    metrics = evaluate_ball_test_sequence(
        manifest=manifest,
        sequence=sequence,
        frames_root=frames_root,
        predictor=lambda _: next(outputs),
        frozen_threshold=0.50,
        maximum_center_error_px=25,
        temporal_config=temporal_config,
    )

    assert metrics.true_positives == 2
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 0
    assert metrics.precision == 1
    assert metrics.recall == 1


def test_test_evidence_names_only_the_held_out_sequence(tmp_path: Path) -> None:
    manifest, checkpoint, training, threshold = _write_test_contract(tmp_path)

    contract = validate_ball_test_contract(
        training_evidence_path=training,
        threshold_evidence_path=threshold,
        threshold_evidence_sha256=sha256_file(threshold),
        dataset_manifest_path=manifest,
        checkpoint_path=checkpoint,
    )
    evidence = build_ball_test_evidence(
        run_id="ball-v2-test",
        contract=contract,
        tile_metrics=BallTileTestMetrics(
            image_count=900,
            instance_count=150,
            precision_at_best_f1=0.72,
            recall_at_best_f1=0.68,
            map50=0.70,
            map50_95=0.31,
            inference_ms_per_image=14.2,
        ),
        full_frame_metrics=BallFullFrameTestMetrics(
            frame_count=150,
            ground_truth_ball_frames=120,
            threshold=0.37,
            true_positives=90,
            false_positives=12,
            false_negatives=30,
            precision=90 / 102,
            recall=0.75,
            f1=180 / 222,
        ),
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )
    output = tmp_path / "test-evidence.json"
    write_ball_test_evidence(evidence, output)

    payload = json.loads(output.read_text())
    assert payload["status"] == "passed"
    assert payload["reasons"] == []
    assert payload["test_sequences"] == ["SNGS-test"]
    assert payload["evaluation_policy"] == "one_shot_held_out_sequence"
    assert payload["training_run_id"] == "ball-v2"
    assert payload["checkpoint_sha256"] == sha256_file(checkpoint)
    assert payload["threshold_evidence_sha256"] == sha256_file(threshold)
    assert payload["tile_size"] == 640
    assert payload["maximum_center_error_px"] == 25
    assert payload["tile_metrics"]["recall_at_best_f1"] == 0.68
    assert payload["full_frame_metrics"]["threshold"] == 0.37
    assert payload["full_frame_metrics"]["recall"] == 0.75


def test_test_evidence_fails_the_integration_gate_on_low_full_frame_recall(
    tmp_path: Path,
) -> None:
    manifest, checkpoint, training, threshold = _write_test_contract(tmp_path)
    contract = validate_ball_test_contract(
        training_evidence_path=training,
        threshold_evidence_path=threshold,
        threshold_evidence_sha256=sha256_file(threshold),
        dataset_manifest_path=manifest,
        checkpoint_path=checkpoint,
    )

    evidence = build_ball_test_evidence(
        run_id="ball-v2-test",
        contract=contract,
        tile_metrics=BallTileTestMetrics(
            image_count=900,
            instance_count=150,
            precision_at_best_f1=0.80,
            recall_at_best_f1=0.80,
            map50=0.80,
            map50_95=0.40,
            inference_ms_per_image=14.2,
        ),
        full_frame_metrics=BallFullFrameTestMetrics(
            frame_count=150,
            ground_truth_ball_frames=120,
            threshold=0.37,
            true_positives=48,
            false_positives=5,
            false_negatives=72,
            precision=48 / 53,
            recall=0.40,
            f1=96 / 173,
        ),
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )

    assert evidence.status == "failed"
    assert evidence.reasons == ("full_frame_recall_below_threshold",)
