from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from control_room_vision.ball_reacquisition_dataset import (
    build_ball_reacquisition_examples,
    build_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_training import (
    BallReacquisitionFoldPredictions,
    binary_classification_metrics,
    select_robust_reacquisition_threshold,
    train_ball_reacquisition_fold,
    train_final_ball_reacquisition_verifier,
)
from control_room_vision.ball_reacquisition_verifier import (
    BallReacquisitionVerifierArchitecture,
)
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


def test_binary_metrics_report_candidate_truth_decisions() -> None:
    metrics = binary_classification_metrics(
        probabilities=(0.9, 0.8, 0.4, 0.1),
        labels=(1, 0, 1, 0),
        threshold=0.5,
    )

    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.true_negatives == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5


def test_threshold_selection_requires_every_fold_to_pass() -> None:
    selected = select_robust_reacquisition_threshold(
        folds=(
            BallReacquisitionFoldPredictions(
                fold_index=0,
                held_out_sequences=("A",),
                probabilities=(0.9, 0.4),
                labels=(1, 0),
            ),
            BallReacquisitionFoldPredictions(
                fold_index=1,
                held_out_sequences=("B",),
                probabilities=(0.6, 0.2),
                labels=(1, 0),
            ),
        ),
        thresholds=(0.5, 0.7),
        minimum_precision=0.9,
        minimum_recall=0.5,
    )

    assert selected.threshold == 0.5
    assert selected.pooled.precision == 1
    assert selected.pooled.recall == 1
    assert all(score.precision == 1 for score in selected.folds)


def test_threshold_selection_rejects_pooled_success_with_weak_fold() -> None:
    strong_labels = (1,) * 10 + (0,)
    strong_probabilities = (0.9,) * 10 + (0.1,)

    with pytest.raises(
        ValueError,
        match="no threshold passes every cross-validation fold",
    ):
        select_robust_reacquisition_threshold(
            folds=(
                BallReacquisitionFoldPredictions(
                    fold_index=0,
                    held_out_sequences=("A",),
                    probabilities=strong_probabilities,
                    labels=strong_labels,
                ),
                BallReacquisitionFoldPredictions(
                    fold_index=1,
                    held_out_sequences=("B",),
                    probabilities=(0.9, 0.8),
                    labels=(1, 0),
                ),
            ),
            thresholds=(0.5,),
            minimum_precision=0.9,
            minimum_recall=0.5,
        )


def _candidate(x: float, confidence: float = 0.9) -> ImageDetection:
    return ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=confidence,
        box=BoundingBox(
            x_min=x - 4,
            y_min=36,
            x_max=x + 4,
            y_max=44,
        ),
    )


def _manifest(
    root: Path,
    *,
    sequence: str,
    tint: int,
):
    frames_root = root / sequence / "img1"
    frames_root.mkdir(parents=True)
    for source_frame_index in (1, 6, 11):
        image = np.full((96, 160, 3), tint, dtype=np.uint8)
        assert cv2.imwrite(
            str(frames_root / f"{source_frame_index:06d}.jpg"),
            image,
        )
    truth = _candidate(20).box
    far_truth = _candidate(100).box
    examples = build_ball_reacquisition_examples(
        sequence=sequence,
        candidates_by_frame={
            0: (_candidate(20),),
            5: (_candidate(100),),
            10: (_candidate(120),),
        },
        truth_by_frame={0: (truth,), 5: (far_truth,), 10: ()},
        temporal_config=BallTemporalConfig(
            activation_threshold=0.1,
            continuation_threshold=0.001,
            maximum_displacement_px_per_sample=20,
            nominal_frame_step=5,
            maximum_gap_samples=1,
            continuity_weight=1,
            use_velocity=True,
        ),
        frame_width=160,
        frame_height=96,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
    )
    return build_ball_reacquisition_manifest(
        experiment_contract_sha256="a" * 64,
        sequence=sequence,
        frames_root=str(frames_root),
        frame_width=160,
        frame_height=96,
        examples=examples,
    )


def test_fold_training_returns_only_reacquisition_validation_predictions(
    tmp_path: Path,
) -> None:
    result = train_ball_reacquisition_fold(
        training_manifests=(
            _manifest(tmp_path, sequence="train-a", tint=20),
            _manifest(tmp_path, sequence="train-b", tint=80),
        ),
        validation_manifests=(
            _manifest(tmp_path, sequence="validation", tint=140),
        ),
        architecture=BallReacquisitionVerifierArchitecture(),
        repository_root=tmp_path,
        device=torch.device("cpu"),
        seed=41,
        epochs=1,
        patience=1,
        batch_size=2,
        learning_rate=0.001,
        weight_decay=0,
        horizontal_flip_probability=0,
        brightness_jitter=0,
        contrast_jitter=0,
    )

    assert result.best_epoch == 1
    assert result.labels == (1, 0)
    assert len(result.probabilities) == 2
    assert all(0 <= value <= 1 for value in result.probabilities)


def test_final_training_uses_all_examples_for_exact_frozen_epochs(
    tmp_path: Path,
) -> None:
    manifests = (
        _manifest(tmp_path, sequence="train-a", tint=20),
        _manifest(tmp_path, sequence="train-b", tint=80),
    )

    result = train_final_ball_reacquisition_verifier(
        manifests=manifests,
        architecture=BallReacquisitionVerifierArchitecture(),
        repository_root=tmp_path,
        device=torch.device("cpu"),
        seed=41,
        epochs=2,
        batch_size=2,
        learning_rate=0.001,
        weight_decay=0,
        horizontal_flip_probability=0,
        brightness_jitter=0,
        contrast_jitter=0,
    )

    assert result.epochs_completed == 2
    assert len(result.training_losses) == 2
    assert result.training_example_count == sum(
        manifest.example_count for manifest in manifests
    )
    assert result.positive_example_count == sum(
        manifest.positive_count for manifest in manifests
    )
    assert result.negative_example_count == (
        result.training_example_count - result.positive_example_count
    )
    assert not result.model.training
