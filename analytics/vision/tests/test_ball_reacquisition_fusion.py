from math import log

import pytest
import torch
from control_room_vision.ball_reacquisition_fusion import (
    BallReacquisitionFusionFeatures,
    BallReacquisitionFusionFoldPredictions,
    BallReacquisitionFusionRow,
    build_fusion_row,
    fit_fusion_normalization,
    predict_fusion_probabilities,
    select_fusion_threshold,
    train_fusion_model,
)
from control_room_vision.contracts import BoundingBox


def _row(
    *,
    sequence: str,
    frame_index: int,
    scratch_probability: float,
    pretrained_probability: float,
    area_scale: float,
    image_y: float,
    label: int,
) -> BallReacquisitionFusionRow:
    return BallReacquisitionFusionRow(
        sequence=sequence,
        source_frame_index=frame_index,
        scratch_probability=scratch_probability,
        pretrained_probability=pretrained_probability,
        features=BallReacquisitionFusionFeatures(
            scratch_logit=scratch_probability,
            pretrained_logit=pretrained_probability,
            log_normalized_candidate_area=area_scale,
            normalized_image_y=image_y,
            perspective_interaction=area_scale * image_y,
            absolute_log_aspect_ratio=0,
        ),
        label=label,
    )


def _training_rows() -> tuple[BallReacquisitionFusionRow, ...]:
    return (
        _row(
            sequence="A",
            frame_index=1,
            scratch_probability=0.05,
            pretrained_probability=0.05,
            area_scale=-10,
            image_y=0.2,
            label=0,
        ),
        _row(
            sequence="A",
            frame_index=2,
            scratch_probability=0.10,
            pretrained_probability=0.20,
            area_scale=-9,
            image_y=0.4,
            label=0,
        ),
        _row(
            sequence="B",
            frame_index=1,
            scratch_probability=0.80,
            pretrained_probability=0.75,
            area_scale=-8,
            image_y=0.6,
            label=1,
        ),
        _row(
            sequence="B",
            frame_index=2,
            scratch_probability=0.95,
            pretrained_probability=0.90,
            area_scale=-7,
            image_y=0.8,
            label=1,
        ),
    )


def test_fusion_features_are_exact_and_perspective_aware() -> None:
    row = build_fusion_row(
        sequence="SNGS-test",
        source_frame_index=12,
        scratch_probability=0.8,
        pretrained_probability=0.2,
        candidate_box=BoundingBox(
            x_min=10,
            y_min=40,
            x_max=30,
            y_max=50,
        ),
        frame_width=100,
        frame_height=100,
        label=1,
    )

    assert row.features.scratch_logit == pytest.approx(log(4))
    assert row.features.pretrained_logit == pytest.approx(log(0.25))
    assert row.features.log_normalized_candidate_area == pytest.approx(
        log(0.02)
    )
    assert row.features.normalized_image_y == pytest.approx(0.45)
    assert row.features.perspective_interaction == pytest.approx(
        log(0.02) * 0.45
    )
    assert row.features.absolute_log_aspect_ratio == pytest.approx(log(2))


def test_probability_clipping_is_finite() -> None:
    low = build_fusion_row(
        sequence="A",
        source_frame_index=1,
        scratch_probability=0,
        pretrained_probability=1,
        candidate_box=BoundingBox(
            x_min=0,
            y_min=0,
            x_max=1,
            y_max=1,
        ),
        frame_width=10,
        frame_height=10,
        label=0,
    )

    assert low.features.scratch_logit == pytest.approx(
        log(0.0001 / 0.9999)
    )
    assert low.features.pretrained_logit == pytest.approx(
        log(0.9999 / 0.0001)
    )


def test_normalization_uses_only_supplied_training_rows() -> None:
    training = _training_rows()[:2]
    normalization = fit_fusion_normalization(training)
    held_out = _training_rows()[2]

    assert normalization.mean[0] == pytest.approx(0.075)
    assert normalization.normalize(
        held_out.features.as_tuple()
    )[0] != pytest.approx(0)


def test_training_is_deterministic_and_predicts_probabilities() -> None:
    rows = _training_rows()
    first = train_fusion_model(rows=rows, seed=41)
    second = train_fusion_model(rows=rows, seed=41)

    assert torch.equal(
        first.model.linear.weight,
        second.model.linear.weight,
    )
    assert torch.equal(first.model.linear.bias, second.model.linear.bias)
    probabilities = predict_fusion_probabilities(
        trained=first,
        rows=rows,
    )
    assert len(probabilities) == len(rows)
    assert all(0 <= value <= 1 for value in probabilities)
    assert probabilities[0] < probabilities[-1]


def test_training_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="both classes"):
        train_fusion_model(rows=_training_rows()[:2], seed=41)


def test_threshold_selection_requires_every_fold_to_pass() -> None:
    folds = (
        BallReacquisitionFusionFoldPredictions(
            fold_index=0,
            held_out_sequences=("A",),
            training_sequences=("B",),
            probabilities=(0.9, 0.1),
            labels=(1, 0),
        ),
        BallReacquisitionFusionFoldPredictions(
            fold_index=1,
            held_out_sequences=("B",),
            training_sequences=("A",),
            probabilities=(0.4, 0.3),
            labels=(1, 0),
        ),
    )

    with pytest.raises(ValueError, match="no fusion threshold"):
        select_fusion_threshold(
            folds=folds,
            thresholds=(0.5,),
            minimum_precision=0.9,
            minimum_recall=0.65,
        )


def test_threshold_selection_prefers_highest_threshold_after_ties() -> None:
    folds = (
        BallReacquisitionFusionFoldPredictions(
            fold_index=0,
            held_out_sequences=("A",),
            training_sequences=("B",),
            probabilities=(0.9, 0.1),
            labels=(1, 0),
        ),
        BallReacquisitionFusionFoldPredictions(
            fold_index=1,
            held_out_sequences=("B",),
            training_sequences=("A",),
            probabilities=(0.8, 0.2),
            labels=(1, 0),
        ),
    )

    selected = select_fusion_threshold(
        folds=folds,
        thresholds=(0.3, 0.5),
        minimum_precision=0.9,
        minimum_recall=0.65,
    )

    assert selected.threshold == 0.5
    assert selected.pooled.precision == 1
    assert selected.pooled.recall == 1


def test_fold_rejects_sequence_leakage() -> None:
    with pytest.raises(ValueError, match="sequence leakage"):
        BallReacquisitionFusionFoldPredictions(
            fold_index=0,
            held_out_sequences=("A",),
            training_sequences=("A", "B"),
            probabilities=(0.9,),
            labels=(1,),
        )
