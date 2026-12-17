"""Validation-only selection of a deployable full-frame ball threshold."""

from collections.abc import Mapping
from math import hypot

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


class BallThresholdMetrics(BaseModel):
    """Frame-level ball quality at one frozen confidence threshold."""

    model_config = ConfigDict(frozen=True)

    threshold: float = Field(ge=0, le=1)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)


def _center(box: BoundingBox) -> tuple[float, float]:
    return (
        (box.x_min + box.x_max) / 2,
        (box.y_min + box.y_max) / 2,
    )


def _matches_truth(
    prediction: ImageDetection,
    truth: tuple[BoundingBox, ...],
    maximum_center_error_px: float,
) -> bool:
    prediction_x, prediction_y = _center(prediction.box)
    return any(
        hypot(
            prediction_x - truth_x,
            prediction_y - truth_y,
        )
        <= maximum_center_error_px
        for truth_x, truth_y in (_center(box) for box in truth)
    )


def evaluate_ball_threshold(
    *,
    predictions_by_frame: Mapping[int, ImageDetection | None],
    truth_by_frame: Mapping[int, tuple[BoundingBox, ...]],
    threshold: float,
    maximum_center_error_px: float,
) -> BallThresholdMetrics:
    """Measure one-prediction-per-frame precision and recall at a fixed threshold."""

    if not 0 <= threshold <= 1:
        raise ValueError("confidence threshold must be between zero and one")
    if maximum_center_error_px < 0:
        raise ValueError("maximum center error cannot be negative")

    true_positives = 0
    false_positives = 0
    false_negatives = 0
    frame_indices = set(predictions_by_frame) | set(truth_by_frame)
    for frame_index in frame_indices:
        prediction = predictions_by_frame.get(frame_index)
        if prediction is not None and prediction.object_class is not ObjectClass.BALL:
            raise ValueError("threshold inputs must contain only ball predictions")
        if prediction is not None and prediction.confidence < threshold:
            prediction = None
        truth = truth_by_frame.get(frame_index, ())
        if prediction is None:
            false_negatives += bool(truth)
            continue
        if not truth:
            false_positives += 1
            continue
        if _matches_truth(prediction, truth, maximum_center_error_px):
            true_positives += 1
        else:
            false_positives += 1
            false_negatives += 1

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = (
        true_positives / precision_denominator
        if precision_denominator
        else 0.0
    )
    recall = (
        true_positives / recall_denominator
        if recall_denominator
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return BallThresholdMetrics(
        threshold=threshold,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def select_ball_confidence_threshold(
    *,
    predictions_by_frame: Mapping[int, ImageDetection | None],
    truth_by_frame: Mapping[int, tuple[BoundingBox, ...]],
    maximum_center_error_px: float,
) -> BallThresholdMetrics:
    """Maximize validation F1, breaking ties toward precision and conservatism."""

    thresholds = {
        0.0,
        1.0,
        *(
            prediction.confidence
            for prediction in predictions_by_frame.values()
            if prediction is not None
        ),
    }
    candidates = (
        evaluate_ball_threshold(
            predictions_by_frame=predictions_by_frame,
            truth_by_frame=truth_by_frame,
            threshold=threshold,
            maximum_center_error_px=maximum_center_error_px,
        )
        for threshold in thresholds
    )
    return max(
        candidates,
        key=lambda result: (
            result.f1,
            result.precision,
            result.threshold,
        ),
    )
