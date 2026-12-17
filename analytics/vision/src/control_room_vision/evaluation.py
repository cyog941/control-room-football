"""Reproducible object-detection metrics for frozen labelled frames."""

from collections import defaultdict

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.annotations import GroundTruthDetection
from control_room_vision.contracts import BoundingBox, ImageDetection, ObjectClass


class DetectionMetrics(BaseModel):
    """Counts and derived metrics at one IoU threshold."""

    model_config = ConfigDict(frozen=True)

    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)


class DetectionEvaluation(BaseModel):
    """Overall and per-class results for one labelled sample."""

    model_config = ConfigDict(frozen=True)

    iou_threshold: float = Field(gt=0, le=1)
    labelled_frames: int = Field(ge=0)
    overall: DetectionMetrics
    by_class: dict[str, DetectionMetrics]


def intersection_over_union(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(0.0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min))
    intersection_height = max(
        0.0,
        min(left.y_max, right.y_max) - max(left.y_min, right.y_min),
    )
    intersection = intersection_width * intersection_height
    left_area = (left.x_max - left.x_min) * (left.y_max - left.y_min)
    right_area = (right.x_max - right.x_min) * (right.y_max - right.y_min)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _metrics(true_positives: int, false_positives: int, false_negatives: int) -> DetectionMetrics:
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / recall_denominator if recall_denominator else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return DetectionMetrics(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def evaluate_detections(
    ground_truth: list[GroundTruthDetection],
    predictions: dict[int, tuple[ImageDetection, ...]],
    *,
    iou_threshold: float = 0.5,
) -> DetectionEvaluation:
    """Greedily confidence-match predictions within each labelled frame and class."""

    labels_by_key: dict[tuple[int, ObjectClass], list[GroundTruthDetection]] = defaultdict(list)
    for annotation in ground_truth:
        labels_by_key[(annotation.frame_index, annotation.object_class)].append(annotation)
    labelled_frames = {annotation.frame_index for annotation in ground_truth}
    classes = {annotation.object_class for annotation in ground_truth}
    for frame_index, detections in predictions.items():
        if frame_index in labelled_frames:
            classes.update(detection.object_class for detection in detections)

    counts: dict[ObjectClass, list[int]] = {
        object_class: [0, 0, 0] for object_class in classes
    }
    for frame_index in labelled_frames:
        frame_predictions = predictions.get(frame_index, ())
        for object_class in classes:
            labels = labels_by_key.get((frame_index, object_class), [])
            predicted = sorted(
                (
                    detection
                    for detection in frame_predictions
                    if detection.object_class is object_class
                ),
                key=lambda detection: detection.confidence,
                reverse=True,
            )
            unmatched = set(range(len(labels)))
            for prediction in predicted:
                candidates = [
                    (intersection_over_union(prediction.box, labels[index].box), index)
                    for index in unmatched
                ]
                best_iou, best_index = max(candidates, default=(0.0, -1))
                if best_iou >= iou_threshold:
                    counts[object_class][0] += 1
                    unmatched.remove(best_index)
                else:
                    counts[object_class][1] += 1
            counts[object_class][2] += len(unmatched)

    by_class = {
        object_class.value: _metrics(*class_counts)
        for object_class, class_counts in sorted(counts.items(), key=lambda item: item[0].value)
    }
    totals = [sum(class_counts[index] for class_counts in counts.values()) for index in range(3)]
    return DetectionEvaluation(
        iou_threshold=iou_threshold,
        labelled_frames=len(labelled_frames),
        overall=_metrics(*totals),
        by_class=by_class,
    )
