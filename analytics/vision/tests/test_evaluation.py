from control_room_vision.annotations import GroundTruthDetection
from control_room_vision.contracts import BoundingBox, ImageDetection, ObjectClass
from control_room_vision.evaluation import evaluate_detections, intersection_over_union


def box(x_min: float, y_min: float, x_max: float, y_max: float) -> BoundingBox:
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def test_intersection_over_union_is_exact_for_partial_overlap() -> None:
    assert intersection_over_union(box(0, 0, 10, 10), box(5, 0, 15, 10)) == 1 / 3


def test_detection_metrics_match_by_frame_class_and_iou() -> None:
    ground_truth = [
        GroundTruthDetection(
            frame_index=1,
            detection_id="p1",
            object_class=ObjectClass.PLAYER,
            box=box(0, 0, 10, 10),
        ),
        GroundTruthDetection(
            frame_index=1,
            detection_id="b1",
            object_class=ObjectClass.BALL,
            box=box(20, 20, 24, 24),
        ),
    ]
    predictions = {
        1: (
            ImageDetection(
                object_class=ObjectClass.PLAYER,
                confidence=0.9,
                box=box(1, 1, 11, 11),
            ),
            ImageDetection(
                object_class=ObjectClass.PLAYER,
                confidence=0.7,
                box=box(50, 50, 60, 60),
            ),
        )
    }

    result = evaluate_detections(ground_truth, predictions, iou_threshold=0.5)

    assert result.overall.true_positives == 1
    assert result.overall.false_positives == 1
    assert result.overall.false_negatives == 1
    assert result.by_class["player"].precision == 0.5
    assert result.by_class["ball"].recall == 0.0
