from control_room_vision.ball_threshold import (
    evaluate_ball_threshold,
    select_ball_confidence_threshold,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


def _box(x: float) -> BoundingBox:
    return BoundingBox(
        x_min=x,
        y_min=100,
        x_max=x + 10,
        y_max=110,
    )


def _prediction(confidence: float, x: float) -> ImageDetection:
    return ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=confidence,
        box=_box(x),
    )


def test_threshold_selection_maximizes_validation_frame_f1() -> None:
    truth = {
        0: (_box(100),),
        1: (),
        2: (_box(300),),
    }
    predictions = {
        0: _prediction(0.90, 100),
        1: _prediction(0.40, 500),
        2: _prediction(0.35, 300),
    }

    selected = select_ball_confidence_threshold(
        predictions_by_frame=predictions,
        truth_by_frame=truth,
        maximum_center_error_px=25,
    )

    assert selected.threshold == 0.35
    assert selected.true_positives == 2
    assert selected.false_positives == 1
    assert selected.false_negatives == 0
    assert selected.precision == 2 / 3
    assert selected.recall == 1.0
    assert selected.f1 == 0.8


def test_threshold_evaluation_counts_a_wrong_location_as_fp_and_fn() -> None:
    result = evaluate_ball_threshold(
        predictions_by_frame={0: _prediction(0.8, 500)},
        truth_by_frame={0: (_box(100),)},
        threshold=0.5,
        maximum_center_error_px=25,
    )

    assert result.true_positives == 0
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert result.precision == 0
    assert result.recall == 0
    assert result.f1 == 0


def test_threshold_selection_prefers_higher_precision_on_an_f1_tie() -> None:
    truth = {
        0: (_box(100),),
        1: (_box(200),),
        2: (_box(300),),
        3: (),
        4: (),
        5: (),
    }
    predictions = {
        0: _prediction(0.90, 100),
        1: _prediction(0.40, 200),
        3: _prediction(0.40, 500),
        4: _prediction(0.40, 500),
        5: _prediction(0.40, 500),
    }

    selected = select_ball_confidence_threshold(
        predictions_by_frame=predictions,
        truth_by_frame=truth,
        maximum_center_error_px=25,
    )

    assert selected.threshold == 0.90
    assert selected.precision == 1.0
    assert selected.recall == 1 / 3
