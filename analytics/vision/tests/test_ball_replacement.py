import pytest
from control_room_vision.ball_replacement import replace_ball_detections
from control_room_vision.contracts import (
    BoundingBox,
    FrameQuality,
    ImageDetection,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)


def _frame(frame_index: int) -> TrackFrame:
    return TrackFrame(
        match_id="match",
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=0.8,
            calibration=0.0,
            visibility=0.5,
            usable=False,
            reasons=("calibration_quality_below_threshold",),
        ),
        objects=(
            TrackedObject(
                track_id=10,
                object_class=ObjectClass.PLAYER,
                confidence=0.9,
                image_box=BoundingBox(
                    x_min=100,
                    y_min=200,
                    x_max=140,
                    y_max=280,
                ),
                image_x=120,
                image_y=280,
            ),
            TrackedObject(
                track_id=900_000,
                object_class=ObjectClass.BALL,
                confidence=0.2,
                image_box=BoundingBox(
                    x_min=300,
                    y_min=400,
                    x_max=310,
                    y_max=410,
                ),
                image_x=305,
                image_y=410,
            ),
        ),
    )


def test_ball_replacement_preserves_non_ball_tracks_and_removes_stale_balls() -> None:
    frames = [_frame(680), _frame(681)]
    replacement = ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=0.87,
        box=BoundingBox(
            x_min=844,
            y_min=645,
            x_max=863,
            y_max=663,
        ),
    )

    result = replace_ball_detections(
        frames,
        detections_by_frame={680: replacement, 681: None},
    )

    assert result[0].timestamp_s == frames[0].timestamp_s
    assert result[0].quality == frames[0].quality
    assert [item.object_class for item in result[0].objects] == [
        ObjectClass.PLAYER,
        ObjectClass.BALL,
    ]
    assert result[0].objects[0] == frames[0].objects[0]
    new_ball = result[0].objects[1]
    assert new_ball.track_id == 900_000
    assert new_ball.confidence == 0.87
    assert new_ball.image_x == 853.5
    assert new_ball.image_y == 663
    assert new_ball.pitch_x is None
    assert [item.object_class for item in result[1].objects] == [
        ObjectClass.PLAYER
    ]


def test_ball_replacement_rejects_non_ball_model_output() -> None:
    player = ImageDetection(
        object_class=ObjectClass.PLAYER,
        confidence=0.9,
        box=BoundingBox(x_min=1, y_min=1, x_max=2, y_max=2),
    )

    with pytest.raises(ValueError, match="ball detections"):
        replace_ball_detections(
            [_frame(680)],
            detections_by_frame={680: player},
        )


def test_ball_replacement_requires_an_explicit_result_for_every_frame() -> None:
    with pytest.raises(ValueError, match="missing frame results: 681"):
        replace_ball_detections(
            [_frame(680), _frame(681)],
            detections_by_frame={680: None},
        )
