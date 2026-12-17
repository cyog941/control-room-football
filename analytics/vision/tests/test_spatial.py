import pytest
from control_room_vision.contracts import (
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.spatial import compute_team_shape


def frame_with_team_points(points: list[tuple[float, float]]) -> TrackFrame:
    return TrackFrame(
        match_id="demo",
        frame_index=0,
        timestamp_s=0,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=0.9,
            calibration=0.9,
            visibility=0.8,
            usable=True,
        ),
        objects=tuple(
            TrackedObject(
                track_id=index,
                object_class=ObjectClass.PLAYER,
                team_id=0,
                confidence=0.9,
                image_x=x * 10,
                image_y=y * 10,
                pitch_x=x,
                pitch_y=y,
            )
            for index, (x, y) in enumerate(points)
        ),
    )


def test_team_shape_matches_known_rectangle() -> None:
    frame = frame_with_team_points([(10, 10), (20, 10), (20, 30), (10, 30)])

    shape = compute_team_shape(frame, team_id=0, attacking_direction=1)

    assert shape.coverage_sufficient
    assert shape.width_m == pytest.approx(20)
    assert shape.length_m == pytest.approx(10)
    assert shape.compactness_m2 == pytest.approx(200)
    assert shape.defensive_line_x == pytest.approx(10)


def test_shape_requires_four_visible_outfield_players() -> None:
    frame = frame_with_team_points([(10, 10), (20, 10), (20, 30)])

    shape = compute_team_shape(frame, team_id=0, attacking_direction=1)

    assert not shape.coverage_sufficient
    assert shape.visible_players == 3
    assert shape.width_m is None


def test_defensive_line_respects_attacking_direction() -> None:
    frame = frame_with_team_points([(10, 5), (20, 15), (30, 25), (40, 35)])

    left_goal_shape = compute_team_shape(frame, team_id=0, attacking_direction=1)
    right_goal_shape = compute_team_shape(frame, team_id=0, attacking_direction=-1)

    assert left_goal_shape.defensive_line_x == 20
    assert right_goal_shape.defensive_line_x == 30

