from control_room_vision.ball_spatial_filter import (
    filter_ball_candidates_to_pitch,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
)


def _candidate(x: float, y: float) -> ImageDetection:
    return ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=0.5,
        box=BoundingBox(
            x_min=x - 2,
            y_min=y - 2,
            x_max=x + 2,
            y_max=y + 2,
        ),
    )


def _identity_projection(frame_index: int) -> FrameGroundHomography:
    return FrameGroundHomography(
        frame_index=frame_index,
        ground_homography=(
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
        ),
    )


def _sequence(*frame_indices: int) -> GroundHomographySequence:
    return GroundHomographySequence(
        provider="test",
        coordinate_system="pitch_center_metres",
        projections=tuple(
            _identity_projection(frame_index)
            for frame_index in frame_indices
        ),
    )


def test_spatial_filter_keeps_on_pitch_candidates_and_rejects_stands() -> None:
    on_pitch = _candidate(10, 10)
    outside = _candidate(100, 100)

    filtered = filter_ball_candidates_to_pitch(
        {10: (on_pitch, outside)},
        _sequence(10),
        pitch_margin_m=0,
    )

    assert filtered == {10: (on_pitch,)}


def test_spatial_filter_uses_only_a_recent_prior_camera_map() -> None:
    outside = _candidate(100, 100)

    filtered = filter_ball_candidates_to_pitch(
        {
            10: (outside,),
            11: (outside,),
            13: (outside,),
        },
        _sequence(10),
        pitch_margin_m=0,
        maximum_homography_age_frames=2,
    )

    assert filtered == {
        10: (),
        11: (),
        13: (outside,),
    }


def test_spatial_filter_fails_open_without_a_usable_camera_map() -> None:
    candidate = _candidate(100, 100)

    filtered = filter_ball_candidates_to_pitch(
        {10: (candidate,)},
        _sequence(),
        pitch_margin_m=0,
    )

    assert filtered == {10: (candidate,)}
