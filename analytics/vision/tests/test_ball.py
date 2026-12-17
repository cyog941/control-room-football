from control_room_vision.ball import BallObservation, BallState, interpolate_ball_gaps


def test_short_ball_gap_is_interpolated_between_real_observations() -> None:
    observations = [
        BallObservation(
            frame_index=10,
            state=BallState.OBSERVED,
            confidence=0.9,
            image_x=100,
            image_y=200,
        ),
        BallObservation(frame_index=11, state=BallState.MISSING),
        BallObservation(frame_index=12, state=BallState.MISSING),
        BallObservation(
            frame_index=13,
            state=BallState.OBSERVED,
            confidence=0.8,
            image_x=130,
            image_y=230,
        ),
    ]

    result = interpolate_ball_gaps(observations, max_gap_frames=2)

    assert [item.state for item in result] == [
        BallState.OBSERVED,
        BallState.INTERPOLATED,
        BallState.INTERPOLATED,
        BallState.OBSERVED,
    ]
    assert result[1].image_x == 110
    assert result[2].image_y == 220
    assert result[1].age_frames == 1


def test_ball_gap_is_not_interpolated_across_camera_cut() -> None:
    observations = [
        BallObservation(
            frame_index=0,
            state=BallState.OBSERVED,
            confidence=0.9,
            image_x=10,
            image_y=20,
        ),
        BallObservation(frame_index=1, state=BallState.MISSING),
        BallObservation(
            frame_index=2,
            state=BallState.OBSERVED,
            confidence=0.9,
            image_x=30,
            image_y=40,
        ),
    ]

    result = interpolate_ball_gaps(
        observations,
        max_gap_frames=2,
        camera_cut_frames={1},
    )

    assert result[1].state is BallState.MISSING


def test_long_ball_gap_remains_explicitly_missing() -> None:
    observations = [
        BallObservation(
            frame_index=0,
            state=BallState.OBSERVED,
            confidence=0.9,
            image_x=10,
            image_y=20,
        ),
        *(BallObservation(frame_index=index, state=BallState.MISSING) for index in range(1, 5)),
        BallObservation(
            frame_index=5,
            state=BallState.OBSERVED,
            confidence=0.9,
            image_x=50,
            image_y=60,
        ),
    ]

    result = interpolate_ball_gaps(observations, max_gap_frames=3)

    assert all(item.state is BallState.MISSING for item in result[1:5])
