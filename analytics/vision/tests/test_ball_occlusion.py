from collections.abc import Iterable

import pytest
from control_room_vision.ball_occlusion import (
    BallOcclusionConfig,
    recover_ball_occlusions,
)
from control_room_vision.contracts import (
    BallEvidenceSource,
    BoundingBox,
    CalibrationSource,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
)
from pydantic import ValidationError


def observed_ball(
    pitch_x: float,
    pitch_y: float = 30,
    *,
    track_id: int = 900_000,
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        object_class=ObjectClass.BALL,
        confidence=0.2,
        image_box=BoundingBox(
            x_min=pitch_x - 1,
            y_min=pitch_y - 2,
            x_max=pitch_x + 1,
            y_max=pitch_y,
        ),
        image_x=pitch_x,
        image_y=pitch_y,
        raw_pitch_x=pitch_x,
        raw_pitch_y=pitch_y,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
    )


def forecast_ball(
    pitch_x: float,
    *,
    frame_age: int = 1,
) -> TrackedObject:
    return observed_ball(pitch_x).model_copy(
        update={
            "evidence_source": BallEvidenceSource.FORECAST,
            "evidence_age_frames": frame_age,
            "evidence_reliability": 0.65**frame_age,
        }
    )


def frame(
    frame_index: int,
    *,
    ball: TrackedObject | None = None,
    timestamp_s: float | None = None,
    usable: bool = True,
) -> TrackFrame:
    return TrackFrame(
        match_id="occlusion-test",
        frame_index=frame_index,
        timestamp_s=frame_index / 25 if timestamp_s is None else timestamp_s,
        source_width=200,
        source_height=100,
        quality=FrameQuality(
            perception=0.9,
            calibration=0.9 if usable else 0,
            calibration_source=(
                CalibrationSource.EXTERNAL_HOMOGRAPHY
                if usable
                else CalibrationSource.NONE
            ),
            visibility=0.8,
            usable=usable,
            reasons=() if usable else ("calibration_unusable",),
        ),
        objects=() if ball is None else (ball,),
    )


def homographies(
    frame_indices: Iterable[int],
) -> GroundHomographySequence:
    return GroundHomographySequence(
        provider="test",
        coordinate_system="pitch_center_metres",
        projections=tuple(
            FrameGroundHomography(
                frame_index=frame_index,
                ground_homography=(
                    (1, 0, 52.5),
                    (0, 1, 34),
                    (0, 0, 1),
                ),
            )
            for frame_index in frame_indices
        ),
    )


def published_ball(track_frame: TrackFrame) -> TrackedObject | None:
    balls = [
        item
        for item in track_frame.objects
        if item.object_class is ObjectClass.BALL
    ]
    return max(balls, key=lambda item: item.confidence, default=None)


def evidence(
    frames: list[TrackFrame],
) -> list[tuple[str, int, float] | None]:
    values: list[tuple[str, int, float] | None] = []
    for track_frame in frames:
        ball = published_ball(track_frame)
        if ball is None or ball.pitch_x is None:
            values.append(None)
            continue
        values.append(
            (
                ball.evidence_source.value,
                ball.evidence_age_frames,
                ball.pitch_x,
            )
        )
    return values


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"maximum_speed_mps": 46.0}, "maximum speed must remain 45 m/s"),
        ({"reliability_decay": 0.7}, "reliability decay must remain 0.65"),
    ],
)
def test_recovery_config_rejects_changes_to_frozen_float_policy(
    overrides: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        BallOcclusionConfig.model_validate(overrides)


def test_recovery_forecasts_two_frames_without_learning_from_forecasts() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50)),
            frame(1, ball=observed_ball(51)),
            frame(2),
            frame(3),
            frame(4),
        ],
        homographies=homographies(range(5)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    assert evidence(recovered) == [
        ("observed", 0, 50),
        ("observed", 0, 51),
        ("forecast", 1, 52),
        ("forecast", 2, 53),
        None,
    ]
    first_forecast = published_ball(recovered[2])
    second_forecast = published_ball(recovered[3])
    assert first_forecast is not None
    assert second_forecast is not None
    assert first_forecast.evidence_reliability == 0.65
    assert second_forecast.evidence_reliability == 0.65**2
    assert first_forecast.confidence == 0.2
    assert first_forecast.image_box == BoundingBox(
        x_min=51,
        y_min=28,
        x_max=53,
        y_max=30,
    )


def test_direct_observation_takes_precedence_over_a_possible_forecast() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50)),
            frame(1, ball=observed_ball(51)),
            frame(2, ball=observed_ball(54)),
        ],
        homographies=homographies(range(3)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    ball = published_ball(recovered[2])
    assert ball is not None
    assert ball.evidence_source is BallEvidenceSource.OBSERVED
    assert ball.pitch_x == 54


def test_camera_cut_resets_observation_history() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50)),
            frame(1, ball=observed_ball(51)),
            frame(2),
        ],
        homographies=homographies(range(3)),
        camera_cut_frames={2},
        config=BallOcclusionConfig(),
    )

    assert published_ball(recovered[2]) is None


def test_unusable_frame_resets_observation_history() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50)),
            frame(1, ball=observed_ball(51)),
            frame(2, usable=False),
            frame(3),
        ],
        homographies=homographies(range(4)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    assert published_ball(recovered[2]) is None
    assert published_ball(recovered[3]) is None


def test_missing_current_projection_resets_observation_history() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50)),
            frame(1, ball=observed_ball(51)),
            frame(6),
            frame(7),
        ],
        homographies=homographies((0, 1)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    assert published_ball(recovered[2]) is None
    assert published_ball(recovered[3]) is None


def test_implausible_speed_does_not_publish_a_forecast() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50)),
            frame(1, ball=observed_ball(52)),
            frame(2),
        ],
        homographies=homographies(range(3)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    assert published_ball(recovered[2]) is None


def test_forecast_outside_pitch_is_withheld() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(103)),
            frame(1, ball=observed_ball(104)),
            frame(2),
            frame(3),
        ],
        homographies=homographies(range(4)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    assert published_ball(recovered[2]) is not None
    assert published_ball(recovered[2]).pitch_x == 105  # type: ignore[union-attr]
    assert published_ball(recovered[3]) is None


def test_irregular_frame_interval_uses_elapsed_time_for_velocity() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50), timestamp_s=0),
            frame(2, ball=observed_ball(52), timestamp_s=0.08),
            frame(3, timestamp_s=0.12),
        ],
        homographies=homographies((0, 2, 3)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    ball = published_ball(recovered[2])
    assert ball is not None
    assert ball.pitch_x == pytest.approx(53)


def test_non_finite_velocity_fails_closed() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50), timestamp_s=0),
            frame(1, ball=observed_ball(51), timestamp_s=1e-320),
            frame(2, timestamp_s=0.04),
        ],
        homographies=homographies(range(3)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    assert published_ball(recovered[2]) is None


def test_existing_forecasts_do_not_extend_observation_history() -> None:
    recovered = recover_ball_occlusions(
        frames=[
            frame(0, ball=observed_ball(50)),
            frame(1, ball=observed_ball(51)),
            frame(2, ball=forecast_ball(70)),
            frame(3, ball=forecast_ball(80, frame_age=2)),
            frame(4),
        ],
        homographies=homographies(range(5)),
        camera_cut_frames=set(),
        config=BallOcclusionConfig(),
    )

    assert evidence(recovered) == [
        ("observed", 0, 50),
        ("observed", 0, 51),
        ("forecast", 1, 52),
        ("forecast", 2, 53),
        None,
    ]


@pytest.mark.parametrize(
    "frames",
    [
        [
            frame(1, ball=observed_ball(51)),
            frame(0, ball=observed_ball(50)),
        ],
        [
            frame(0, ball=observed_ball(50)),
            frame(0, ball=observed_ball(51)),
        ],
    ],
)
def test_recovery_rejects_non_increasing_frame_indices(
    frames: list[TrackFrame],
) -> None:
    with pytest.raises(
        ValueError,
        match="track frames must have strictly increasing indices",
    ):
        recover_ball_occlusions(
            frames=frames,
            homographies=homographies(range(2)),
            camera_cut_frames=set(),
            config=BallOcclusionConfig(),
        )
