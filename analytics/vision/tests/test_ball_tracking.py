import pytest
from control_room_vision.ball_tracking import (
    BallTemporalConfig,
    track_ball_candidates,
    track_ball_candidates_with_verifier,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)
from pydantic import ValidationError


def _candidate(
    x: float,
    y: float,
    confidence: float,
) -> ImageDetection:
    return ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=confidence,
        box=BoundingBox(
            x_min=x - 5,
            y_min=y - 5,
            x_max=x + 5,
            y_max=y + 5,
        ),
    )


def _config() -> BallTemporalConfig:
    return BallTemporalConfig(
        activation_threshold=0.10,
        continuation_threshold=0.001,
        maximum_displacement_px_per_sample=80,
        nominal_frame_step=5,
        maximum_gap_samples=1,
        continuity_weight=1,
        use_velocity=True,
    )


def test_temporal_tracker_prefers_a_low_confidence_candidate_on_the_ball_path() -> None:
    correct = _candidate(120, 100, 0.01)
    result = track_ball_candidates(
        {
            0: (_candidate(100, 100, 0.90),),
            5: (_candidate(110, 100, 0.80),),
            10: (
                _candidate(500, 100, 0.95),
                correct,
            ),
        },
        config=_config(),
    )

    assert result[10] == correct


def test_temporal_tracker_bridges_one_missing_sample() -> None:
    continuation = _candidate(120, 100, 0.01)
    result = track_ball_candidates(
        {
            0: (_candidate(100, 100, 0.90),),
            5: (),
            10: (continuation,),
        },
        config=_config(),
    )

    assert result == {
        0: _candidate(100, 100, 0.90),
        5: None,
        10: continuation,
    }


def test_temporal_tracker_delays_a_far_rebirth_until_the_gap_expires() -> None:
    rebirth = _candidate(500, 100, 0.95)
    result = track_ball_candidates(
        {
            0: (_candidate(100, 100, 0.90),),
            5: (rebirth,),
            10: (rebirth,),
            15: (rebirth,),
        },
        config=_config(),
    )

    assert result[5] is None
    assert result[10] is None
    assert result[15] == rebirth


def test_temporal_tracker_requires_activation_threshold_for_a_new_track() -> None:
    result = track_ball_candidates(
        {
            0: (_candidate(100, 100, 0.09),),
            5: (_candidate(110, 100, 0.08),),
        },
        config=_config(),
    )

    assert result == {0: None, 5: None}


def test_temporal_tracker_rejects_non_ball_candidates() -> None:
    player = _candidate(100, 100, 0.90).model_copy(
        update={"object_class": ObjectClass.PLAYER}
    )

    with pytest.raises(ValueError, match="ball candidates"):
        track_ball_candidates({0: (player,)}, config=_config())


def test_temporal_tracker_scales_displacement_for_denser_runtime_frames() -> None:
    result = track_ball_candidates(
        {
            0: (_candidate(100, 100, 0.90),),
            1: (_candidate(130, 100, 0.95),),
        },
        config=_config(),
    )

    assert result[1] is None


def test_temporal_tracker_can_reacquire_a_confident_far_candidate() -> None:
    config = _config().model_copy(
        update={"reacquisition_threshold": 0.75}
    )
    rebirth = _candidate(500, 100, 0.80)

    result = track_ball_candidates(
        {
            0: (_candidate(100, 100, 0.90),),
            5: (rebirth,),
        },
        config=config,
    )

    assert result[5] == rebirth


def test_temporal_tracker_reacquisition_rejects_a_weak_far_candidate() -> None:
    config = _config().model_copy(
        update={"reacquisition_threshold": 0.75}
    )

    result = track_ball_candidates(
        {
            0: (_candidate(100, 100, 0.90),),
            5: (_candidate(500, 100, 0.74),),
        },
        config=config,
    )

    assert result[5] is None


def test_reacquisition_threshold_cannot_be_weaker_than_activation() -> None:
    with pytest.raises(
        ValidationError,
        match="reacquisition threshold must not be below activation",
    ):
        BallTemporalConfig(
            activation_threshold=0.5,
            continuation_threshold=0.1,
            reacquisition_threshold=0.49,
            maximum_displacement_px_per_sample=10,
            nominal_frame_step=1,
            maximum_gap_samples=2,
            continuity_weight=1,
        )


def test_verifier_reacquisition_updates_the_following_causal_state() -> None:
    verified = _candidate(500, 100, 0.20)
    continuation = _candidate(900, 100, 0.01)
    calls: list[int] = []

    result = track_ball_candidates_with_verifier(
        {
            0: (_candidate(100, 100, 0.90),),
            5: (verified,),
            10: (continuation,),
        },
        config=_config(),
        candidate_confidence_floor=0.05,
        verify=lambda frame_index, _candidate, _eligible, _history: (
            calls.append(frame_index) is None
        ),
    )

    assert result == {
        0: _candidate(100, 100, 0.90),
        5: verified,
        10: continuation,
    }
    assert calls == [5]
