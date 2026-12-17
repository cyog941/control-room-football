import numpy as np
from control_room_vision.contracts import (
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.smoothing import TrackSmoother


def frame(frame_index: int, x: float) -> TrackFrame:
    return TrackFrame(
        match_id="demo",
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=0.9,
            calibration=0.9,
            visibility=0.8,
            usable=True,
        ),
        objects=(
            TrackedObject(
                track_id=7,
                object_class=ObjectClass.PLAYER,
                team_id=0,
                confidence=0.9,
                image_x=500,
                image_y=400,
                pitch_x=x,
                pitch_y=34,
            ),
        ),
    )


def test_smoother_reduces_stationary_track_jitter() -> None:
    raw = [frame(index, x) for index, x in enumerate([50.0, 52.0, 49.0, 51.0])]
    smoother = TrackSmoother(alpha=0.35)

    smoothed = [smoother.update(item) for item in raw]

    raw_x = [item.objects[0].pitch_x for item in raw]
    smoothed_x = [item.objects[0].pitch_x for item in smoothed]
    assert np.std(smoothed_x) < np.std(raw_x)
    assert smoothed[1].objects[0].raw_pitch_x == 52.0


def test_camera_cut_resets_smoothing_state() -> None:
    smoother = TrackSmoother(alpha=0.1)
    smoother.update(frame(0, 20))

    result = smoother.update(frame(1, 80), camera_cut=True)

    assert result.objects[0].pitch_x == 80


def test_track_state_expires_after_configured_gap() -> None:
    smoother = TrackSmoother(alpha=0.1, max_gap_frames=2)
    smoother.update(frame(0, 20))

    result = smoother.update(frame(3, 80))

    assert result.objects[0].pitch_x == 80

