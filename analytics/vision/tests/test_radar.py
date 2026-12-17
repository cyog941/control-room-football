import numpy as np
import pytest
from control_room_vision.contracts import (
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.radar import TEAM_COLORS_BGR, render_radar


def center_frame() -> TrackFrame:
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
        objects=(
            TrackedObject(
                track_id=7,
                object_class=ObjectClass.PLAYER,
                team_id=0,
                confidence=0.9,
                image_x=960,
                image_y=540,
                pitch_x=52.5,
                pitch_y=34,
            ),
        ),
    )


def test_radar_has_requested_dimensions_and_team_marker() -> None:
    radar = render_radar(center_frame(), width=1050, height=680)

    assert radar.shape == (680, 1050, 3)
    np.testing.assert_array_equal(radar[340, 525], TEAM_COLORS_BGR[0])


def test_radar_rejects_non_positive_dimensions() -> None:
    with pytest.raises(ValueError, match="positive"):
        render_radar(center_frame(), width=0, height=680)

