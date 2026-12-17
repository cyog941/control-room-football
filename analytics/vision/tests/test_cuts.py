import numpy as np
from control_room_vision.cuts import cut_score, is_camera_cut


def test_abrupt_frame_change_is_camera_cut() -> None:
    previous = np.zeros((64, 96, 3), dtype=np.uint8)
    current = np.full((64, 96, 3), 255, dtype=np.uint8)

    assert cut_score(previous, current) == 1.0
    assert is_camera_cut(previous, current)


def test_identical_frames_are_not_camera_cut() -> None:
    frame = np.full((64, 96, 3), 80, dtype=np.uint8)

    assert cut_score(frame, frame) == 0.0
    assert not is_camera_cut(frame, frame)


def test_cut_detection_rejects_different_frame_dimensions() -> None:
    previous = np.zeros((64, 96, 3), dtype=np.uint8)
    current = np.zeros((32, 48, 3), dtype=np.uint8)

    with np.testing.assert_raises_regex(ValueError, "matching dimensions"):
        cut_score(previous, current)

