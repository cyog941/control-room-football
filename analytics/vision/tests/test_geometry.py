import numpy as np
import pytest
from control_room_vision.contracts import CalibrationSource
from control_room_vision.geometry import (
    UnusableCalibrationError,
    calibrate_pitch,
    project_points,
)


def test_calibration_projects_known_rectangle() -> None:
    source = np.array(
        [[10, 10], [90, 10], [90, 50], [10, 50]],
        dtype=np.float32,
    )
    target = np.array(
        [[0, 0], [105, 0], [105, 68], [0, 68]],
        dtype=np.float32,
    )

    calibration = calibrate_pitch(source, target)
    projected = project_points(np.array([[50, 30]], dtype=np.float32), calibration)

    assert calibration.usable
    assert calibration.median_error_m < 0.001
    assert calibration.inlier_ratio == 1.0
    assert calibration.source is CalibrationSource.PITCH_KEYPOINTS
    assert calibration.age_frames == 0
    np.testing.assert_allclose(projected, [[52.5, 34.0]], atol=0.01)


def test_degenerate_keypoints_are_not_usable() -> None:
    source = np.array(
        [[1, 1], [2, 2], [3, 3], [4, 4]],
        dtype=np.float32,
    )

    calibration = calibrate_pitch(source, source)

    assert not calibration.usable
    assert calibration.reason == "degenerate_keypoints"
    assert calibration.homography is None


def test_fewer_than_four_keypoints_are_not_usable() -> None:
    points = np.array([[1, 1], [2, 3], [3, 2]], dtype=np.float32)

    calibration = calibrate_pitch(points, points)

    assert not calibration.usable
    assert calibration.reason == "insufficient_keypoints"
    assert calibration.source is CalibrationSource.NONE
    assert calibration.age_frames == 0


def test_source_and_target_counts_must_match() -> None:
    source = np.zeros((4, 2), dtype=np.float32)
    target = np.zeros((5, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="same number"):
        calibrate_pitch(source, target)


def test_unusable_calibration_cannot_project_authoritative_points() -> None:
    points = np.array([[1, 1], [2, 2], [3, 3], [4, 4]], dtype=np.float32)
    calibration = calibrate_pitch(points, points)

    with pytest.raises(UnusableCalibrationError):
        project_points(np.array([[2, 2]], dtype=np.float32), calibration)
