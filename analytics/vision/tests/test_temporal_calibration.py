import cv2
import numpy as np
from control_room_vision.contracts import CalibrationSource
from control_room_vision.geometry import CalibrationResult, calibrate_pitch, project_points
from control_room_vision.temporal_calibration import (
    TemporalCalibrationTracker,
    playing_surface_mask,
)
from numpy.typing import NDArray


def textured_pitch() -> NDArray[np.uint8]:
    image = np.full((160, 240, 3), (45, 125, 45), dtype=np.uint8)
    for y in range(15, 150, 20):
        for x in range(15, 230, 20):
            color = (30, 95, 30) if (x + y) % 40 else (70, 155, 70)
            cv2.circle(image, (x, y), 3, color, -1)
    return image


def direct_calibration() -> CalibrationResult:
    source = np.array(
        [[10, 10], [230, 10], [230, 150], [10, 150]],
        dtype=np.float32,
    )
    target = np.array(
        [[0, 0], [105, 0], [105, 68], [0, 68]],
        dtype=np.float32,
    )
    return calibrate_pitch(source, target)


def rejected_calibration() -> CalibrationResult:
    points = np.array([[1, 1], [2, 3], [3, 2]], dtype=np.float32)
    return calibrate_pitch(points, points)


def test_playing_surface_mask_selects_coherent_grass_region() -> None:
    image = np.zeros((120, 180, 3), dtype=np.uint8)
    image[:35] = (30, 30, 120)
    image[35:] = (45, 125, 45)
    image[78:81] = (230, 230, 230)

    mask = playing_surface_mask(image)

    assert mask is not None
    assert float(np.mean(mask[40:] > 0)) > 0.85
    assert float(np.mean(mask[:30] > 0)) < 0.05


def test_playing_surface_mask_rejects_frame_without_saturated_surface() -> None:
    image = np.full((120, 180, 3), 90, dtype=np.uint8)

    assert playing_surface_mask(image) is None


def test_temporal_tracker_propagates_known_camera_translation() -> None:
    previous = textured_pitch()
    translation = np.asarray([[1, 0, 4], [0, 1, 2]], dtype=np.float32)
    current = np.asarray(
        cv2.warpAffine(previous, translation, (previous.shape[1], previous.shape[0])),
        dtype=np.uint8,
    )
    tracker = TemporalCalibrationTracker()
    tracker.resolve(previous, direct_calibration())

    propagated = tracker.resolve(current, rejected_calibration())
    pitch_point = project_points(
        np.array([[124, 82]], dtype=np.float32),
        propagated,
    )
    expected = project_points(
        np.array([[120, 80]], dtype=np.float32),
        direct_calibration(),
    )

    assert propagated.usable
    assert propagated.source is CalibrationSource.TEMPORAL_FLOW
    assert propagated.age_frames == 1
    np.testing.assert_allclose(pitch_point, expected, atol=0.15)


def test_temporal_tracker_rejects_weak_texture() -> None:
    image = np.full((160, 240, 3), (45, 125, 45), dtype=np.uint8)
    tracker = TemporalCalibrationTracker()
    tracker.resolve(image, direct_calibration())

    result = tracker.resolve(image.copy(), rejected_calibration())

    assert not result.usable
    assert result.source is CalibrationSource.NONE


def test_temporal_tracker_stops_after_five_propagated_frames() -> None:
    tracker = TemporalCalibrationTracker(max_age_frames=5)
    image = textured_pitch()
    tracker.resolve(image, direct_calibration())
    ages: list[int] = []
    for _ in range(6):
        next_image = np.asarray(
            cv2.warpAffine(
                image,
                np.asarray([[1, 0, 1], [0, 1, 0]], dtype=np.float32),
                (image.shape[1], image.shape[0]),
            ),
            dtype=np.uint8,
        )
        result = tracker.resolve(next_image, rejected_calibration())
        ages.append(result.age_frames)
        image = next_image

    assert ages == [1, 2, 3, 4, 5, 0]


def test_temporal_tracker_resets_on_camera_cut() -> None:
    tracker = TemporalCalibrationTracker()
    image = textured_pitch()
    tracker.resolve(image, direct_calibration())

    result = tracker.resolve(image.copy(), rejected_calibration(), camera_cut=True)

    assert not result.usable
    assert result.source is CalibrationSource.NONE


def test_temporal_tracker_does_not_replace_seed_with_invalid_direct_fit() -> None:
    previous = textured_pitch()
    current = np.asarray(
        cv2.warpAffine(
            previous,
            np.asarray([[1, 0, 2], [0, 1, 1]], dtype=np.float32),
            (previous.shape[1], previous.shape[0]),
        ),
        dtype=np.uint8,
    )
    tracker = TemporalCalibrationTracker()
    tracker.resolve(previous, direct_calibration())

    resolved = tracker.resolve(
        current,
        direct_calibration(),
        candidate_validator=lambda candidate: (
            candidate.source is CalibrationSource.TEMPORAL_FLOW
        ),
    )

    assert resolved.usable
    assert resolved.source is CalibrationSource.TEMPORAL_FLOW
    assert resolved.age_frames == 1
