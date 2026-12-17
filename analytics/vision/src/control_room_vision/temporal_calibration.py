"""Conservative temporal continuity for image-to-pitch calibration."""

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

from control_room_vision.contracts import CalibrationSource
from control_room_vision.geometry import CalibrationResult


def _opencv_returned_none(value: object) -> bool:
    """Defend against OpenCV runtime failures omitted from its type stubs."""

    return value is None


def _accept_candidate(_candidate: CalibrationResult) -> bool:
    return True


def playing_surface_mask(
    image: NDArray[np.uint8],
    *,
    minimum_coverage: float = 0.2,
) -> NDArray[np.uint8] | None:
    """Return the largest coherent region matching the frame's dominant field hue."""

    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be an unsigned 8-bit BGR array")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sample = hsv[image.shape[0] // 4 :]
    eligible = (sample[:, :, 1] >= 35) & (sample[:, :, 2] >= 30)
    if float(np.mean(eligible)) < minimum_coverage:
        return None

    eligible_hues = np.asarray(sample[:, :, 0][eligible], dtype=np.int64)
    hue_histogram = np.bincount(eligible_hues, minlength=180)
    dominant_hue = int(np.argmax(hue_histogram))
    hue = hsv[:, :, 0].astype(np.int16)
    hue_distance = np.minimum(
        np.abs(hue - dominant_hue),
        180 - np.abs(hue - dominant_hue),
    )
    mask = (
        (hue_distance <= 15)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 2] >= 30)
    ).astype(np.uint8) * 255

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), dtype=np.uint8),
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((5, 5), dtype=np.uint8),
    )
    component_count, labels, statistics, _ = cv2.connectedComponentsWithStats(mask)
    if component_count <= 1:
        return None
    largest_label = 1 + int(np.argmax(statistics[1:, cv2.CC_STAT_AREA]))
    coherent = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    if float(np.mean(coherent > 0)) < minimum_coverage:
        return None
    return coherent


class TemporalCalibrationTracker:
    """Propagate a trusted pitch map through short, verified camera motion."""

    def __init__(
        self,
        *,
        max_age_frames: int = 5,
        minimum_features: int = 12,
        minimum_inlier_ratio: float = 0.7,
        maximum_residual_px: float = 1.5,
    ) -> None:
        if max_age_frames <= 0:
            raise ValueError("max_age_frames must be positive")
        self.max_age_frames = max_age_frames
        self.minimum_features = minimum_features
        self.minimum_inlier_ratio = minimum_inlier_ratio
        self.maximum_residual_px = maximum_residual_px
        self._previous_image: NDArray[np.uint8] | None = None
        self._previous_calibration: CalibrationResult | None = None

    def reset(self) -> None:
        """Discard all continuity state."""

        self._previous_image = None
        self._previous_calibration = None

    def resolve(
        self,
        image: NDArray[np.uint8],
        direct: CalibrationResult,
        *,
        camera_cut: bool = False,
        candidate_validator: Callable[[CalibrationResult], bool] | None = None,
    ) -> CalibrationResult:
        """Prefer direct evidence, otherwise attempt one strict temporal step."""

        is_trusted = candidate_validator or _accept_candidate
        if camera_cut:
            self.reset()
        if direct.usable and is_trusted(direct):
            self._previous_image = image.copy()
            self._previous_calibration = direct
            return direct

        previous = self._previous_image
        calibration = self._previous_calibration
        if (
            previous is None
            or calibration is None
            or calibration.homography is None
            or calibration.age_frames >= self.max_age_frames
            or previous.shape != image.shape
        ):
            self.reset()
            return direct

        propagated = self._propagate(previous, image, calibration)
        if propagated is None or not is_trusted(propagated):
            self.reset()
            return direct
        self._previous_image = image.copy()
        self._previous_calibration = propagated
        return propagated

    def _propagate(
        self,
        previous: NDArray[np.uint8],
        current: NDArray[np.uint8],
        calibration: CalibrationResult,
    ) -> CalibrationResult | None:
        previous_mask = playing_surface_mask(previous)
        current_mask = playing_surface_mask(current)
        if previous_mask is None or current_mask is None:
            return None

        previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        features = cv2.goodFeaturesToTrack(
            previous_gray,
            maxCorners=300,
            qualityLevel=0.01,
            minDistance=7,
            mask=previous_mask,
            blockSize=7,
        )
        features_value: object = features
        if _opencv_returned_none(features_value):
            return None
        feature_points = np.asarray(features_value, dtype=np.float32)
        if len(feature_points) < self.minimum_features:
            return None
        try:
            moved, status, _error = cv2.calcOpticalFlowPyrLK(
                previous_gray,
                current_gray,
                feature_points,
                np.empty_like(feature_points),
                winSize=(21, 21),
                maxLevel=3,
            )
        except cv2.error:
            return None
        moved_value: object = moved
        status_value: object = status
        if _opencv_returned_none(moved_value) or _opencv_returned_none(status_value):
            return None

        previous_points = np.asarray(feature_points[:, 0, :], dtype=np.float32)
        current_points = np.asarray(moved_value, dtype=np.float32)[:, 0, :]
        tracked = np.asarray(status_value, dtype=np.uint8)[:, 0] == 1
        height, width = current_mask.shape
        in_bounds = (
            (current_points[:, 0] >= 0)
            & (current_points[:, 0] < width)
            & (current_points[:, 1] >= 0)
            & (current_points[:, 1] < height)
            & np.isfinite(current_points).all(axis=1)
        )
        valid = tracked & in_bounds
        current_indices = np.rint(current_points[valid]).astype(np.int32)
        on_surface = current_mask[current_indices[:, 1], current_indices[:, 0]] > 0
        previous_points = previous_points[valid][on_surface]
        current_points = current_points[valid][on_surface]
        if len(current_points) < self.minimum_features:
            return None

        try:
            motion, inlier_mask = cv2.findHomography(
                current_points,
                previous_points,
                method=cv2.RANSAC,
                ransacReprojThreshold=2.5,
            )
        except cv2.error:
            return None
        motion_value: object = motion
        mask_value: object = inlier_mask
        if _opencv_returned_none(motion_value) or _opencv_returned_none(mask_value):
            return None
        motion_matrix = np.asarray(motion_value, dtype=np.float32)
        inliers = np.asarray(mask_value, dtype=np.uint8)[:, 0] == 1
        inlier_ratio = float(np.asarray(inliers, dtype=np.float32).mean())
        if inlier_ratio < self.minimum_inlier_ratio:
            return None
        transformed = np.asarray(
            cv2.perspectiveTransform(
                current_points[None, :, :],
                motion_matrix,
            )[0],
            dtype=np.float32,
        )
        residuals = np.asarray(
            np.linalg.norm(transformed - previous_points, axis=1),
            dtype=np.float32,
        )
        inlier_residuals = np.asarray(residuals[inliers], dtype=np.float32)
        median_residual = float(np.median(inlier_residuals).item())
        if median_residual > self.maximum_residual_px:
            return None

        if calibration.homography is None:
            return None
        composed = np.asarray(calibration.homography @ motion_matrix, dtype=np.float32)
        if (
            not np.isfinite(composed).all()
            or abs(float(np.linalg.det(composed))) < 1e-9
            or abs(float(composed[2, 2])) < 1e-9
        ):
            return None
        composed /= composed[2, 2]
        return CalibrationResult(
            homography=composed,
            median_error_m=calibration.median_error_m,
            inlier_ratio=min(calibration.inlier_ratio, inlier_ratio),
            usable=True,
            source=CalibrationSource.TEMPORAL_FLOW,
            age_frames=calibration.age_frames + 1,
        )
