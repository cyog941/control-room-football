"""Pitch calibration and quality-gated image-to-pitch projection."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from control_room_vision.contracts import CalibrationSource

FloatArray = NDArray[np.float32]


class UnusableCalibrationError(RuntimeError):
    """Raised when a caller attempts to publish coordinates from a failed fit."""


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Inspectable result of fitting image coordinates to pitch metres."""

    homography: FloatArray | None
    median_error_m: float
    inlier_ratio: float
    usable: bool
    reason: str | None = None
    source: CalibrationSource = CalibrationSource.NONE
    age_frames: int = 0

    @classmethod
    def rejected(cls, reason: str) -> "CalibrationResult":
        return cls(
            homography=None,
            median_error_m=float("inf"),
            inlier_ratio=0.0,
            usable=False,
            reason=reason,
        )


def _validated_points(points: FloatArray, name: str) -> FloatArray:
    values = np.asarray(points, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"{name} points must have shape (n, 2)")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} points must be finite")
    return values


def _are_degenerate(points: FloatArray) -> bool:
    centered = points - np.mean(points, axis=0, keepdims=True)
    return bool(np.linalg.matrix_rank(centered) < 2)


def _opencv_returned_none(value: object) -> bool:
    """Defend against OpenCV runtime failures omitted from its type stubs."""

    return value is None


def calibrate_pitch(
    source: FloatArray,
    target: FloatArray,
    *,
    max_error_m: float = 1.5,
    min_inlier_ratio: float = 0.65,
    ransac_threshold_m: float = 2.0,
) -> CalibrationResult:
    """Fit a robust homography from image pixels to canonical pitch metres."""

    source_points = _validated_points(source, "source")
    target_points = _validated_points(target, "target")
    if len(source_points) != len(target_points):
        raise ValueError("source and target must contain the same number of points")
    if len(source_points) < 4:
        return CalibrationResult.rejected("insufficient_keypoints")
    if _are_degenerate(source_points) or _are_degenerate(target_points):
        return CalibrationResult.rejected("degenerate_keypoints")

    try:
        homography, mask = cv2.findHomography(
            source_points,
            target_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_threshold_m,
        )
    except cv2.error:
        return CalibrationResult.rejected("homography_fit_failed")
    homography_value: object = homography
    mask_value: object = mask
    if _opencv_returned_none(homography_value) or _opencv_returned_none(mask_value):
        return CalibrationResult.rejected("homography_fit_failed")

    matrix = np.asarray(homography_value, dtype=np.float32)
    projected = np.asarray(
        cv2.perspectiveTransform(source_points[None, :, :], matrix)[0],
        dtype=np.float32,
    )
    errors = np.asarray(np.linalg.norm(projected - target_points, axis=1), dtype=np.float32)
    median_error_m = float(np.median(errors))
    inlier_ratio = float(np.mean(np.asarray(mask_value, dtype=np.float32)))
    usable = median_error_m <= max_error_m and inlier_ratio >= min_inlier_ratio
    reason = None if usable else "calibration_quality_below_threshold"
    return CalibrationResult(
        homography=matrix if usable else None,
        median_error_m=median_error_m,
        inlier_ratio=inlier_ratio,
        usable=usable,
        reason=reason,
        source=(
            CalibrationSource.PITCH_KEYPOINTS if usable else CalibrationSource.NONE
        ),
        age_frames=0,
    )


def project_points(points: FloatArray, calibration: CalibrationResult) -> FloatArray:
    """Project points only when calibration passed all publication gates."""

    if not calibration.usable or calibration.homography is None:
        raise UnusableCalibrationError(
            f"Pitch calibration is unusable: {calibration.reason or 'unknown reason'}"
        )
    values = _validated_points(points, "projection")
    return np.asarray(
        cv2.perspectiveTransform(values[None, :, :], calibration.homography)[0],
        dtype=np.float32,
    )
