"""Provider-neutral import of image-to-pitch ground homographies."""

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

from control_room_vision.contracts import (
    CalibrationSource,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.cuts import is_camera_cut
from control_room_vision.geometry import CalibrationResult, project_points
from control_room_vision.temporal_calibration import TemporalCalibrationTracker

MINIMUM_PROJECTION_COVERAGE = 0.5
MINIMUM_CONTINUITY_TRACKS = 4
MAXIMUM_MEDIAN_TRACK_DISPLACEMENT_M = 5.0


class HomographyModel(BaseModel):
    """Immutable calibration artifact contract."""

    model_config = ConfigDict(frozen=True)


class FrameGroundHomography(HomographyModel):
    """One world-plane-to-image homography for a source frame."""

    frame_index: int = Field(ge=0)
    ground_homography: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    confidence: float = Field(default=1.0, ge=0, le=1)

    @field_validator("ground_homography", mode="before")
    @classmethod
    def validate_three_by_three(cls, value: object) -> object:
        if not isinstance(value, list | tuple):
            raise ValueError("ground homography must be a 3x3 matrix")
        matrix = cast(list[object] | tuple[object, ...], value)
        if len(matrix) != 3:
            raise ValueError("ground homography must be a 3x3 matrix")
        for value_row in matrix:
            if not isinstance(value_row, list | tuple):
                raise ValueError("ground homography must be a 3x3 matrix")
            row = cast(list[object] | tuple[object, ...], value_row)
            if len(row) != 3:
                raise ValueError("ground homography must be a 3x3 matrix")
        return cast(object, value)


class HomographyGenerationProvenance(HomographyModel):
    """Exact external inputs used to generate one calibration artifact."""

    source_video_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_checkout_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    keypoint_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    line_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    start_frame: int = Field(ge=0)
    sample_count: int = Field(ge=1)
    frame_stride: int = Field(ge=1)
    device: str | None = None
    keypoint_threshold: float | None = Field(default=None, ge=0, le=1)
    line_threshold: float | None = Field(default=None, ge=0, le=1)
    maximum_reprojection_error: float | None = Field(default=None, gt=0)
    pnl_refine: bool | None = None


class GroundHomographySequence(HomographyModel):
    """Neutral interchange format independent of a calibration provider."""

    schema_version: Literal["1.0"] = "1.0"
    provider: str = Field(min_length=1)
    coordinate_system: Literal["pitch_center_metres"]
    projections: tuple[FrameGroundHomography, ...]
    generation: HomographyGenerationProvenance | None = None


def sampled_frame_indices(
    *,
    start_frame: int,
    sample_count: int,
    frame_stride: int,
) -> tuple[int, ...]:
    """Return absolute video indices for one deterministic calibration sample."""

    if start_frame < 0:
        raise ValueError("start frame cannot be negative")
    if sample_count <= 0:
        raise ValueError("sample count must be positive")
    if frame_stride <= 0:
        raise ValueError("frame stride must be positive")
    return tuple(
        start_frame + offset * frame_stride
        for offset in range(sample_count)
    )


def read_ground_homographies(path: Path) -> GroundHomographySequence:
    """Read and validate a neutral frame-homography artifact."""

    return GroundHomographySequence.model_validate_json(path.read_text())


def _external_calibration(
    projection: FrameGroundHomography | None,
) -> CalibrationResult:
    if projection is None:
        return CalibrationResult.rejected("external_homography_missing")
    world_to_image = np.asarray(
        projection.ground_homography,
        dtype=np.float32,
    )
    try:
        image_to_centered_pitch = np.linalg.inv(world_to_image)
    except np.linalg.LinAlgError:
        return CalibrationResult.rejected("external_homography_singular")
    centered_to_corner = np.asarray(
        [
            [1.0, 0.0, 52.5],
            [0.0, 1.0, 34.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    image_to_pitch = np.asarray(
        centered_to_corner @ image_to_centered_pitch,
        dtype=np.float32,
    )
    if (
        not np.isfinite(image_to_pitch).all()
        or abs(float(image_to_pitch[2, 2])) < 1e-9
    ):
        return CalibrationResult.rejected("external_homography_invalid")
    image_to_pitch /= image_to_pitch[2, 2]
    return CalibrationResult(
        homography=image_to_pitch,
        median_error_m=0.0,
        inlier_ratio=projection.confidence,
        usable=True,
        source=CalibrationSource.EXTERNAL_HOMOGRAPHY,
    )


def _projected_objects(
    frame: TrackFrame,
    calibration: CalibrationResult,
) -> tuple[list[TrackedObject], float]:
    cleared = [
        item.model_copy(
            update={
                "raw_pitch_x": None,
                "raw_pitch_y": None,
                "pitch_x": None,
                "pitch_y": None,
            }
        )
        for item in frame.objects
    ]
    if not cleared or not calibration.usable:
        return cleared, 0.0
    points = np.asarray(
        [[item.image_x, item.image_y] for item in cleared],
        dtype=np.float32,
    )
    projected = project_points(points, calibration)
    objects: list[TrackedObject] = []
    mapped_count = 0
    for item, point in zip(cleared, projected, strict=True):
        pitch_x = float(point[0])
        pitch_y = float(point[1])
        if not (0.0 <= pitch_x <= 105.0 and 0.0 <= pitch_y <= 68.0):
            objects.append(item)
            continue
        objects.append(
            item.model_copy(
                update={
                    "raw_pitch_x": pitch_x,
                    "raw_pitch_y": pitch_y,
                    "pitch_x": pitch_x,
                    "pitch_y": pitch_y,
                }
            )
        )
        mapped_count += 1
    return objects, mapped_count / len(cleared)


def _publish_calibration(
    frame: TrackFrame,
    calibration: CalibrationResult,
) -> TrackFrame:
    objects, projection_coverage = _projected_objects(frame, calibration)
    reasons = tuple(
        reason
        for reason in frame.quality.reasons
        if reason
        not in {
            "calibration_quality_below_threshold",
            "external_homography_missing",
            "external_homography_singular",
            "external_homography_invalid",
            "projection_coverage_below_threshold",
        }
    )
    if not calibration.usable:
        reasons = (*reasons, calibration.reason or "calibration_unusable")
    elif projection_coverage < MINIMUM_PROJECTION_COVERAGE:
        reasons = (*reasons, "projection_coverage_below_threshold")
    usable = calibration.usable and not reasons
    if not usable:
        objects = [
            item.model_copy(
                update={
                    "raw_pitch_x": None,
                    "raw_pitch_y": None,
                    "pitch_x": None,
                    "pitch_y": None,
                }
            )
            for item in objects
        ]
    quality = frame.quality.model_copy(
        update={
            "calibration": (
                calibration.inlier_ratio if calibration.usable else 0.0
            ),
            "calibration_source": calibration.source,
            "calibration_age_frames": calibration.age_frames,
            "usable": usable,
            "reasons": reasons,
        }
    )
    return TrackFrame.model_validate(
        frame.model_dump()
        | {
            "quality": quality,
            "objects": tuple(objects),
        }
    )


def _projection_is_sufficient(
    frame: TrackFrame,
    calibration: CalibrationResult,
    *,
    previous_frame: TrackFrame | None = None,
) -> bool:
    objects, coverage = _projected_objects(frame, calibration)
    if coverage < MINIMUM_PROJECTION_COVERAGE:
        return False
    if previous_frame is None or not previous_frame.quality.usable:
        return True
    person_classes = {
        "player",
        "goalkeeper",
        "referee",
    }
    previous_by_track = {
        item.track_id: (
            item.pitch_x,
            item.pitch_y,
        )
        for item in previous_frame.objects
        if (
            item.object_class.value in person_classes
            and item.pitch_x is not None
            and item.pitch_y is not None
        )
    }
    current_by_track = {
        item.track_id: (
            item.pitch_x,
            item.pitch_y,
        )
        for item in objects
        if (
            item.object_class.value in person_classes
            and item.pitch_x is not None
            and item.pitch_y is not None
        )
    }
    common_tracks = previous_by_track.keys() & current_by_track.keys()
    if len(common_tracks) < MINIMUM_CONTINUITY_TRACKS:
        return True
    displacements = np.asarray(
        [
            np.hypot(
                current_by_track[track_id][0]
                - previous_by_track[track_id][0],
                current_by_track[track_id][1]
                - previous_by_track[track_id][1],
            )
            for track_id in common_tracks
        ],
        dtype=np.float32,
    )
    return (
        float(np.median(displacements))
        <= MAXIMUM_MEDIAN_TRACK_DISPLACEMENT_M
    )


def apply_ground_homographies_with_temporal_recovery(
    frames: list[TrackFrame],
    sequence: GroundHomographySequence,
    *,
    images_by_frame: Mapping[int, NDArray[np.uint8]],
    max_age_frames: int = 5,
) -> list[TrackFrame]:
    """Recover short corrupt external-calibration runs using causal optical flow."""

    by_frame = {item.frame_index: item for item in sequence.projections}
    tracker = TemporalCalibrationTracker(max_age_frames=max_age_frames)
    recovered: list[TrackFrame] = []
    previous_image: NDArray[np.uint8] | None = None
    previous_published: TrackFrame | None = None
    for frame in sorted(frames, key=lambda item: item.frame_index):
        try:
            image = images_by_frame[frame.frame_index]
        except KeyError as error:
            raise ValueError(
                f"source image is missing for frame {frame.frame_index}"
            ) from error
        if image.shape[:2] != (frame.source_height, frame.source_width):
            raise ValueError(
                "source image dimensions differ from persisted tracks at "
                f"frame {frame.frame_index}"
            )
        direct = _external_calibration(by_frame.get(frame.frame_index))

        camera_cut = (
            previous_image is not None
            and is_camera_cut(previous_image, image)
        )
        calibration = tracker.resolve(
            image,
            direct,
            camera_cut=camera_cut,
            candidate_validator=partial(
                _projection_is_sufficient,
                frame,
                previous_frame=(
                    None if camera_cut else previous_published
                ),
            ),
        )
        published = _publish_calibration(frame, calibration)
        recovered.append(published)
        previous_image = image
        previous_published = published
    return recovered


def apply_ground_homographies(
    frames: list[TrackFrame],
    sequence: GroundHomographySequence,
) -> list[TrackFrame]:
    """Project detected footpoints into the canonical corner-origin pitch."""

    by_frame = {item.frame_index: item for item in sequence.projections}
    calibrated: list[TrackFrame] = []
    for frame in frames:
        projection = by_frame.get(frame.frame_index)
        if projection is None:
            calibrated.append(frame)
            continue
        inverse = np.linalg.inv(np.asarray(projection.ground_homography))
        objects: list[TrackedObject] = []
        mapped_count = 0
        for item in frame.objects:
            image_point = np.asarray([item.image_x, item.image_y, 1.0])
            centered_pitch = inverse @ image_point
            denominator = float(centered_pitch[2])
            if abs(denominator) < 1e-9:
                objects.append(item)
                continue
            centered_pitch /= denominator
            pitch_x = float(centered_pitch[0] + 52.5)
            pitch_y = float(centered_pitch[1] + 34.0)
            if not (0.0 <= pitch_x <= 105.0 and 0.0 <= pitch_y <= 68.0):
                objects.append(item)
                continue
            objects.append(
                item.model_copy(
                    update={
                        "raw_pitch_x": pitch_x,
                        "raw_pitch_y": pitch_y,
                        "pitch_x": pitch_x,
                        "pitch_y": pitch_y,
                    }
                )
            )
            mapped_count += 1
        reasons = tuple(
            reason
            for reason in frame.quality.reasons
            if reason
            not in {
                "calibration_quality_below_threshold",
                "projection_coverage_below_threshold",
            }
        )
        projection_coverage = (
            mapped_count / len(frame.objects) if frame.objects else 0.0
        )
        if projection_coverage < MINIMUM_PROJECTION_COVERAGE:
            reasons = (*reasons, "projection_coverage_below_threshold")
        usable = (
            projection_coverage >= MINIMUM_PROJECTION_COVERAGE
            and not reasons
        )
        if not usable:
            objects = [
                item.model_copy(
                    update={
                        "raw_pitch_x": None,
                        "raw_pitch_y": None,
                        "pitch_x": None,
                        "pitch_y": None,
                    }
                )
                for item in objects
            ]
        quality = frame.quality.model_copy(
            update={
                "calibration": projection.confidence,
                "calibration_source": CalibrationSource.EXTERNAL_HOMOGRAPHY,
                "calibration_age_frames": 0,
                "usable": usable,
                "reasons": reasons,
            }
        )
        calibrated.append(
            TrackFrame.model_validate(
                frame.model_dump()
                | {
                    "quality": quality,
                    "objects": tuple(objects),
                }
            )
        )
    return calibrated
