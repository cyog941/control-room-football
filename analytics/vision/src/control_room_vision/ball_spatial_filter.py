"""Causal pitch-context filtering for ambiguous ball candidates."""

from collections.abc import Mapping

import numpy as np

from control_room_vision.contracts import ImageDetection
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
)


def _inverse_projection(
    projection: FrameGroundHomography,
) -> np.ndarray | None:
    try:
        inverse = np.linalg.inv(
            np.asarray(projection.ground_homography, dtype=np.float64)
        )
    except np.linalg.LinAlgError:
        return None
    return inverse if np.isfinite(inverse).all() else None


def _candidate_is_within_pitch(
    candidate: ImageDetection,
    *,
    image_to_centered_pitch: np.ndarray,
    pitch_margin_m: float,
) -> bool:
    image_point = np.asarray(
        [
            (candidate.box.x_min + candidate.box.x_max) / 2,
            (candidate.box.y_min + candidate.box.y_max) / 2,
            1,
        ],
        dtype=np.float64,
    )
    centered_pitch = image_to_centered_pitch @ image_point
    denominator = float(centered_pitch[2])
    if abs(denominator) < 1e-9:
        return True
    pitch_x = float(centered_pitch[0] / denominator + 52.5)
    pitch_y = float(centered_pitch[1] / denominator + 34.0)
    return (
        -pitch_margin_m <= pitch_x <= 105 + pitch_margin_m
        and -pitch_margin_m <= pitch_y <= 68 + pitch_margin_m
    )


def filter_ball_candidates_to_pitch(
    candidates_by_frame: Mapping[int, tuple[ImageDetection, ...]],
    homographies: GroundHomographySequence,
    *,
    pitch_margin_m: float = 10,
    maximum_homography_age_frames: int = 5,
) -> dict[int, tuple[ImageDetection, ...]]:
    """Reject off-pitch proposals using only current or prior camera maps."""

    if pitch_margin_m < 0:
        raise ValueError("pitch margin cannot be negative")
    if maximum_homography_age_frames < 0:
        raise ValueError("maximum homography age cannot be negative")
    projections = sorted(
        homographies.projections,
        key=lambda item: item.frame_index,
    )
    projection_index = 0
    latest: FrameGroundHomography | None = None
    filtered: dict[int, tuple[ImageDetection, ...]] = {}
    for frame_index in sorted(candidates_by_frame):
        while (
            projection_index < len(projections)
            and projections[projection_index].frame_index <= frame_index
        ):
            latest = projections[projection_index]
            projection_index += 1
        candidates = candidates_by_frame[frame_index]
        if (
            latest is None
            or frame_index - latest.frame_index
            > maximum_homography_age_frames
        ):
            filtered[frame_index] = candidates
            continue
        inverse = _inverse_projection(latest)
        if inverse is None:
            filtered[frame_index] = candidates
            continue
        filtered[frame_index] = tuple(
            candidate
            for candidate in candidates
            if _candidate_is_within_pitch(
                candidate,
                image_to_centered_pitch=inverse,
                pitch_margin_m=pitch_margin_m,
            )
        )
    return filtered
