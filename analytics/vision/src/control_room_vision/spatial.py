"""Transparent spatial features derived from quality-approved TrackFrames."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from control_room_vision.contracts import ObjectClass, TrackFrame


@dataclass(frozen=True, slots=True)
class TeamShape:
    """Visible-player description of a team's current spatial structure."""

    visible_players: int
    coverage_sufficient: bool
    width_m: float | None
    length_m: float | None
    compactness_m2: float | None
    defensive_line_x: float | None

    @classmethod
    def insufficient_coverage(cls, visible_players: int) -> "TeamShape":
        return cls(
            visible_players=visible_players,
            coverage_sufficient=False,
            width_m=None,
            length_m=None,
            compactness_m2=None,
            defensive_line_x=None,
        )


def compute_team_shape(
    frame: TrackFrame,
    team_id: int,
    attacking_direction: Literal[-1, 1],
) -> TeamShape:
    """Calculate shape only when at least four outfield players are visible."""

    if not frame.quality.usable:
        return TeamShape.insufficient_coverage(0)
    points = np.asarray(
        [
            (item.pitch_x, item.pitch_y)
            for item in frame.objects
            if item.object_class is ObjectClass.PLAYER
            and item.team_id == team_id
            and item.pitch_x is not None
            and item.pitch_y is not None
        ],
        dtype=np.float32,
    )
    visible_players = len(points)
    if visible_players < 4:
        return TeamShape.insufficient_coverage(visible_players)

    x_coordinates = points[:, 0]
    y_coordinates = points[:, 1]
    sorted_x = np.sort(x_coordinates)
    defensive_line_x = sorted_x[1] if attacking_direction == 1 else sorted_x[-2]
    hull = cv2.convexHull(points)
    return TeamShape(
        visible_players=visible_players,
        coverage_sufficient=True,
        width_m=float(np.ptp(y_coordinates)),
        length_m=float(np.ptp(x_coordinates)),
        compactness_m2=float(cv2.contourArea(hull)),
        defensive_line_x=float(defensive_line_x),
    )

