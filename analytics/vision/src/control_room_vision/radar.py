"""Top-down tactical radar rendering in canonical pitch coordinates."""

import cv2
import numpy as np
from numpy.typing import NDArray

from control_room_vision.contracts import ObjectClass, TrackFrame

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
PITCH_COLOR_BGR = (38, 92, 45)
LINE_COLOR_BGR = (225, 235, 225)
TEAM_COLORS_BGR = {
    0: (208, 72, 34),
    1: (45, 85, 220),
}
UNKNOWN_COLOR_BGR = (170, 170, 170)
REFEREE_COLOR_BGR = (35, 215, 245)
BALL_COLOR_BGR = (245, 245, 245)


def _pitch_pixel(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    pixel_x = int(round(x / PITCH_LENGTH_M * width))
    pixel_y = int(round(y / PITCH_WIDTH_M * height))
    return (
        int(np.clip(pixel_x, 0, width - 1)),
        int(np.clip(pixel_y, 0, height - 1)),
    )


def _draw_pitch(width: int, height: int) -> NDArray[np.uint8]:
    radar = np.full((height, width, 3), PITCH_COLOR_BGR, dtype=np.uint8)
    thickness = max(1, min(width, height) // 340)
    cv2.rectangle(radar, (1, 1), (width - 2, height - 2), LINE_COLOR_BGR, thickness)
    cv2.line(
        radar,
        (width // 2, 1),
        (width // 2, height - 2),
        LINE_COLOR_BGR,
        thickness,
    )
    centre = (width // 2, height // 2)
    cv2.circle(
        radar,
        centre,
        max(4, int(round(9.15 / PITCH_WIDTH_M * height))),
        LINE_COLOR_BGR,
        thickness,
    )
    cv2.circle(radar, centre, max(1, thickness), LINE_COLOR_BGR, -1)
    return radar


def _object_color(object_class: ObjectClass, team_id: int | None) -> tuple[int, int, int]:
    if object_class is ObjectClass.BALL:
        return BALL_COLOR_BGR
    if object_class is ObjectClass.REFEREE:
        return REFEREE_COLOR_BGR
    if team_id is None:
        return UNKNOWN_COLOR_BGR
    return TEAM_COLORS_BGR[team_id]


def render_radar(
    frame: TrackFrame,
    *,
    width: int = 1050,
    height: int = 680,
) -> NDArray[np.uint8]:
    """Render visible, calibrated tracked objects on a canonical pitch."""

    if width <= 0 or height <= 0:
        raise ValueError("radar dimensions must be positive")
    radar = _draw_pitch(width, height)
    radius = max(3, min(width, height) // 85)
    for item in frame.objects:
        if item.pitch_x is None or item.pitch_y is None:
            continue
        centre = _pitch_pixel(item.pitch_x, item.pitch_y, width, height)
        color = _object_color(item.object_class, item.team_id)
        marker_radius = max(2, radius // 2) if item.object_class is ObjectClass.BALL else radius
        cv2.circle(radar, centre, marker_radius, color, -1, lineType=cv2.LINE_AA)
    return radar

