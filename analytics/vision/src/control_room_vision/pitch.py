"""Canonical pitch targets compatible with the Roboflow Sports keypoint model.

The landmark ordering and source dimensions are adapted with attribution from the
MIT-licensed Roboflow Sports soccer configuration:
https://github.com/roboflow/sports/blob/main/sports/configs/soccer.py
"""


ROBOFLOW_PITCH_LABELS = (
    "01",
    "02",
    "03",
    "04",
    "05",
    "06",
    "07",
    "08",
    "09",
    "10",
    "11",
    "12",
    "13",
    "15",
    "16",
    "17",
    "18",
    "20",
    "21",
    "22",
    "23",
    "24",
    "25",
    "26",
    "27",
    "28",
    "29",
    "30",
    "31",
    "32",
    "14",
    "19",
)


def _roboflow_vertices_cm() -> tuple[tuple[float, float], ...]:
    width = 7000.0
    length = 12000.0
    penalty_box_width = 4100.0
    penalty_box_length = 2015.0
    goal_box_width = 1832.0
    goal_box_length = 550.0
    centre_circle_radius = 915.0
    penalty_spot_distance = 1100.0
    return (
        (0, 0),
        (0, (width - penalty_box_width) / 2),
        (0, (width - goal_box_width) / 2),
        (0, (width + goal_box_width) / 2),
        (0, (width + penalty_box_width) / 2),
        (0, width),
        (goal_box_length, (width - goal_box_width) / 2),
        (goal_box_length, (width + goal_box_width) / 2),
        (penalty_spot_distance, width / 2),
        (penalty_box_length, (width - penalty_box_width) / 2),
        (penalty_box_length, (width - goal_box_width) / 2),
        (penalty_box_length, (width + goal_box_width) / 2),
        (penalty_box_length, (width + penalty_box_width) / 2),
        (length / 2, 0),
        (length / 2, width / 2 - centre_circle_radius),
        (length / 2, width / 2 + centre_circle_radius),
        (length / 2, width),
        (length - penalty_box_length, (width - penalty_box_width) / 2),
        (length - penalty_box_length, (width - goal_box_width) / 2),
        (length - penalty_box_length, (width + goal_box_width) / 2),
        (length - penalty_box_length, (width + penalty_box_width) / 2),
        (length - penalty_spot_distance, width / 2),
        (length - goal_box_length, (width - goal_box_width) / 2),
        (length - goal_box_length, (width + goal_box_width) / 2),
        (length, 0),
        (length, (width - penalty_box_width) / 2),
        (length, (width - goal_box_width) / 2),
        (length, (width + goal_box_width) / 2),
        (length, (width + penalty_box_width) / 2),
        (length, width),
        (length / 2 - centre_circle_radius, width / 2),
        (length / 2 + centre_circle_radius, width / 2),
    )


_VERTICES_CM = _roboflow_vertices_cm()
ROBOFLOW_PITCH_TARGETS_M = {
    label: (
        _VERTICES_CM[int(label) - 1][0] / 12000.0 * 105.0,
        _VERTICES_CM[int(label) - 1][1] / 7000.0 * 68.0,
    )
    for label in ROBOFLOW_PITCH_LABELS
}
