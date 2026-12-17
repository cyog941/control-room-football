import numpy as np
from control_room_vision.pitch_control import (
    ControlPlayer,
    clipped_voronoi_cells,
    time_to_arrival_control,
)


def test_two_symmetric_players_split_clipped_pitch_equally() -> None:
    players = [
        ControlPlayer(track_id=1, team_id=0, x=26.25, y=34),
        ControlPlayer(track_id=2, team_id=1, x=78.75, y=34),
    ]

    cells = clipped_voronoi_cells(players)

    assert len(cells) == 2
    assert cells[0].area_m2 == cells[1].area_m2
    assert cells[0].area_m2 == 105 * 68 / 2
    assert all(
        0 <= x <= 105 and 0 <= y <= 68
        for cell in cells
        for x, y in cell.vertices
    )


def test_time_to_arrival_is_neutral_for_symmetric_teams() -> None:
    players = [
        ControlPlayer(track_id=1, team_id=0, x=42, y=34),
        ControlPlayer(track_id=2, team_id=1, x=62, y=34),
    ]

    surface = time_to_arrival_control(players, grid_step_m=1.0)
    centre_probability = surface.team_zero_probability[34, 52]

    assert np.isclose(centre_probability, 0.5, atol=0.03)
    assert surface.label == "visible-area estimate"


def test_forward_velocity_creates_arrival_advantage() -> None:
    static = [
        ControlPlayer(track_id=1, team_id=0, x=40, y=34),
        ControlPlayer(track_id=2, team_id=1, x=60, y=34),
    ]
    moving = [
        ControlPlayer(track_id=1, team_id=0, x=40, y=34, vx=6, vy=0),
        ControlPlayer(track_id=2, team_id=1, x=60, y=34),
    ]

    static_surface = time_to_arrival_control(static, grid_step_m=1.0)
    moving_surface = time_to_arrival_control(moving, grid_step_m=1.0)

    assert (
        moving_surface.team_zero_probability[34, 52]
        > static_surface.team_zero_probability[34, 52]
    )
