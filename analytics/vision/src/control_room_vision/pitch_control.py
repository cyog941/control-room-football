"""Visible-player Voronoi and football-aware time-to-arrival control."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from control_room_vision.contracts import ObjectClass, TrackFrame

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ControlPlayer:
    track_id: int
    team_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0

    def __post_init__(self) -> None:
        if self.track_id < 0:
            raise ValueError("track_id cannot be negative")
        if self.team_id not in (0, 1):
            raise ValueError("team_id must be 0 or 1")
        if not (0 <= self.x <= PITCH_LENGTH_M and 0 <= self.y <= PITCH_WIDTH_M):
            raise ValueError("player must be inside the pitch")


@dataclass(frozen=True, slots=True)
class VoronoiCell:
    track_id: int
    team_id: int
    vertices: tuple[tuple[float, float], ...]
    area_m2: float


@dataclass(frozen=True, slots=True)
class PitchControlSurface:
    x_coordinates: FloatArray
    y_coordinates: FloatArray
    team_zero_probability: FloatArray
    team_zero_arrival_s: FloatArray
    team_one_arrival_s: FloatArray
    label: str = "visible-area estimate"


def control_players_from_frame(
    frame: TrackFrame,
    previous: TrackFrame | None = None,
    *,
    max_observed_speed_mps: float = 12.0,
) -> list[ControlPlayer]:
    """Convert calibrated team tracks into control inputs with bounded velocity."""

    previous_objects = (
        {item.track_id: item for item in previous.objects}
        if previous is not None and frame.timestamp_s > previous.timestamp_s
        else {}
    )
    elapsed = frame.timestamp_s - previous.timestamp_s if previous is not None else 0.0
    players: list[ControlPlayer] = []
    for item in frame.objects:
        if (
            item.object_class not in {ObjectClass.PLAYER, ObjectClass.GOALKEEPER}
            or item.team_id is None
            or item.pitch_x is None
            or item.pitch_y is None
        ):
            continue
        velocity_x = 0.0
        velocity_y = 0.0
        prior = previous_objects.get(item.track_id)
        if (
            prior is not None
            and prior.pitch_x is not None
            and prior.pitch_y is not None
            and elapsed > 0
        ):
            velocity_x = (item.pitch_x - prior.pitch_x) / elapsed
            velocity_y = (item.pitch_y - prior.pitch_y) / elapsed
            speed = float(np.hypot(velocity_x, velocity_y))
            if speed > max_observed_speed_mps:
                scale = max_observed_speed_mps / speed
                velocity_x *= scale
                velocity_y *= scale
        players.append(
            ControlPlayer(
                track_id=item.track_id,
                team_id=item.team_id,
                x=item.pitch_x,
                y=item.pitch_y,
                vx=velocity_x,
                vy=velocity_y,
            )
        )
    return players


def _clip_half_plane(
    polygon: list[tuple[float, float]],
    normal: NDArray[np.float64],
    offset: float,
) -> list[tuple[float, float]]:
    if not polygon:
        return []

    def signed(point: tuple[float, float]) -> float:
        return float(np.dot(normal, np.asarray(point)) - offset)

    clipped: list[tuple[float, float]] = []
    previous = polygon[-1]
    previous_value = signed(previous)
    for current in polygon:
        current_value = signed(current)
        previous_inside = previous_value <= 1e-9
        current_inside = current_value <= 1e-9
        if current_inside != previous_inside:
            denominator = previous_value - current_value
            fraction = previous_value / denominator if abs(denominator) > 1e-12 else 0.0
            intersection = (
                previous[0] + (current[0] - previous[0]) * fraction,
                previous[1] + (current[1] - previous[1]) * fraction,
            )
            clipped.append(intersection)
        if current_inside:
            clipped.append(current)
        previous = current
        previous_value = current_value
    return clipped


def _polygon_area(vertices: list[tuple[float, float]]) -> float:
    if len(vertices) < 3:
        return 0.0
    coordinates = np.asarray(vertices, dtype=np.float64)
    shifted = np.roll(coordinates, -1, axis=0)
    cross_products = coordinates[:, 0] * shifted[:, 1] - shifted[:, 0] * coordinates[:, 1]
    return float(abs(np.sum(cross_products)) / 2)


def clipped_voronoi_cells(players: list[ControlPlayer]) -> list[VoronoiCell]:
    """Compute exact nearest-player cells clipped to the rectangular pitch."""

    if not players:
        return []
    cells: list[VoronoiCell] = []
    pitch = [
        (0.0, 0.0),
        (PITCH_LENGTH_M, 0.0),
        (PITCH_LENGTH_M, PITCH_WIDTH_M),
        (0.0, PITCH_WIDTH_M),
    ]
    for player in players:
        polygon = list(pitch)
        point = np.asarray((player.x, player.y), dtype=np.float64)
        for opponent in players:
            if opponent.track_id == player.track_id:
                continue
            other = np.asarray((opponent.x, opponent.y), dtype=np.float64)
            normal = 2.0 * (other - point)
            if float(np.linalg.norm(normal)) < 1e-9:
                continue
            offset = float(np.dot(other, other) - np.dot(point, point))
            polygon = _clip_half_plane(polygon, normal, offset)
        cells.append(
            VoronoiCell(
                track_id=player.track_id,
                team_id=player.team_id,
                vertices=tuple(polygon),
                area_m2=_polygon_area(polygon),
            )
        )
    return cells


def _arrival_time(
    player: ControlPlayer,
    grid_x: FloatArray,
    grid_y: FloatArray,
    *,
    reaction_s: float,
    acceleration_mps2: float,
    max_speed_mps: float,
) -> FloatArray:
    reaction_x = player.x + player.vx * reaction_s
    reaction_y = player.y + player.vy * reaction_s
    distance = np.hypot(grid_x - reaction_x, grid_y - reaction_y)
    initial_speed = min(float(np.hypot(player.vx, player.vy)), max_speed_mps)
    acceleration_time = max(0.0, (max_speed_mps - initial_speed) / acceleration_mps2)
    acceleration_distance = (
        initial_speed * acceleration_time
        + 0.5 * acceleration_mps2 * acceleration_time**2
    )
    accelerating = (
        -initial_speed + np.sqrt(initial_speed**2 + 2 * acceleration_mps2 * distance)
    ) / acceleration_mps2
    cruising = acceleration_time + (distance - acceleration_distance) / max_speed_mps
    travel = np.where(distance <= acceleration_distance, accelerating, cruising)
    return reaction_s + travel


def time_to_arrival_control(
    players: list[ControlPlayer],
    *,
    grid_step_m: float = 1.0,
    reaction_s: float = 0.7,
    acceleration_mps2: float = 3.5,
    max_speed_mps: float = 8.0,
    uncertainty_s: float = 0.6,
) -> PitchControlSurface:
    """Estimate which visible team can arrive first at each pitch location."""

    if grid_step_m <= 0:
        raise ValueError("grid_step_m must be positive")
    if reaction_s < 0 or acceleration_mps2 <= 0 or max_speed_mps <= 0:
        raise ValueError("movement parameters are invalid")
    if uncertainty_s <= 0:
        raise ValueError("uncertainty_s must be positive")
    if not any(player.team_id == 0 for player in players) or not any(
        player.team_id == 1 for player in players
    ):
        raise ValueError("both visible teams are required for pitch control")

    x_coordinates = np.arange(0.0, PITCH_LENGTH_M + grid_step_m / 2, grid_step_m)
    y_coordinates = np.arange(0.0, PITCH_WIDTH_M + grid_step_m / 2, grid_step_m)
    grid_x, grid_y = np.meshgrid(x_coordinates, y_coordinates)
    arrivals = [
        _arrival_time(
            player,
            grid_x,
            grid_y,
            reaction_s=reaction_s,
            acceleration_mps2=acceleration_mps2,
            max_speed_mps=max_speed_mps,
        )
        for player in players
    ]
    team_zero = np.min(
        np.stack(
            [
                arrival
                for player, arrival in zip(players, arrivals, strict=True)
                if player.team_id == 0
            ]
        ),
        axis=0,
    )
    team_one = np.min(
        np.stack(
            [
                arrival
                for player, arrival in zip(players, arrivals, strict=True)
                if player.team_id == 1
            ]
        ),
        axis=0,
    )
    probability = 1.0 / (1.0 + np.exp(np.clip((team_zero - team_one) / uncertainty_s, -60, 60)))
    return PitchControlSurface(
        x_coordinates=x_coordinates,
        y_coordinates=y_coordinates,
        team_zero_probability=probability,
        team_zero_arrival_s=team_zero,
        team_one_arrival_s=team_one,
    )
