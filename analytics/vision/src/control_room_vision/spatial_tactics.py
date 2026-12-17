"""Visible-player attacking potential paired with defensive-state stability."""

from collections.abc import Mapping
from statistics import median
from typing import Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.contracts import (
    BallEvidenceSource,
    ObjectClass,
    TrackFrame,
)
from control_room_vision.pitch_control import (
    control_players_from_frame,
    time_to_arrival_control,
)

type AttackingDirection = Literal[-1, 1]
type SpatialTrendState = Literal[
    "sustainable_opportunity",
    "structural_risk",
    "recovery",
    "stable",
]


class SpatialTacticalModel(BaseModel):
    """Immutable boundary for transparent video-derived tactical evidence."""

    model_config = ConfigDict(frozen=True)


class SpatialTacticalState(SpatialTacticalModel):
    """One possession-team view derived from visible calibrated objects."""

    schema_version: Literal["1.0"] = "1.0"
    match_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    possession_team_id: Literal[0, 1]
    attacking_direction: AttackingDirection
    ball_evidence_source: BallEvidenceSource
    ball_evidence_age_frames: int = Field(ge=0, le=2)
    evidence_reliability: float = Field(ge=0, le=1)
    ball_x: float = Field(ge=0, le=105)
    ball_y: float = Field(ge=0, le=68)
    visible_teammates: int = Field(ge=0)
    visible_opponents: int = Field(ge=0)
    nearest_player_distance_m: float = Field(ge=0)
    territorial_progress: float = Field(ge=0, le=1)
    forward_control: float = Field(ge=0, le=1)
    box_occupancy: int = Field(ge=0)
    visible_rest_defenders: int = Field(ge=0)
    own_half_control: float = Field(ge=0, le=1)
    attack_potential: float = Field(ge=0, le=1)
    defensive_stability: float = Field(ge=0, le=1)
    sustainable_threat: float = Field(ge=0, le=1)
    limitations: str = Field(min_length=1)


class SpatialTacticalTrend(SpatialTacticalModel):
    """Robust before/after summary for one team's visible possessions."""

    schema_version: Literal["1.0"] = "1.0"
    team_id: Literal[0, 1]
    state: SpatialTrendState
    sample_size: int = Field(gt=0)
    observed_sample_size: int = Field(ge=0)
    forecast_sample_size: int = Field(ge=0)
    minimum_evidence_reliability: float = Field(ge=0, le=1)
    start_timestamp_s: float = Field(ge=0)
    end_timestamp_s: float = Field(ge=0)
    earlier_attack_potential: float = Field(ge=0, le=1)
    recent_attack_potential: float = Field(ge=0, le=1)
    attack_change: float = Field(ge=-1, le=1)
    earlier_defensive_stability: float = Field(ge=0, le=1)
    recent_defensive_stability: float = Field(ge=0, le=1)
    stability_change: float = Field(ge=-1, le=1)
    recent_sustainable_threat: float = Field(ge=0, le=1)
    limitations: str = Field(min_length=1)


def derive_spatial_tactical_state(
    frame: TrackFrame,
    previous: TrackFrame | None,
    *,
    attacking_directions: Mapping[int, AttackingDirection],
    minimum_visible_players_per_team: int = 4,
    maximum_possession_distance_m: float = 4.0,
) -> SpatialTacticalState | None:
    """Pair a transparent attacking-space proxy with visible rest defence."""

    if not frame.quality.usable:
        return None
    if minimum_visible_players_per_team < 1:
        raise ValueError("minimum visible players must be positive")
    if maximum_possession_distance_m <= 0:
        raise ValueError("maximum possession distance must be positive")
    if set(attacking_directions) != {0, 1}:
        raise ValueError("attacking directions are required for both teams")

    balls = [
        item
        for item in frame.objects
        if item.object_class is ObjectClass.BALL
        and item.pitch_x is not None
        and item.pitch_y is not None
    ]
    if not balls:
        return None
    ball = max(balls, key=lambda item: item.confidence)
    if ball.pitch_x is None or ball.pitch_y is None:
        return None

    players = control_players_from_frame(frame, previous)
    counts = {
        team_id: sum(player.team_id == team_id for player in players)
        for team_id in (0, 1)
    }
    if any(
        count < minimum_visible_players_per_team
        for count in counts.values()
    ):
        return None
    nearest_distance, nearest = min(
        (
            (
                float(
                    np.hypot(
                        player.x - ball.pitch_x,
                        player.y - ball.pitch_y,
                    )
                ),
                player,
            )
            for player in players
        ),
        key=lambda item: item[0],
    )
    if nearest_distance > maximum_possession_distance_m:
        return None

    team_id = cast(Literal[0, 1], nearest.team_id)
    direction = attacking_directions[team_id]
    surface = time_to_arrival_control(players, grid_step_m=2.0)
    grid_x, grid_y = np.meshgrid(
        surface.x_coordinates,
        surface.y_coordinates,
    )
    team_probability = (
        surface.team_zero_probability
        if team_id == 0
        else 1 - surface.team_zero_probability
    )
    forward_zone = (
        ((grid_x - ball.pitch_x) * direction >= 0)
        & ((grid_x - ball.pitch_x) * direction <= 25)
        & (np.abs(grid_y - ball.pitch_y) <= 18)
    )
    if not np.any(forward_zone):
        return None

    territorial_progress = (
        ball.pitch_x / 105
        if direction == 1
        else 1 - ball.pitch_x / 105
    )
    forward_control = float(np.mean(team_probability[forward_zone]))
    box_occupancy = sum(
        player.team_id == team_id
        and (player.x >= 88.5 if direction == 1 else player.x <= 16.5)
        and 13.84 <= player.y <= 54.16
        for player in players
    )
    visible_rest_defenders = sum(
        player.team_id == team_id
        and (player.x - ball.pitch_x) * direction <= -3
        for player in players
    )
    own_half = grid_x <= 52.5 if direction == 1 else grid_x >= 52.5
    own_half_control = float(np.mean(team_probability[own_half]))

    attack_potential = (
        0.35 * territorial_progress
        + 0.45 * forward_control
        + 0.2 * min(box_occupancy / 3, 1)
    )
    defensive_stability = (
        0.6 * min(visible_rest_defenders / 3, 1)
        + 0.4 * own_half_control
    )
    return SpatialTacticalState(
        match_id=frame.match_id,
        frame_index=frame.frame_index,
        timestamp_s=frame.timestamp_s,
        possession_team_id=team_id,
        attacking_direction=direction,
        ball_evidence_source=ball.evidence_source,
        ball_evidence_age_frames=ball.evidence_age_frames,
        evidence_reliability=ball.evidence_reliability,
        ball_x=ball.pitch_x,
        ball_y=ball.pitch_y,
        visible_teammates=counts[team_id],
        visible_opponents=counts[1 - team_id],
        nearest_player_distance_m=nearest_distance,
        territorial_progress=territorial_progress,
        forward_control=forward_control,
        box_occupancy=box_occupancy,
        visible_rest_defenders=visible_rest_defenders,
        own_half_control=own_half_control,
        attack_potential=attack_potential,
        defensive_stability=defensive_stability,
        sustainable_threat=attack_potential * defensive_stability,
        limitations=(
            "Visible-player spatial proxy only; it is not xG and does not "
            "recover off-camera rest-defence structure."
        ),
    )


def summarize_spatial_trend(
    states: list[SpatialTacticalState],
    *,
    team_id: Literal[0, 1],
    minimum_samples: int = 25,
    minimum_span_s: float = 2.0,
) -> SpatialTacticalTrend | None:
    """Compare robust earlier and recent medians for one possession team."""

    team_states = sorted(
        (item for item in states if item.possession_team_id == team_id),
        key=lambda item: (item.timestamp_s, item.frame_index),
    )
    if len(team_states) < minimum_samples:
        return None
    if team_states[-1].timestamp_s - team_states[0].timestamp_s < minimum_span_s:
        return None
    midpoint = len(team_states) // 2
    earlier = team_states[:midpoint]
    recent = team_states[midpoint:]
    earlier_attack = median(item.attack_potential for item in earlier)
    recent_attack = median(item.attack_potential for item in recent)
    earlier_stability = median(
        item.defensive_stability for item in earlier
    )
    recent_stability = median(
        item.defensive_stability for item in recent
    )
    attack_change = recent_attack - earlier_attack
    stability_change = recent_stability - earlier_stability
    if (
        recent_stability < 0.55
        or stability_change <= -0.15
        or (attack_change >= 0.08 and recent_stability < 0.65)
    ):
        state: SpatialTrendState = "structural_risk"
    elif attack_change >= 0.08:
        state = "sustainable_opportunity"
    elif stability_change >= 0.15:
        state = "recovery"
    else:
        state = "stable"
    return SpatialTacticalTrend(
        team_id=team_id,
        state=state,
        sample_size=len(team_states),
        observed_sample_size=sum(
            item.ball_evidence_source is BallEvidenceSource.OBSERVED
            for item in team_states
        ),
        forecast_sample_size=sum(
            item.ball_evidence_source is BallEvidenceSource.FORECAST
            for item in team_states
        ),
        minimum_evidence_reliability=min(
            item.evidence_reliability for item in team_states
        ),
        start_timestamp_s=team_states[0].timestamp_s,
        end_timestamp_s=team_states[-1].timestamp_s,
        earlier_attack_potential=earlier_attack,
        recent_attack_potential=recent_attack,
        attack_change=attack_change,
        earlier_defensive_stability=earlier_stability,
        recent_defensive_stability=recent_stability,
        stability_change=stability_change,
        recent_sustainable_threat=median(
            item.sustainable_threat for item in recent
        ),
        limitations=(
            "Trend uses visible possession frames only; thresholds are "
            "transparent research defaults awaiting analyst calibration."
        ),
    )
