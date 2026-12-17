"""Transparent two-sided attacking-potential and defensive-risk baseline."""

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.possessions import PossessionSummary

type RouteLabel = Literal[
    "box_access",
    "set_piece",
    "direct_progression",
    "final_third_attack",
    "circulation",
]


class SustainableModel(BaseModel):
    """Immutable model-output boundary."""

    model_config = ConfigDict(frozen=True)


class ControlQuadrant(StrEnum):
    """Two-dimensional control state from the product specification."""

    CONTROLLED_DOMINANCE = "controlled_dominance"
    SAFE_BUT_STERILE = "safe_but_sterile"
    PRODUCTIVE_BUT_UNSTABLE = "productive_but_unstable"
    OPPONENT_CONTROL = "opponent_control"


class SustainablePossessionEstimate(SustainableModel):
    """Separate attacking opportunity and defensive exposure for one route."""

    schema_version: Literal["1.0"] = "1.0"
    model_version: Literal["transparent_heuristic_v1"] = "transparent_heuristic_v1"
    match_id: str = Field(min_length=1)
    possession_id: int = Field(ge=1)
    team_id: int
    team_name: str = Field(min_length=1)
    opponent_id: int | None = None
    opponent_name: str | None = None
    route: RouteLabel
    shot_generation_probability: float = Field(ge=0, le=1)
    conditional_expected_shot_xg: float = Field(ge=0, le=1)
    estimated_xg_potential: float = Field(ge=0, le=1)
    defensive_exposure_probability: float = Field(ge=0, le=1)
    attacking_threat_high: bool
    defensive_exposure_high: bool
    control_quadrant: ControlQuadrant
    realized_shot_count: int = Field(ge=0)
    realized_xg: float = Field(ge=0)
    observed_danger_after_loss: bool
    observed_xg_against_within_transition: float = Field(ge=0)
    attacking_factors: tuple[str, ...]
    defensive_risk_factors: tuple[str, ...]
    limitations: str = Field(min_length=1)


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, value))))


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _route(possession: PossessionSummary) -> RouteLabel:
    if possession.set_piece:
        return "set_piece"
    if possession.box_entry:
        return "box_access"
    if (possession.progression_m or 0.0) >= 35.0:
        return "direct_progression"
    if possession.final_third_entry:
        return "final_third_attack"
    return "circulation"


def _quadrant(
    attacking_high: bool,
    exposure_high: bool,
) -> ControlQuadrant:
    if attacking_high and not exposure_high:
        return ControlQuadrant.CONTROLLED_DOMINANCE
    if not attacking_high and not exposure_high:
        return ControlQuadrant.SAFE_BUT_STERILE
    if attacking_high and exposure_high:
        return ControlQuadrant.PRODUCTIVE_BUT_UNSTABLE
    return ControlQuadrant.OPPONENT_CONTROL


def estimate_sustainable_possession(
    possession: PossessionSummary,
    *,
    attacking_threshold: float = 0.25,
    exposure_threshold: float = 0.25,
) -> SustainablePossessionEstimate:
    """Apply a documented heuristic before fitting predictive models."""

    if not (0 < attacking_threshold < 1 and 0 < exposure_threshold < 1):
        raise ValueError("control thresholds must be between zero and one")
    territory = _clip01((possession.max_x or 0.0) / 105.0)
    progression = _clip01(max(0.0, possession.progression_m or 0.0) / 70.0)
    final_third = float(possession.final_third_entry)
    box = float(possession.box_entry)
    set_piece = float(possession.set_piece)
    shot_probability = _sigmoid(
        -3.4
        + 0.8 * territory
        + 0.7 * progression
        + 0.9 * final_third
        + 1.2 * box
        + 0.25 * set_piece
    )
    conditional_xg = min(
        0.25,
        0.04 + 0.04 * final_third + 0.08 * box + 0.02 * set_piece,
    )
    xg_potential = shot_probability * conditional_xg

    progression_speed = max(0.0, possession.progression_m or 0.0) / max(
        possession.duration_s,
        1.0,
    )
    directness = _clip01(progression_speed / 8.0)
    low_support = _clip01((5 - possession.action_count) / 5.0)
    exposure = _sigmoid(
        -3.5
        + territory
        + 1.4 * directness
        + possession.under_pressure_rate
        + 0.7 * low_support
        + 0.3 * box
        - 0.4 * set_piece
    )
    attacking_high = shot_probability >= attacking_threshold
    exposure_high = exposure >= exposure_threshold

    attacking_factors: list[str] = []
    if possession.final_third_entry:
        attacking_factors.append("final-third entry")
    if possession.box_entry:
        attacking_factors.append("box access")
    if progression >= 0.5:
        attacking_factors.append("large forward progression")
    if possession.set_piece:
        attacking_factors.append("set-piece platform")
    if not attacking_factors:
        attacking_factors.append("limited penetration")

    risk_factors: list[str] = []
    if directness >= 0.6:
        risk_factors.append("rapid progression")
    if possession.under_pressure_rate >= 0.5:
        risk_factors.append("frequent pressure")
    if low_support >= 0.4:
        risk_factors.append("short attacking sequence")
    if territory >= 0.8:
        risk_factors.append("advanced commitment")
    if not risk_factors:
        risk_factors.append("no elevated event-data risk flag")

    return SustainablePossessionEstimate(
        match_id=possession.match_id,
        possession_id=possession.possession_id,
        team_id=possession.team_id,
        team_name=possession.team_name,
        opponent_id=possession.opponent_id,
        opponent_name=possession.opponent_name,
        route=_route(possession),
        shot_generation_probability=shot_probability,
        conditional_expected_shot_xg=conditional_xg,
        estimated_xg_potential=xg_potential,
        defensive_exposure_probability=exposure,
        attacking_threat_high=attacking_high,
        defensive_exposure_high=exposure_high,
        control_quadrant=_quadrant(attacking_high, exposure_high),
        realized_shot_count=possession.shot_count,
        realized_xg=possession.realized_xg,
        observed_danger_after_loss=(
            possession.opponent_dangerous_state_after_loss
        ),
        observed_xg_against_within_transition=(
            possession.xg_against_within_transition
        ),
        attacking_factors=tuple(attacking_factors),
        defensive_risk_factors=tuple(risk_factors),
        limitations=(
            "Transparent event-data proxy; not a calibrated xG model. "
            "It excludes player identity, score state, and off-ball structure."
        ),
    )


def build_sustainable_estimates(
    possessions: list[PossessionSummary],
) -> list[SustainablePossessionEstimate]:
    """Estimate both dimensions for an ordered possession stream."""

    return [estimate_sustainable_possession(item) for item in possessions]
