"""Opponent-conditioned sustainable attacking route frontier."""

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.sustainable import (
    RouteLabel,
    SustainablePossessionEstimate,
)


class FrontierModel(BaseModel):
    """Immutable route-comparison contract."""

    model_config = ConfigDict(frozen=True)


class RouteProfile(FrontierModel):
    """Estimated opportunity and risk with observed outcomes kept separate."""

    schema_version: Literal["1.0"] = "1.0"
    model_version: Literal["transparent_heuristic_v1"] = "transparent_heuristic_v1"
    team_name: str = Field(min_length=1)
    opponent_name: str = Field(min_length=1)
    route: RouteLabel
    sample_size: int = Field(gt=0)
    mean_shot_generation_probability: float = Field(ge=0, le=1)
    mean_estimated_xg_potential: float = Field(ge=0, le=1)
    mean_defensive_exposure_probability: float = Field(ge=0, le=1)
    observed_shot_rate: float = Field(ge=0, le=1)
    observed_xg_per_possession: float = Field(ge=0)
    observed_danger_after_loss_rate: float = Field(ge=0, le=1)
    observed_transition_xg_against_per_possession: float = Field(ge=0)
    on_frontier: bool = True
    dominated_by: tuple[RouteLabel, ...] = ()
    limitations: str = Field(min_length=1)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def build_route_frontier(
    estimates: list[SustainablePossessionEstimate],
    *,
    team_name: str,
    opponent_name: str,
) -> list[RouteProfile]:
    """Aggregate route outcomes and mark Pareto-dominated options."""

    grouped: dict[RouteLabel, list[SustainablePossessionEstimate]] = defaultdict(
        list
    )
    for estimate in estimates:
        if (
            estimate.team_name == team_name
            and estimate.opponent_name == opponent_name
        ):
            grouped[estimate.route].append(estimate)

    profiles: list[RouteProfile] = []
    for route, rows in grouped.items():
        count = len(rows)
        profiles.append(
            RouteProfile(
                team_name=team_name,
                opponent_name=opponent_name,
                route=route,
                sample_size=count,
                mean_shot_generation_probability=_mean(
                    [row.shot_generation_probability for row in rows]
                ),
                mean_estimated_xg_potential=_mean(
                    [row.estimated_xg_potential for row in rows]
                ),
                mean_defensive_exposure_probability=_mean(
                    [row.defensive_exposure_probability for row in rows]
                ),
                observed_shot_rate=sum(
                    row.realized_shot_count > 0 for row in rows
                )
                / count,
                observed_xg_per_possession=_mean(
                    [row.realized_xg for row in rows]
                ),
                observed_danger_after_loss_rate=sum(
                    row.observed_danger_after_loss for row in rows
                )
                / count,
                observed_transition_xg_against_per_possession=_mean(
                    [
                        row.observed_xg_against_within_transition
                        for row in rows
                    ]
                ),
                limitations=(
                    "Route estimates use a transparent heuristic and are "
                    "opponent-sample descriptive, not causal tactical effects."
                ),
            )
        )

    frontier: list[RouteProfile] = []
    for profile in profiles:
        dominators = tuple(
            candidate.route
            for candidate in profiles
            if candidate.route != profile.route
            and candidate.mean_estimated_xg_potential
            >= profile.mean_estimated_xg_potential
            and candidate.mean_defensive_exposure_probability
            <= profile.mean_defensive_exposure_probability
            and (
                candidate.mean_estimated_xg_potential
                > profile.mean_estimated_xg_potential
                or candidate.mean_defensive_exposure_probability
                < profile.mean_defensive_exposure_probability
            )
        )
        frontier.append(
            profile.model_copy(
                update={
                    "on_frontier": not dominators,
                    "dominated_by": dominators,
                }
            )
        )
    return sorted(
        frontier,
        key=lambda item: (
            not item.on_frontier,
            -item.mean_estimated_xg_potential,
            item.mean_defensive_exposure_probability,
        ),
    )


def build_opponent_route_frontier(
    estimates: list[SustainablePossessionEstimate],
    *,
    opponent_name: str,
) -> list[RouteProfile]:
    """Aggregate how multiple teams attacked the selected opponent."""

    opponent_sample = [
        estimate.model_copy(update={"team_name": "Opponent sample"})
        for estimate in estimates
        if estimate.opponent_name == opponent_name
    ]
    return build_route_frontier(
        opponent_sample,
        team_name="Opponent sample",
        opponent_name=opponent_name,
    )
