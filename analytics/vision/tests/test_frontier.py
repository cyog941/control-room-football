import control_room_vision.frontier as frontier
import pytest
from control_room_vision.frontier import build_route_frontier
from control_room_vision.sustainable import (
    ControlQuadrant,
    SustainablePossessionEstimate,
)


def estimate(
    possession_id: int,
    route: str,
    *,
    attacking: float,
    risk: float,
    shot: bool = False,
    xg: float = 0,
    danger: bool = False,
    match_id: str = "match-1",
    team_name: str = "Arsenal",
    opponent_name: str = "Liverpool",
) -> SustainablePossessionEstimate:
    return SustainablePossessionEstimate.model_validate(
        {
            "match_id": match_id,
            "possession_id": possession_id,
            "team_id": 1,
            "team_name": team_name,
            "opponent_id": 2,
            "opponent_name": opponent_name,
            "route": route,
            "shot_generation_probability": min(1, attacking * 5),
            "conditional_expected_shot_xg": 0.1,
            "estimated_xg_potential": attacking,
            "defensive_exposure_probability": risk,
            "attacking_threat_high": attacking >= 0.03,
            "defensive_exposure_high": risk >= 0.25,
            "control_quadrant": ControlQuadrant.SAFE_BUT_STERILE,
            "realized_shot_count": int(shot),
            "realized_xg": xg,
            "observed_danger_after_loss": danger,
            "observed_xg_against_within_transition": 0,
            "attacking_factors": ["fixture"],
            "defensive_risk_factors": ["fixture"],
            "limitations": "fixture",
        }
    )


def test_frontier_marks_routes_dominated_at_equal_or_lower_risk() -> None:
    profiles = build_route_frontier(
        [
            estimate(1, "circulation", attacking=0.01, risk=0.2),
            estimate(2, "circulation", attacking=0.01, risk=0.2),
            estimate(3, "direct_progression", attacking=0.03, risk=0.2),
            estimate(4, "direct_progression", attacking=0.03, risk=0.2),
            estimate(5, "box_access", attacking=0.05, risk=0.3),
        ],
        team_name="Arsenal",
        opponent_name="Liverpool",
    )

    by_route = {profile.route: profile for profile in profiles}
    assert by_route["circulation"].on_frontier is False
    assert by_route["circulation"].dominated_by == ("direct_progression",)
    assert by_route["direct_progression"].on_frontier is True
    assert by_route["box_access"].on_frontier is True


def test_frontier_keeps_model_estimates_and_observed_outcomes_separate() -> None:
    profiles = build_route_frontier(
        [
            estimate(
                1,
                "box_access",
                attacking=0.05,
                risk=0.2,
                shot=True,
                xg=0.4,
                danger=True,
            ),
            estimate(
                2,
                "box_access",
                attacking=0.03,
                risk=0.1,
            ),
        ],
        team_name="Arsenal",
        opponent_name="Liverpool",
    )

    profile = profiles[0]
    assert profile.mean_estimated_xg_potential == 0.04
    assert profile.observed_xg_per_possession == 0.2
    assert profile.observed_shot_rate == 0.5
    assert profile.observed_danger_after_loss_rate == 0.5
    assert profile.sample_size == 2


def test_opponent_profile_aggregates_routes_used_by_multiple_teams() -> None:
    builder = getattr(frontier, "build_opponent_route_frontier", None)
    assert builder is not None

    profiles = builder(
        [
            estimate(
                1,
                "box_access",
                attacking=0.08,
                risk=0.20,
                match_id="match-1",
                team_name="Arsenal",
            ),
            estimate(
                1,
                "box_access",
                attacking=0.04,
                risk=0.10,
                match_id="match-2",
                team_name="Chelsea",
            ),
            estimate(
                1,
                "box_access",
                attacking=0.90,
                risk=0.90,
                match_id="unrelated",
                team_name="Arsenal",
                opponent_name="Everton",
            ),
        ],
        opponent_name="Liverpool",
    )

    assert len(profiles) == 1
    assert profiles[0].team_name == "Opponent sample"
    assert profiles[0].opponent_name == "Liverpool"
    assert profiles[0].sample_size == 2
    assert profiles[0].mean_estimated_xg_potential == 0.06
    assert profiles[0].mean_defensive_exposure_probability == pytest.approx(0.15)
