import control_room_vision.hypotheses as hypotheses
import pytest
from control_room_vision.frontier import RouteProfile
from control_room_vision.sustainable import (
    ControlQuadrant,
    SustainablePossessionEstimate,
)


def profile(
    route: str,
    *,
    potential: float,
    exposure: float,
    shot_rate: float,
    danger_rate: float,
    on_frontier: bool = True,
) -> RouteProfile:
    return RouteProfile.model_validate(
        {
            "team_name": "Opponent sample",
            "opponent_name": "Liverpool",
            "route": route,
            "sample_size": 20,
            "mean_shot_generation_probability": 0.3,
            "mean_estimated_xg_potential": potential,
            "mean_defensive_exposure_probability": exposure,
            "observed_shot_rate": shot_rate,
            "observed_xg_per_possession": 0.03,
            "observed_danger_after_loss_rate": danger_rate,
            "observed_transition_xg_against_per_possession": 0,
            "on_frontier": on_frontier,
            "limitations": "fixture",
        }
    )


def estimate(
    possession_id: int,
    *,
    shot: bool,
    danger_after_loss: bool,
) -> SustainablePossessionEstimate:
    return SustainablePossessionEstimate(
        match_id="live-match",
        possession_id=possession_id,
        team_id=1,
        team_name="Arsenal",
        opponent_id=2,
        opponent_name="Liverpool",
        route="set_piece",
        shot_generation_probability=0.2,
        conditional_expected_shot_xg=0.1,
        estimated_xg_potential=0.02,
        defensive_exposure_probability=0.1,
        attacking_threat_high=False,
        defensive_exposure_high=False,
        control_quadrant=ControlQuadrant.SAFE_BUT_STERILE,
        realized_shot_count=int(shot),
        realized_xg=0.1 if shot else 0,
        observed_danger_after_loss=danger_after_loss,
        observed_xg_against_within_transition=0,
        attacking_factors=("set-piece platform",),
        defensive_risk_factors=("no elevated event-data risk flag",),
        limitations="fixture",
    )


def test_hypothesis_selects_best_efficient_route_inside_analyst_limit() -> None:
    builder = getattr(hypotheses, "build_route_hypothesis", None)
    assert builder is not None
    result = builder(
        [
            profile(
                "box_access",
                potential=0.08,
                exposure=0.18,
                shot_rate=0.38,
                danger_rate=0.15,
            ),
            profile(
                "set_piece",
                potential=0.05,
                exposure=0.14,
                shot_rate=0.25,
                danger_rate=0.05,
            ),
            profile(
                "direct_progression",
                potential=0.07,
                exposure=0.13,
                shot_rate=0.2,
                danger_rate=0.2,
                on_frontier=False,
            ),
        ],
        max_exposure=0.15,
    )

    assert result.status == "draft"
    assert result.route == "set_piece"
    assert result.evidence.sample_size == 20
    assert result.evidence.estimated_xg_potential == 0.05
    assert result.falsifier.minimum_live_possessions == 5
    assert result.falsifier.maximum_danger_after_loss_rate == pytest.approx(0.15)
    assert result.falsifier.minimum_shot_rate == pytest.approx(0.15)
    assert "15%" in result.statement


def test_hypothesis_withholds_when_no_efficient_route_fits_limit() -> None:
    with pytest.raises(ValueError, match="no efficient route"):
        hypotheses.build_route_hypothesis(
            [
                profile(
                    "box_access",
                    potential=0.08,
                    exposure=0.18,
                    shot_rate=0.38,
                    danger_rate=0.15,
                )
            ],
            max_exposure=0.1,
        )


def test_hypothesis_candidates_return_three_ranked_reviewable_routes() -> None:
    builder = getattr(hypotheses, "build_route_hypotheses", None)
    assert builder is not None
    results = builder(
        [
            profile(
                "box_access",
                potential=0.08,
                exposure=0.18,
                shot_rate=0.38,
                danger_rate=0.15,
            ),
            profile(
                "set_piece",
                potential=0.05,
                exposure=0.14,
                shot_rate=0.25,
                danger_rate=0.05,
            ),
            profile(
                "final_third_attack",
                potential=0.03,
                exposure=0.12,
                shot_rate=0.15,
                danger_rate=0.08,
            ),
            profile(
                "circulation",
                potential=0.01,
                exposure=0.08,
                shot_rate=0.05,
                danger_rate=0.02,
            ),
        ],
        max_exposure=0.2,
        limit=3,
    )

    assert [result.route for result in results] == [
        "box_access",
        "set_piece",
        "final_third_attack",
    ]
    assert len({result.hypothesis_id for result in results}) == 3


def test_hypothesis_can_select_a_named_route_inside_the_limit() -> None:
    profiles = [
        profile(
            "box_access",
            potential=0.08,
            exposure=0.18,
            shot_rate=0.38,
            danger_rate=0.15,
        ),
        profile(
            "set_piece",
            potential=0.05,
            exposure=0.14,
            shot_rate=0.25,
            danger_rate=0.05,
        ),
    ]

    result = hypotheses.build_route_hypothesis(
        profiles,
        max_exposure=0.2,
        preferred_route="set_piece",
    )

    assert result.route == "set_piece"
    with pytest.raises(ValueError, match="selected route"):
        hypotheses.build_route_hypothesis(
            profiles,
            max_exposure=0.1,
            preferred_route="box_access",
        )


def test_live_hypothesis_waits_for_evidence_then_supports_or_weakens() -> None:
    hypothesis = hypotheses.build_route_hypothesis(
        [
            profile(
                "set_piece",
                potential=0.05,
                exposure=0.14,
                shot_rate=0.25,
                danger_rate=0.05,
            )
        ],
        max_exposure=0.15,
    )

    pending = hypotheses.monitor_route_hypothesis(
        hypothesis,
        [estimate(index, shot=False, danger_after_loss=False) for index in range(1, 5)],
    )
    supported = hypotheses.monitor_route_hypothesis(
        hypothesis,
        [
            estimate(index, shot=index == 1, danger_after_loss=False)
            for index in range(1, 6)
        ],
    )
    weakened = hypotheses.monitor_route_hypothesis(
        hypothesis,
        [estimate(index, shot=False, danger_after_loss=False) for index in range(1, 6)],
    )

    assert pending.status == "pending"
    assert pending.live_possession_count == 4
    assert supported.status == "supported"
    assert supported.live_shot_rate == pytest.approx(0.2)
    assert weakened.status == "weakened"
    assert weakened.reasons == ("shot rate below the review threshold",)
