from control_room_vision.possessions import PossessionSummary
from control_room_vision.sustainable import (
    ControlQuadrant,
    estimate_sustainable_possession,
)


def possession(
    *,
    possession_id: int,
    start_x: float,
    end_x: float,
    max_x: float,
    progression_m: float,
    duration_s: float = 14,
    action_count: int = 8,
    under_pressure_rate: float = 0.1,
    final_third_entry: bool = False,
    box_entry: bool = False,
    set_piece: bool = False,
) -> PossessionSummary:
    return PossessionSummary(
        match_id="match-1",
        possession_id=possession_id,
        period=1,
        team_id=1,
        team_name="Arsenal",
        opponent_id=2,
        opponent_name="Liverpool",
        start_timestamp_s=0,
        end_timestamp_s=duration_s,
        duration_s=duration_s,
        start_x=start_x,
        end_x=end_x,
        max_x=max_x,
        progression_m=progression_m,
        action_count=action_count,
        pass_count=6,
        carry_count=2,
        under_pressure_rate=under_pressure_rate,
        set_piece=set_piece,
        final_third_entry=final_third_entry,
        box_entry=box_entry,
        shot_count=0,
        realized_xg=0,
        opponent_transition_progress_m=0,
        opponent_dangerous_state_after_loss=False,
        xg_against_within_transition=0,
    )


def test_box_access_has_more_attacking_potential_than_sterile_circulation() -> None:
    sterile = estimate_sustainable_possession(
        possession(
            possession_id=1,
            start_x=35,
            end_x=48,
            max_x=52,
            progression_m=13,
        )
    )
    box_access = estimate_sustainable_possession(
        possession(
            possession_id=2,
            start_x=35,
            end_x=94,
            max_x=96,
            progression_m=59,
            final_third_entry=True,
            box_entry=True,
        )
    )

    assert (
        box_access.shot_generation_probability
        > sterile.shot_generation_probability
    )
    assert box_access.estimated_xg_potential > sterile.estimated_xg_potential
    assert box_access.route == "box_access"
    assert sterile.route == "circulation"


def test_defensive_exposure_remains_separate_and_increases_for_rushed_pressure() -> None:
    stable = estimate_sustainable_possession(
        possession(
            possession_id=1,
            start_x=30,
            end_x=72,
            max_x=74,
            progression_m=42,
            duration_s=18,
            under_pressure_rate=0.1,
            final_third_entry=True,
        )
    )
    rushed = estimate_sustainable_possession(
        possession(
            possession_id=2,
            start_x=30,
            end_x=72,
            max_x=74,
            progression_m=42,
            duration_s=5,
            action_count=3,
            under_pressure_rate=0.8,
            final_third_entry=True,
        )
    )

    assert (
        rushed.defensive_exposure_probability
        > stable.defensive_exposure_probability
    )
    assert rushed.estimated_xg_potential == stable.estimated_xg_potential
    assert rushed.model_version == "transparent_heuristic_v1"
    assert "not a calibrated xG model" in rushed.limitations


def test_control_quadrant_uses_two_visible_dimensions() -> None:
    controlled = estimate_sustainable_possession(
        possession(
            possession_id=1,
            start_x=40,
            end_x=95,
            max_x=98,
            progression_m=55,
            duration_s=20,
            action_count=12,
            under_pressure_rate=0,
            final_third_entry=True,
            box_entry=True,
        )
    )

    assert controlled.control_quadrant is ControlQuadrant.CONTROLLED_DOMINANCE
    assert controlled.attacking_threat_high is True
    assert controlled.defensive_exposure_high is False
