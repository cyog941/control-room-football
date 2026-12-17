from datetime import date

import pytest
from control_room_vision.alert_evaluation import evaluate_tactical_alerts
from control_room_vision.events import EventType, NormalizedEvent, PitchLocation
from control_room_vision.frontier import RouteProfile


def route_profile() -> RouteProfile:
    return RouteProfile(
        team_name="Opponent sample",
        opponent_name="Liverpool",
        route="box_access",
        sample_size=10,
        mean_shot_generation_probability=0.3,
        mean_estimated_xg_potential=0.08,
        mean_defensive_exposure_probability=0.15,
        observed_shot_rate=0.3,
        observed_xg_per_possession=0.06,
        observed_danger_after_loss_rate=0.1,
        observed_transition_xg_against_per_possession=0.01,
        limitations="Fixture profile.",
    )


def replay_events() -> list[NormalizedEvent]:
    events: list[NormalizedEvent] = []
    for offset in range(14):
        arsenal = offset % 2 == 0
        timestamp_s = float(offset * 60)
        team_id = 1 if arsenal else 2
        team_name = "Arsenal" if arsenal else "Liverpool"
        events.append(
            NormalizedEvent(
                provider="statsbomb_open_data",
                match_id="target",
                event_id=f"event-{offset + 1}",
                index=offset + 1,
                period=1,
                minute=offset,
                second=0,
                timestamp_s=timestamp_s,
                team_id=team_id,
                team_name=team_name,
                possession_id=offset + 1,
                possession_team_id=team_id,
                possession_team_name=team_name,
                event_type=EventType.PASS,
                source_type_name="Pass",
                play_pattern="Regular Play",
                location=PitchLocation(x=35, y=34),
                end_location=PitchLocation(x=50, y=34),
            )
        )
    return events


def test_alert_evaluation_rejects_target_match_in_profile() -> None:
    with pytest.raises(ValueError, match="profile includes replay match"):
        evaluate_tactical_alerts(
            replay_events(),
            [route_profile()],
            focus_team_name="Arsenal",
            profile_run_id="leaking-profile",
            profile_match_ids=("target",),
            profile_latest_match_date=date(2003, 10, 4),
            replay_run_id="target-replay",
            replay_match_id="target",
            replay_match_date=date(2004, 4, 9),
            sample_every_events=1,
        )


def test_alert_evaluation_reports_first_chronological_evidence() -> None:
    report = evaluate_tactical_alerts(
        replay_events(),
        [route_profile()],
        focus_team_name="Arsenal",
        profile_run_id="prior-profile",
        profile_match_ids=("prior",),
        profile_latest_match_date=date(2003, 10, 4),
        replay_run_id="target-replay",
        replay_match_id="target",
        replay_match_date=date(2004, 4, 9),
        sample_every_events=1,
    )

    assert report.evaluation == "chronological_cross_match_replay"
    assert report.profile_match_ids == ("prior",)
    assert report.replay_match_id == "target"
    assert report.scan_hits["sterile_control"] > 0
    assert report.unique_condition_counts["sterile_control"] == 1
    assert report.first_condition["sterile_control"].sample_size >= 5
