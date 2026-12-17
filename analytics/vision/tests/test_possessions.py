from control_room_vision.events import (
    EventStream,
    EventType,
    NormalizedEvent,
    PitchLocation,
)
from control_room_vision.possessions import build_possessions


def event(
    index: int,
    *,
    possession_id: int,
    possession_team_id: int,
    possession_team_name: str,
    team_id: int,
    team_name: str,
    timestamp_s: float,
    event_type: EventType,
    x: float,
    end_x: float | None = None,
    y: float = 34.0,
    shot_xg: float | None = None,
) -> NormalizedEvent:
    return NormalizedEvent(
        provider="statsbomb_open_data",
        match_id="match-1",
        event_id=f"event-{index}",
        index=index,
        period=1,
        minute=int(timestamp_s // 60),
        second=int(timestamp_s % 60),
        timestamp_s=timestamp_s,
        team_id=team_id,
        team_name=team_name,
        possession_id=possession_id,
        possession_team_id=possession_team_id,
        possession_team_name=possession_team_name,
        event_type=event_type,
        source_type_name=event_type.value,
        play_pattern="Regular Play",
        location=PitchLocation(x=x, y=y),
        end_location=(
            PitchLocation(x=end_x, y=y) if end_x is not None else None
        ),
        shot_xg=shot_xg,
    )


def test_possessions_measure_attack_outcome_and_immediate_defensive_exposure() -> None:
    stream = EventStream(
        match_id="match-1",
        events=(
            event(
                1,
                possession_id=1,
                possession_team_id=1,
                possession_team_name="Arsenal",
                team_id=1,
                team_name="Arsenal",
                timestamp_s=5,
                event_type=EventType.PASS,
                x=30,
                end_x=75,
            ),
            event(
                2,
                possession_id=1,
                possession_team_id=1,
                possession_team_name="Arsenal",
                team_id=1,
                team_name="Arsenal",
                timestamp_s=10,
                event_type=EventType.CARRY,
                x=75,
                end_x=90,
            ),
            event(
                3,
                possession_id=2,
                possession_team_id=2,
                possession_team_name="Liverpool",
                team_id=2,
                team_name="Liverpool",
                timestamp_s=12,
                event_type=EventType.CARRY,
                x=40,
                end_x=80,
            ),
            event(
                4,
                possession_id=2,
                possession_team_id=2,
                possession_team_name="Liverpool",
                team_id=2,
                team_name="Liverpool",
                timestamp_s=18,
                event_type=EventType.SHOT,
                x=95,
                shot_xg=0.2,
            ),
        ),
    )

    possessions = build_possessions(stream, transition_window_s=10)

    arsenal = possessions[0]
    assert arsenal.team_name == "Arsenal"
    assert arsenal.start_x == 30
    assert arsenal.end_x == 90
    assert arsenal.progression_m == 60
    assert arsenal.final_third_entry is True
    assert arsenal.box_entry is True
    assert arsenal.shot_count == 0
    assert arsenal.realized_xg == 0
    assert arsenal.opponent_transition_progress_m == 55
    assert arsenal.opponent_dangerous_state_after_loss is True
    assert arsenal.xg_against_within_transition == 0.2

    liverpool = possessions[1]
    assert liverpool.shot_count == 1
    assert liverpool.realized_xg == 0.2
    assert liverpool.opponent_dangerous_state_after_loss is False


def test_possession_box_entry_requires_central_advanced_location() -> None:
    stream = EventStream(
        match_id="match-1",
        events=(
            event(
                1,
                possession_id=1,
                possession_team_id=1,
                possession_team_name="Arsenal",
                team_id=1,
                team_name="Arsenal",
                timestamp_s=5,
                event_type=EventType.CARRY,
                x=70,
                end_x=95,
                y=65,
            ),
        ),
    )

    possession = build_possessions(stream)[0]

    assert possession.final_third_entry is True
    assert possession.box_entry is False
