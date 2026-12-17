from control_room_vision.events import EventType, NormalizedEvent
from control_room_vision.live import ReplayEngine, build_live_state


def event(
    index: int,
    timestamp_s: float,
    *,
    team_id: int = 1,
    team_name: str = "Arsenal",
    possession_id: int | None = None,
    event_type: EventType = EventType.PASS,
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
        possession_id=possession_id or index,
        possession_team_id=team_id,
        possession_team_name=team_name,
        event_type=event_type,
        source_type_name=event_type.value,
        play_pattern="Regular Play",
        shot_xg=shot_xg,
    )


def test_replay_is_deterministic_and_sequences_are_monotonic() -> None:
    events = [
        event(1, 10.0),
        event(2, 12.5, possession_id=1),
        event(3, 20.0, team_id=2, team_name="Liverpool"),
    ]

    first = ReplayEngine("replay-1", events).drain()
    second = ReplayEngine("replay-1", events).drain()

    assert first == second
    assert [item.sequence for item in first] == [0, 1, 2]
    assert [item.event.event_id for item in first] == [
        "event-1",
        "event-2",
        "event-3",
    ]


def test_replay_pause_resume_step_and_seek_are_explicit() -> None:
    engine = ReplayEngine(
        "replay-1",
        [event(1, 10.0), event(2, 20.0), event(3, 30.0)],
    )

    engine.start(speed=2.0)
    assert engine.advance() is not None
    engine.pause()
    assert engine.advance() is None
    assert engine.step().sequence == 1
    engine.seek(0)
    assert engine.step().sequence == 0
    engine.resume()
    assert engine.advance().sequence == 1


def test_live_state_builds_rolling_windows_without_future_events() -> None:
    events = [
        event(1, 40.0, possession_id=1),
        event(2, 340.0, possession_id=2),
        event(3, 640.0, possession_id=3),
        event(
            4,
            850.0,
            possession_id=4,
            event_type=EventType.SHOT,
            shot_xg=0.2,
        ),
        event(
            5,
            950.0,
            team_id=2,
            team_name="Liverpool",
            possession_id=5,
            event_type=EventType.SHOT,
            shot_xg=0.1,
        ),
        event(6, 1_100.0, possession_id=6),
    ]

    state = build_live_state(events, sequence=4)

    assert state.timestamp_s == 950.0
    assert state.current_possession_id == 5
    assert state.current_possession_team_name == "Liverpool"
    assert state.match_to_date.event_count == 5
    assert state.match_to_date.shot_count == 2
    assert state.match_to_date.shot_xg == 0.3
    assert [
        (team.team_name, team.possession_count, team.shot_count, team.shot_xg)
        for team in state.match_to_date.teams
    ] == [
        ("Arsenal", 4, 1, 0.2),
        ("Liverpool", 1, 1, 0.1),
    ]
    assert [window.minutes for window in state.windows] == [5, 10, 15]
    assert [window.event_count for window in state.windows] == [2, 3, 4]
    assert all(window.end_timestamp_s == 950.0 for window in state.windows)
    assert all(
        item.timestamp_s <= state.timestamp_s
        for item in events[: state.sequence + 1]
    )
