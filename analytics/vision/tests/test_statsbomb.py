import json
from pathlib import Path

from control_room_vision.events import EventType
from control_room_vision.providers.statsbomb_open import read_statsbomb_events


def write_events(path: Path) -> None:
    path.write_text(
        json.dumps(
            [
                {
                    "id": "pass-1",
                    "index": 20,
                    "period": 1,
                    "timestamp": "00:00:30.000",
                    "minute": 0,
                    "second": 30,
                    "type": {"id": 30, "name": "Pass"},
                    "possession": 3,
                    "possession_team": {"id": 1, "name": "Arsenal"},
                    "play_pattern": {"id": 1, "name": "Regular Play"},
                    "team": {"id": 1, "name": "Arsenal"},
                    "player": {"id": 10, "name": "Dennis Bergkamp"},
                    "location": [60.0, 40.0],
                    "under_pressure": True,
                    "pass": {
                        "end_location": [120.0, 40.0],
                        "shot_assist": True,
                    },
                },
                {
                    "id": "shot-1",
                    "index": 21,
                    "period": 1,
                    "timestamp": "00:00:33.250",
                    "minute": 0,
                    "second": 33,
                    "type": {"id": 16, "name": "Shot"},
                    "possession": 3,
                    "possession_team": {"id": 1, "name": "Arsenal"},
                    "play_pattern": {"id": 1, "name": "Regular Play"},
                    "team": {"id": 1, "name": "Arsenal"},
                    "location": [108.0, 40.0],
                    "shot": {
                        "statsbomb_xg": 0.32,
                        "end_location": [120.0, 40.0, 1.2],
                        "outcome": {"id": 98, "name": "Saved"},
                    },
                },
            ]
        )
    )


def test_statsbomb_adapter_normalizes_provider_events_and_pitch_coordinates(
    tmp_path: Path,
) -> None:
    source = tmp_path / "events.json"
    write_events(source)

    stream = read_statsbomb_events(source, match_id="3749448")

    assert stream.provider == "statsbomb_open_data"
    assert stream.match_id == "3749448"
    assert len(stream.events) == 2
    first = stream.events[0]
    assert first.event_type is EventType.PASS
    assert first.location is not None
    assert first.location.x == 52.5
    assert first.location.y == 34.0
    assert first.end_location is not None
    assert first.end_location.x == 105.0
    assert first.end_location.y == 34.0
    assert first.under_pressure is True
    assert first.shot_assist is True
    assert first.player_id == 10
    assert first.player_name == "Dennis Bergkamp"
    assert stream.events[1].shot_xg == 0.32
    assert stream.events[1].outcome_name == "Saved"


def test_statsbomb_adapter_preserves_possession_and_set_piece_context(
    tmp_path: Path,
) -> None:
    source = tmp_path / "events.json"
    write_events(source)
    payload = json.loads(source.read_text())
    payload[0]["play_pattern"] = {"id": 2, "name": "From Corner"}
    source.write_text(json.dumps(payload))

    stream = read_statsbomb_events(source, match_id="3749448")

    assert stream.events[0].possession_id == 3
    assert stream.events[0].possession_team_name == "Arsenal"
    assert stream.events[0].is_set_piece is True
