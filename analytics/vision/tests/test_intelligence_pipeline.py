import json
from datetime import date
from pathlib import Path

import control_room_vision.intelligence_pipeline as pipeline
import polars as pl
from control_room_vision.intelligence_pipeline import (
    IntelligenceConfig,
    analyze_statsbomb_match,
)


def write_match(path: Path) -> None:
    common = {
        "period": 1,
        "play_pattern": {"id": 1, "name": "Regular Play"},
    }
    path.write_text(
        json.dumps(
            [
                {
                    **common,
                    "id": "a1",
                    "index": 1,
                    "timestamp": "00:00:05.000",
                    "minute": 0,
                    "second": 5,
                    "type": {"id": 30, "name": "Pass"},
                    "possession": 1,
                    "possession_team": {"id": 1, "name": "Arsenal"},
                    "team": {"id": 1, "name": "Arsenal"},
                    "location": [40, 40],
                    "pass": {"end_location": [108, 40]},
                },
                {
                    **common,
                    "id": "a2",
                    "index": 2,
                    "timestamp": "00:00:10.000",
                    "minute": 0,
                    "second": 10,
                    "type": {"id": 16, "name": "Shot"},
                    "possession": 1,
                    "possession_team": {"id": 1, "name": "Arsenal"},
                    "team": {"id": 1, "name": "Arsenal"},
                    "location": [108, 40],
                    "shot": {
                        "statsbomb_xg": 0.3,
                        "end_location": [120, 40, 1],
                        "outcome": {"id": 98, "name": "Saved"},
                    },
                },
                {
                    **common,
                    "id": "l1",
                    "index": 3,
                    "timestamp": "00:00:15.000",
                    "minute": 0,
                    "second": 15,
                    "type": {"id": 43, "name": "Carry"},
                    "possession": 2,
                    "possession_team": {"id": 2, "name": "Liverpool"},
                    "team": {"id": 2, "name": "Liverpool"},
                    "location": [30, 40],
                    "carry": {"end_location": [70, 40]},
                },
            ]
        )
    )


def test_intelligence_pipeline_persists_provider_separated_outputs(
    tmp_path: Path,
) -> None:
    source = tmp_path / "events.json"
    output = tmp_path / "analysis"
    write_match(source)

    manifest = analyze_statsbomb_match(
        IntelligenceConfig(
            run_id="arsenal-liverpool-2004",
            match_id="3749448",
            match_date=date(2004, 4, 9),
            source=source,
            output=output,
            focus_team="Arsenal",
            opponent="Liverpool",
        )
    )

    assert manifest.mode == "event_data_analysis"
    assert manifest.provider == "statsbomb_open_data"
    assert manifest.match_date == date(2004, 4, 9)
    assert manifest.event_count == 3
    assert manifest.possession_count == 2
    assert (output / "intelligence-run.json").exists()
    assert pl.read_parquet(output / "possessions.parquet").height == 2
    frontier = json.loads((output / "route-frontier.json").read_text())
    assert frontier[0]["team_name"] == "Arsenal"
    assert frontier[0]["opponent_name"] == "Liverpool"


def test_opponent_profile_persists_multi_match_coverage(
    tmp_path: Path,
) -> None:
    profile_config = getattr(pipeline, "OpponentProfileConfig", None)
    profile_match = getattr(pipeline, "OpponentProfileMatch", None)
    analyze_profile = getattr(pipeline, "analyze_statsbomb_opponent", None)
    assert profile_config is not None
    assert profile_match is not None
    assert analyze_profile is not None

    arsenal_source = tmp_path / "match-1.json"
    chelsea_source = tmp_path / "match-2.json"
    output = tmp_path / "profile"
    write_match(arsenal_source)
    chelsea_source.write_text(arsenal_source.read_text().replace("Arsenal", "Chelsea"))

    manifest = analyze_profile(
        profile_config(
            run_id="liverpool-profile",
            opponent="Liverpool",
            matches=(
                profile_match(
                    match_id="match-1",
                    match_date=date(2004, 1, 1),
                    source=arsenal_source,
                ),
                profile_match(
                    match_id="match-2",
                    match_date=date(2004, 2, 1),
                    source=chelsea_source,
                ),
            ),
            output=output,
        )
    )

    assert manifest.mode == "opponent_profile"
    assert manifest.match_count == 2
    assert manifest.match_ids == ("match-1", "match-2")
    assert manifest.latest_source_match_date == date(2004, 2, 1)
    assert manifest.contributing_teams == ("Arsenal", "Chelsea")
    assert len(manifest.sources) == 2
    assert manifest.sources[0].match_date == date(2004, 1, 1)
    frontier = json.loads((output / "route-frontier.json").read_text())
    assert frontier[0]["team_name"] == "Opponent sample"
    assert frontier[0]["opponent_name"] == "Liverpool"
    assert frontier[0]["sample_size"] == 2
