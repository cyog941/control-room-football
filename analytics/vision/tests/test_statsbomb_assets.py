import json

import pytest
from control_room_vision.statsbomb_assets import (
    statsbomb_open_urls,
    validate_match_membership,
)


def test_statsbomb_urls_are_exact_official_open_data_members() -> None:
    urls = statsbomb_open_urls(
        competition_id=2,
        season_id=44,
        match_id=3749448,
    )

    assert urls.matches.endswith("/data/matches/2/44.json")
    assert urls.events.endswith("/data/events/3749448.json")


def test_match_membership_requires_requested_match_in_competition_file() -> None:
    payload = json.dumps(
        [
            {
                "match_id": 3749448,
                "match_date": "2004-04-09",
                "home_team": {"home_team_name": "Arsenal"},
                "away_team": {"away_team_name": "Liverpool"},
            }
        ]
    )

    match = validate_match_membership(payload, match_id=3749448)

    assert match["match_date"] == "2004-04-09"
    with pytest.raises(ValueError, match="not present"):
        validate_match_membership(payload, match_id=1)
