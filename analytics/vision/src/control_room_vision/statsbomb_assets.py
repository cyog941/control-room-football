"""Safe selectors for official StatsBomb Open Data assets."""

import json
from dataclasses import dataclass
from typing import Any, cast

_RAW_ROOT = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"


@dataclass(frozen=True, slots=True)
class StatsBombOpenUrls:
    """Exact public members required for one event-data match."""

    matches: str
    events: str


def statsbomb_open_urls(
    *,
    competition_id: int,
    season_id: int,
    match_id: int,
) -> StatsBombOpenUrls:
    """Build official raw URLs without accepting arbitrary remote paths."""

    if competition_id <= 0 or season_id <= 0 or match_id <= 0:
        raise ValueError("StatsBomb identifiers must be positive")
    return StatsBombOpenUrls(
        matches=f"{_RAW_ROOT}/matches/{competition_id}/{season_id}.json",
        events=f"{_RAW_ROOT}/events/{match_id}.json",
    )


def validate_match_membership(payload: str, *, match_id: int) -> dict[str, Any]:
    """Prove that a requested match belongs to the selected competition season."""

    raw: object = json.loads(payload)
    if not isinstance(raw, list):
        raise ValueError("StatsBomb match metadata must be an array")
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            continue
        match = cast(dict[str, Any], item)
        if match.get("match_id") == match_id:
            return match
    raise ValueError(f"match {match_id} is not present in the competition season")
