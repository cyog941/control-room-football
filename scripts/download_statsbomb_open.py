#!/usr/bin/env python3
"""Download one verified StatsBomb Open Data match with provenance."""

import argparse
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.statsbomb_assets import (  # noqa: E402
    statsbomb_open_urls,
    validate_match_membership,
)


def _download_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
        return response.read().decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download one match from official StatsBomb Open Data"
    )
    parser.add_argument("--competition-id", type=int, required=True)
    parser.add_argument("--season-id", type=int, required=True)
    parser.add_argument("--match-id", type=int, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/raw/statsbomb"),
    )
    arguments = parser.parse_args()

    urls = statsbomb_open_urls(
        competition_id=arguments.competition_id,
        season_id=arguments.season_id,
        match_id=arguments.match_id,
    )
    matches_payload = _download_text(urls.matches)
    match = validate_match_membership(
        matches_payload,
        match_id=arguments.match_id,
    )
    events_payload = _download_text(urls.events)
    json.loads(events_payload)

    matches_dir = arguments.output_root / "matches" / str(arguments.competition_id)
    events_dir = arguments.output_root / "events"
    matches_dir.mkdir(parents=True, exist_ok=True)
    events_dir.mkdir(parents=True, exist_ok=True)
    matches_path = matches_dir / f"{arguments.season_id}.json"
    events_path = events_dir / f"{arguments.match_id}.json"
    matches_path.write_text(matches_payload)
    events_path.write_text(events_payload)
    provenance = {
        "schema_version": "1.0",
        "provider": "StatsBomb Open Data",
        "repository": "https://github.com/statsbomb/open-data",
        "downloaded_at": datetime.now(UTC).isoformat(),
        "competition_id": arguments.competition_id,
        "season_id": arguments.season_id,
        "match_id": arguments.match_id,
        "match": match,
        "matches_url": urls.matches,
        "events_url": urls.events,
        "events_path": str(events_path),
        "events_sha256": sha256_file(events_path),
        "attribution": (
            "StatsBomb Open Data. Publications must identify StatsBomb as the "
            "data source and follow the repository terms."
        ),
    }
    provenance_path = arguments.output_root / f"{arguments.match_id}-provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
