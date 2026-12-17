"""Reproducible event-data intelligence pipeline."""

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.assets import sha256_file
from control_room_vision.frontier import (
    build_opponent_route_frontier,
    build_route_frontier,
)
from control_room_vision.possessions import build_possessions
from control_room_vision.providers.statsbomb_open import read_statsbomb_events
from control_room_vision.sustainable import (
    SustainablePossessionEstimate,
    build_sustainable_estimates,
)


@dataclass(frozen=True, slots=True)
class IntelligenceConfig:
    """Inputs for one provider-specific event analysis."""

    run_id: str
    match_id: str
    source: Path
    output: Path
    focus_team: str
    opponent: str
    match_date: date | None = None


@dataclass(frozen=True, slots=True)
class OpponentProfileMatch:
    """One source match included in an opponent sample."""

    match_id: str
    source: Path
    match_date: date | None = None


@dataclass(frozen=True, slots=True)
class OpponentProfileConfig:
    """Inputs for a reproducible multi-match opponent profile."""

    run_id: str
    opponent: str
    matches: tuple[OpponentProfileMatch, ...]
    output: Path


class IntelligenceRun(BaseModel):
    """Discoverable provenance for a generated intelligence artifact set."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(min_length=1)
    mode: Literal["event_data_analysis"] = "event_data_analysis"
    provider: Literal["statsbomb_open_data"] = "statsbomb_open_data"
    match_id: str = Field(min_length=1)
    match_date: date | None = None
    focus_team: str = Field(min_length=1)
    opponent: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    event_count: int = Field(ge=0)
    possession_count: int = Field(ge=0)
    model_version: Literal["transparent_heuristic_v1"] = "transparent_heuristic_v1"
    artifacts: dict[str, str]
    limitations: tuple[str, ...]


class ProfileSource(BaseModel):
    """Checksum-bound source inside a multi-match profile."""

    model_config = ConfigDict(frozen=True)

    match_id: str = Field(min_length=1)
    match_date: date | None = None
    source_path: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class OpponentProfileRun(BaseModel):
    """Discoverable provenance for a multi-match opponent profile."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(min_length=1)
    mode: Literal["opponent_profile"] = "opponent_profile"
    provider: Literal["statsbomb_open_data"] = "statsbomb_open_data"
    focus_team: Literal["Opponent sample"] = "Opponent sample"
    opponent: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    match_ids: tuple[str, ...]
    match_count: int = Field(gt=0)
    latest_source_match_date: date | None = None
    contributing_teams: tuple[str, ...]
    sources: tuple[ProfileSource, ...]
    event_count: int = Field(ge=0)
    possession_count: int = Field(ge=0)
    model_version: Literal["transparent_heuristic_v1"] = "transparent_heuristic_v1"
    artifacts: dict[str, str]
    limitations: tuple[str, ...]


def _write_payloads(
    payloads: list[tuple[int, str]],
    path: Path,
    *,
    id_column: str,
) -> None:
    pl.DataFrame(
        [
            {
                id_column: identifier,
                "payload_json": payload,
            }
            for identifier, payload in payloads
        ]
    ).write_parquet(path)


def analyze_statsbomb_match(config: IntelligenceConfig) -> IntelligenceRun:
    """Normalize, aggregate, estimate, and compare one open-data match."""

    stream = read_statsbomb_events(config.source, match_id=config.match_id)
    possessions = build_possessions(stream)
    estimates = build_sustainable_estimates(possessions)
    frontier = build_route_frontier(
        estimates,
        team_name=config.focus_team,
        opponent_name=config.opponent,
    )
    config.output.mkdir(parents=True, exist_ok=True)
    events_path = config.output / "events.parquet"
    possessions_path = config.output / "possessions.parquet"
    estimates_path = config.output / "sustainable-possessions.parquet"
    frontier_path = config.output / "route-frontier.json"
    _write_payloads(
        [(event.index, event.model_dump_json()) for event in stream.events],
        events_path,
        id_column="event_index",
    )
    _write_payloads(
        [(possession.possession_id, possession.model_dump_json()) for possession in possessions],
        possessions_path,
        id_column="possession_id",
    )
    _write_payloads(
        [(estimate.possession_id, estimate.model_dump_json()) for estimate in estimates],
        estimates_path,
        id_column="possession_id",
    )
    frontier_path.write_text(
        json.dumps(
            [profile.model_dump(mode="json") for profile in frontier],
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    manifest = IntelligenceRun(
        run_id=config.run_id,
        match_id=config.match_id,
        match_date=config.match_date,
        focus_team=config.focus_team,
        opponent=config.opponent,
        created_at=datetime.now(UTC).isoformat(),
        source_path=str(config.source),
        source_sha256=sha256_file(config.source),
        event_count=len(stream.events),
        possession_count=len(possessions),
        artifacts={
            "events": str(events_path),
            "possessions": str(possessions_path),
            "sustainable_possessions": str(estimates_path),
            "route_frontier": str(frontier_path),
        },
        limitations=(
            "The attacking and defensive probabilities are transparent "
            "heuristics, not calibrated predictive models.",
            "The route frontier is descriptive for the selected match and "
            "does not establish causal tactical effects.",
            "StatsBomb event data does not provide complete off-ball structure for every event.",
        ),
    )
    (config.output / "intelligence-run.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return manifest


def analyze_statsbomb_opponent(
    config: OpponentProfileConfig,
) -> OpponentProfileRun:
    """Aggregate how multiple teams attacked one selected opponent."""

    if not config.matches:
        raise ValueError("opponent profile requires at least one match")
    all_estimates: list[SustainablePossessionEstimate] = []
    sources: list[ProfileSource] = []
    event_count = 0
    possession_count = 0
    for match in config.matches:
        stream = read_statsbomb_events(match.source, match_id=match.match_id)
        possessions = build_possessions(stream)
        all_estimates.extend(build_sustainable_estimates(possessions))
        event_count += len(stream.events)
        possession_count += len(possessions)
        sources.append(
            ProfileSource(
                match_id=match.match_id,
                match_date=match.match_date,
                source_path=str(match.source),
                source_sha256=sha256_file(match.source),
            )
        )
    relevant = [estimate for estimate in all_estimates if estimate.opponent_name == config.opponent]
    if not relevant:
        raise ValueError(f"no possessions against {config.opponent} were found")
    frontier = build_opponent_route_frontier(
        relevant,
        opponent_name=config.opponent,
    )
    config.output.mkdir(parents=True, exist_ok=True)
    estimates_path = config.output / "sustainable-possessions.parquet"
    frontier_path = config.output / "route-frontier.json"
    _write_payloads(
        [(index, estimate.model_dump_json()) for index, estimate in enumerate(relevant, start=1)],
        estimates_path,
        id_column="profile_possession_index",
    )
    frontier_path.write_text(
        json.dumps(
            [profile.model_dump(mode="json") for profile in frontier],
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    source_dates = [match.match_date for match in config.matches if match.match_date is not None]
    latest_source_match_date = (
        max(source_dates) if len(source_dates) == len(config.matches) else None
    )
    manifest = OpponentProfileRun(
        run_id=config.run_id,
        opponent=config.opponent,
        created_at=datetime.now(UTC).isoformat(),
        match_ids=tuple(match.match_id for match in config.matches),
        match_count=len(config.matches),
        latest_source_match_date=latest_source_match_date,
        contributing_teams=tuple(sorted({estimate.team_name for estimate in relevant})),
        sources=tuple(sources),
        event_count=event_count,
        possession_count=possession_count,
        artifacts={
            "sustainable_possessions": str(estimates_path),
            "route_frontier": str(frontier_path),
        },
        limitations=(
            "The attacking and defensive probabilities are transparent "
            "heuristics, not calibrated predictive models.",
            "The aggregate describes how sampled teams attacked the selected "
            "opponent and does not establish causal tactical effects.",
            "Match context and opponent-team quality are not yet adjusted.",
        ),
    )
    (config.output / "intelligence-run.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return manifest
