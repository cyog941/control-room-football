"""Deterministic replay and rolling live-match state."""

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.events import EventType, NormalizedEvent


class LiveModel(BaseModel):
    """Immutable boundary for replay and live-state data."""

    model_config = ConfigDict(frozen=True)


class LiveEnvelope(LiveModel):
    """One idempotent normalized event in replay order."""

    schema_version: Literal["1.0"] = "1.0"
    replay_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    kind: Literal["event"] = "event"
    timestamp_s: float = Field(ge=0)
    event: NormalizedEvent


class TeamWindowMetrics(LiveModel):
    """One team's measured event outcomes inside a time window."""

    team_id: int
    team_name: str = Field(min_length=1)
    event_count: int = Field(ge=0)
    possession_count: int = Field(ge=0)
    shot_count: int = Field(ge=0)
    shot_xg: float = Field(ge=0)


class RollingWindow(LiveModel):
    """Measured events inside one trailing match-time window."""

    minutes: int = Field(ge=0)
    start_timestamp_s: float = Field(ge=0)
    end_timestamp_s: float = Field(ge=0)
    event_count: int = Field(ge=0)
    possession_count: int = Field(ge=0)
    shot_count: int = Field(ge=0)
    shot_xg: float = Field(ge=0)
    teams: tuple[TeamWindowMetrics, ...] = ()


class LiveMatchState(LiveModel):
    """Reconnect-safe measured state at one replay sequence."""

    schema_version: Literal["1.0"] = "1.0"
    match_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    period: int = Field(ge=1)
    minute: int = Field(ge=0)
    second: int = Field(ge=0, le=59)
    current_possession_id: int = Field(ge=1)
    current_possession_team_id: int
    current_possession_team_name: str = Field(min_length=1)
    match_to_date: RollingWindow
    windows: tuple[RollingWindow, ...]


class ReplayEngine:
    """In-memory replay cursor with explicit deterministic controls."""

    def __init__(self, replay_id: str, events: list[NormalizedEvent]) -> None:
        if not replay_id:
            raise ValueError("replay id is required")
        self.replay_id = replay_id
        self.events = tuple(events)
        self.cursor = 0
        self.speed = 1.0
        self.paused = True

    def start(self, *, speed: float = 1.0) -> None:
        if speed <= 0:
            raise ValueError("replay speed must be greater than zero")
        self.speed = speed
        self.paused = False

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def seek(self, sequence: int) -> None:
        if not 0 <= sequence <= len(self.events):
            raise ValueError("replay sequence is outside the event stream")
        self.cursor = sequence

    def step(self) -> LiveEnvelope | None:
        if self.cursor >= len(self.events):
            return None
        sequence = self.cursor
        event = self.events[sequence]
        self.cursor += 1
        return LiveEnvelope(
            replay_id=self.replay_id,
            sequence=sequence,
            timestamp_s=event.timestamp_s,
            event=event,
        )

    def advance(self) -> LiveEnvelope | None:
        if self.paused:
            return None
        return self.step()

    def drain(self) -> tuple[LiveEnvelope, ...]:
        envelopes: list[LiveEnvelope] = []
        while envelope := self.step():
            envelopes.append(envelope)
        return tuple(envelopes)


def _window_metrics(
    events: list[NormalizedEvent],
    *,
    minutes: int,
    end_timestamp_s: float,
) -> RollingWindow:
    start_timestamp_s = (
        max(0.0, end_timestamp_s - minutes * 60)
        if minutes
        else 0.0
    )
    rows = [
        event
        for event in events
        if start_timestamp_s <= event.timestamp_s <= end_timestamp_s
    ]
    team_rows: dict[tuple[int, str], list[NormalizedEvent]] = defaultdict(list)
    for event in rows:
        team_rows[(event.team_id, event.team_name)].append(event)

    teams = tuple(
        TeamWindowMetrics(
            team_id=team_id,
            team_name=team_name,
            event_count=len(items),
            possession_count=len({item.possession_id for item in items}),
            shot_count=sum(item.event_type is EventType.SHOT for item in items),
            shot_xg=round(sum(item.shot_xg or 0.0 for item in items), 6),
        )
        for (team_id, team_name), items in team_rows.items()
    )
    return RollingWindow(
        minutes=minutes,
        start_timestamp_s=start_timestamp_s,
        end_timestamp_s=end_timestamp_s,
        event_count=len(rows),
        possession_count=len({item.possession_id for item in rows}),
        shot_count=sum(item.event_type is EventType.SHOT for item in rows),
        shot_xg=round(sum(item.shot_xg or 0.0 for item in rows), 6),
        teams=teams,
    )


def build_live_state(
    events: list[NormalizedEvent],
    *,
    sequence: int,
) -> LiveMatchState:
    """Build state using only events published through the requested sequence."""

    if not events:
        raise ValueError("live state requires at least one event")
    if not 0 <= sequence < len(events):
        raise ValueError("live state sequence is outside the event stream")
    published = events[: sequence + 1]
    current = published[-1]
    match_to_date = _window_metrics(
        published,
        minutes=0,
        end_timestamp_s=current.timestamp_s,
    )
    return LiveMatchState(
        match_id=current.match_id,
        sequence=sequence,
        timestamp_s=current.timestamp_s,
        period=current.period,
        minute=current.minute,
        second=current.second,
        current_possession_id=current.possession_id,
        current_possession_team_id=current.possession_team_id,
        current_possession_team_name=current.possession_team_name,
        match_to_date=match_to_date,
        windows=tuple(
            _window_metrics(
                published,
                minutes=minutes,
                end_timestamp_s=current.timestamp_s,
            )
            for minutes in (5, 10, 15)
        ),
    )
