"""StatsBomb Open Data adapter."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from control_room_vision.events import (
    EventStream,
    EventType,
    NormalizedEvent,
    PitchLocation,
)


class _RawModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _RawName(_RawModel):
    id: int
    name: str


class _RawAction(_RawModel):
    end_location: tuple[float, ...] | None = None
    outcome: _RawName | None = None


class _RawPass(_RawAction):
    shot_assist: bool = False


class _RawShot(_RawAction):
    statsbomb_xg: float


class _RawEvent(_RawModel):
    id: str
    index: int
    period: int
    timestamp: str
    minute: int
    second: int
    type: _RawName
    possession: int
    possession_team: _RawName
    play_pattern: _RawName
    team: _RawName
    player: _RawName | None = None
    location: tuple[float, ...] | None = None
    under_pressure: bool = False
    counterpress: bool = False
    pass_: _RawPass | None = Field(default=None, alias="pass")
    carry: _RawAction | None = None
    shot: _RawShot | None = None
    dribble: _RawAction | None = None
    duel: _RawAction | None = None
    ball_receipt: _RawAction | None = None

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


_TYPE_MAP = {
    "Ball Receipt*": EventType.BALL_RECEIPT,
    "Ball Recovery": EventType.BALL_RECOVERY,
    "Carry": EventType.CARRY,
    "Clearance": EventType.CLEARANCE,
    "Dispossessed": EventType.DISPOSSESSED,
    "Dribble": EventType.DRIBBLE,
    "Duel": EventType.DUEL,
    "Foul Won": EventType.FOUL_WON,
    "Interception": EventType.INTERCEPTION,
    "Miscontrol": EventType.MISCONTROL,
    "Pass": EventType.PASS,
    "Pressure": EventType.PRESSURE,
    "Shot": EventType.SHOT,
}

_SET_PIECE_PATTERNS = {
    "From Corner",
    "From Free Kick",
}


def _location(values: tuple[float, ...] | None) -> PitchLocation | None:
    if values is None or len(values) < 2:
        return None
    source_x, source_y = values[:2]
    if not (0 <= source_x <= 120 and 0 <= source_y <= 80):
        return None
    return PitchLocation(x=source_x * 105 / 120, y=source_y * 68 / 80)


def _seconds_with_fraction(timestamp: str, fallback: int) -> float:
    try:
        return float(timestamp.rsplit(":", maxsplit=1)[-1])
    except ValueError:
        return float(fallback)


def _action(raw: _RawEvent) -> _RawAction | None:
    return (
        raw.pass_
        or raw.carry
        or raw.shot
        or raw.dribble
        or raw.duel
        or raw.ball_receipt
    )


def read_statsbomb_events(path: Path, *, match_id: str) -> EventStream:
    """Normalize one StatsBomb Open Data event JSON file."""

    raw_events = TypeAdapter(list[_RawEvent]).validate_json(path.read_text())
    events: list[NormalizedEvent] = []
    for raw in raw_events:
        action = _action(raw)
        events.append(
            NormalizedEvent(
                provider="statsbomb_open_data",
                match_id=match_id,
                event_id=raw.id,
                index=raw.index,
                period=raw.period,
                minute=raw.minute,
                second=raw.second,
                timestamp_s=(
                    raw.minute * 60
                    + _seconds_with_fraction(raw.timestamp, raw.second)
                ),
                team_id=raw.team.id,
                team_name=raw.team.name,
                player_id=raw.player.id if raw.player is not None else None,
                player_name=raw.player.name if raw.player is not None else None,
                possession_id=raw.possession,
                possession_team_id=raw.possession_team.id,
                possession_team_name=raw.possession_team.name,
                event_type=_TYPE_MAP.get(raw.type.name, EventType.OTHER),
                source_type_name=raw.type.name,
                play_pattern=raw.play_pattern.name,
                location=_location(raw.location),
                end_location=_location(
                    action.end_location if action is not None else None
                ),
                outcome_name=(
                    action.outcome.name
                    if action is not None and action.outcome is not None
                    else None
                ),
                under_pressure=raw.under_pressure,
                counterpress=raw.counterpress,
                is_set_piece=raw.play_pattern.name in _SET_PIECE_PATTERNS,
                shot_assist=raw.pass_.shot_assist if raw.pass_ is not None else False,
                shot_xg=raw.shot.statsbomb_xg if raw.shot is not None else None,
            )
        )
    return EventStream(
        match_id=match_id,
        events=tuple(sorted(events, key=lambda item: item.index)),
    )
