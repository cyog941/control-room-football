"""Provider-independent football event contracts."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EventModel(BaseModel):
    """Immutable event-data boundary."""

    model_config = ConfigDict(frozen=True)


class EventType(StrEnum):
    """Normalized action types used by the intelligence layer."""

    BALL_RECEIPT = "ball_receipt"
    BALL_RECOVERY = "ball_recovery"
    CARRY = "carry"
    CLEARANCE = "clearance"
    DISPOSSESSED = "dispossessed"
    DRIBBLE = "dribble"
    DUEL = "duel"
    FOUL_WON = "foul_won"
    INTERCEPTION = "interception"
    MISCONTROL = "miscontrol"
    PASS = "pass"
    PRESSURE = "pressure"
    SHOT = "shot"
    OTHER = "other"


class PitchLocation(EventModel):
    """Canonical 105x68-metre event location."""

    x: float = Field(ge=0, le=105)
    y: float = Field(ge=0, le=68)


class NormalizedEvent(EventModel):
    """One provider event normalized without losing source provenance."""

    schema_version: Literal["1.0"] = "1.0"
    provider: Literal["statsbomb_open_data"]
    match_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    index: int = Field(ge=1)
    period: int = Field(ge=1)
    minute: int = Field(ge=0)
    second: int = Field(ge=0, le=59)
    timestamp_s: float = Field(ge=0)
    team_id: int
    team_name: str = Field(min_length=1)
    player_id: int | None = None
    player_name: str | None = None
    possession_id: int = Field(ge=1)
    possession_team_id: int
    possession_team_name: str = Field(min_length=1)
    event_type: EventType
    source_type_name: str = Field(min_length=1)
    play_pattern: str = Field(min_length=1)
    location: PitchLocation | None = None
    end_location: PitchLocation | None = None
    outcome_name: str | None = None
    under_pressure: bool = False
    counterpress: bool = False
    is_set_piece: bool = False
    shot_assist: bool = False
    shot_xg: float | None = Field(default=None, ge=0, le=1)


class EventStream(EventModel):
    """Ordered normalized events for one match."""

    schema_version: Literal["1.0"] = "1.0"
    provider: Literal["statsbomb_open_data"] = "statsbomb_open_data"
    match_id: str = Field(min_length=1)
    events: tuple[NormalizedEvent, ...]
