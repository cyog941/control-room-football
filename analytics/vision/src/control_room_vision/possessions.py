"""Transparent possession and immediate-transition features."""

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.events import (
    EventStream,
    EventType,
    NormalizedEvent,
    PitchLocation,
)


class PossessionModel(BaseModel):
    """Immutable intelligence-layer contract."""

    model_config = ConfigDict(frozen=True)


class PossessionSummary(PossessionModel):
    """Measured attacking outcome and defensive exposure for one possession."""

    schema_version: Literal["1.0"] = "1.0"
    match_id: str = Field(min_length=1)
    possession_id: int = Field(ge=1)
    period: int = Field(ge=1)
    team_id: int
    team_name: str = Field(min_length=1)
    opponent_id: int | None = None
    opponent_name: str | None = None
    start_timestamp_s: float = Field(ge=0)
    end_timestamp_s: float = Field(ge=0)
    duration_s: float = Field(ge=0)
    start_x: float | None = Field(default=None, ge=0, le=105)
    end_x: float | None = Field(default=None, ge=0, le=105)
    max_x: float | None = Field(default=None, ge=0, le=105)
    progression_m: float | None = None
    action_count: int = Field(ge=0)
    pass_count: int = Field(ge=0)
    carry_count: int = Field(ge=0)
    under_pressure_rate: float = Field(ge=0, le=1)
    set_piece: bool
    final_third_entry: bool
    box_entry: bool
    shot_count: int = Field(ge=0)
    realized_xg: float = Field(ge=0)
    opponent_transition_progress_m: float = Field(ge=0)
    opponent_dangerous_state_after_loss: bool
    xg_against_within_transition: float = Field(ge=0)


_ATTACKING_ACTIONS = {
    EventType.BALL_RECEIPT,
    EventType.CARRY,
    EventType.DRIBBLE,
    EventType.PASS,
    EventType.SHOT,
}
_FINAL_THIRD_X = 70.0
_BOX_X = 89.25
_BOX_Y_MIN = 15.3
_BOX_Y_MAX = 52.7


def _locations(events: list[NormalizedEvent]) -> list[PitchLocation]:
    locations: list[PitchLocation] = []
    for event in events:
        if event.location is not None:
            locations.append(event.location)
        if event.end_location is not None:
            locations.append(event.end_location)
    return locations


def _is_box_location(location: PitchLocation) -> bool:
    return (
        location.x >= _BOX_X
        and _BOX_Y_MIN <= location.y <= _BOX_Y_MAX
    )


def _first_location(events: list[NormalizedEvent]) -> PitchLocation | None:
    for event in events:
        if event.location is not None:
            return event.location
        if event.end_location is not None:
            return event.end_location
    return None


def _last_location(events: list[NormalizedEvent]) -> PitchLocation | None:
    for event in reversed(events):
        if event.end_location is not None:
            return event.end_location
        if event.location is not None:
            return event.location
    return None


def build_possessions(
    stream: EventStream,
    *,
    transition_window_s: float = 10.0,
) -> list[PossessionSummary]:
    """Aggregate provider events and measure the opponent response after loss."""

    if transition_window_s <= 0:
        raise ValueError("transition_window_s must be positive")
    grouped: dict[int, list[NormalizedEvent]] = defaultdict(list)
    for event in stream.events:
        grouped[event.possession_id].append(event)
    ordered = [
        sorted(events, key=lambda item: item.index)
        for _, events in sorted(
            grouped.items(),
            key=lambda item: min(event.index for event in item[1]),
        )
    ]

    summaries: list[PossessionSummary] = []
    for position, all_events in enumerate(ordered):
        first = all_events[0]
        attacking = [
            event
            for event in all_events
            if event.team_id == first.possession_team_id
            and event.event_type in _ATTACKING_ACTIONS
        ]
        locations = _locations(attacking)
        start_location = _first_location(attacking)
        end_location = _last_location(attacking)
        start_time = min(event.timestamp_s for event in all_events)
        end_time = max(event.timestamp_s for event in all_events)
        next_events = ordered[position + 1] if position + 1 < len(ordered) else []
        opponent_transition = [
            event
            for event in next_events
            if event.possession_team_id != first.possession_team_id
            and event.team_id == event.possession_team_id
            and event.timestamp_s <= end_time + transition_window_s
        ]
        transition_locations = _locations(opponent_transition)
        transition_start = _first_location(opponent_transition)
        transition_max_x = max(
            (location.x for location in transition_locations),
            default=transition_start.x if transition_start is not None else 0.0,
        )
        transition_progress = (
            max(0.0, transition_max_x - transition_start.x)
            if transition_start is not None
            else 0.0
        )
        transition_shots = [
            event for event in opponent_transition if event.event_type is EventType.SHOT
        ]
        opponent_danger = (
            any(location.x >= _FINAL_THIRD_X for location in transition_locations)
            or any(_is_box_location(location) for location in transition_locations)
            or bool(transition_shots)
        )
        opponent_id = (
            next_events[0].possession_team_id
            if next_events
            and next_events[0].possession_team_id != first.possession_team_id
            else None
        )
        opponent_name = (
            next_events[0].possession_team_name if opponent_id is not None else None
        )
        action_count = len(attacking)
        summaries.append(
            PossessionSummary(
                match_id=stream.match_id,
                possession_id=first.possession_id,
                period=first.period,
                team_id=first.possession_team_id,
                team_name=first.possession_team_name,
                opponent_id=opponent_id,
                opponent_name=opponent_name,
                start_timestamp_s=start_time,
                end_timestamp_s=end_time,
                duration_s=max(0.0, end_time - start_time),
                start_x=start_location.x if start_location is not None else None,
                end_x=end_location.x if end_location is not None else None,
                max_x=max((location.x for location in locations), default=None),
                progression_m=(
                    end_location.x - start_location.x
                    if start_location is not None and end_location is not None
                    else None
                ),
                action_count=action_count,
                pass_count=sum(
                    event.event_type is EventType.PASS for event in attacking
                ),
                carry_count=sum(
                    event.event_type is EventType.CARRY for event in attacking
                ),
                under_pressure_rate=(
                    sum(event.under_pressure for event in attacking) / action_count
                    if action_count
                    else 0.0
                ),
                set_piece=any(event.is_set_piece for event in all_events),
                final_third_entry=any(
                    location.x >= _FINAL_THIRD_X for location in locations
                ),
                box_entry=any(_is_box_location(location) for location in locations),
                shot_count=sum(
                    event.event_type is EventType.SHOT for event in attacking
                ),
                realized_xg=sum(event.shot_xg or 0.0 for event in attacking),
                opponent_transition_progress_m=transition_progress,
                opponent_dangerous_state_after_loss=opponent_danger,
                xg_against_within_transition=sum(
                    event.shot_xg or 0.0 for event in transition_shots
                ),
            )
        )
    return summaries
