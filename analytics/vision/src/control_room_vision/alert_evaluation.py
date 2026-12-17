"""Chronological cross-match evaluation for tactical alert rules."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.alerts import (
    AlertType,
    defensive_block_change_alert,
    key_player_involvement_shift_alert,
    neutralization_confirmation_alert,
    press_bypass_alert,
    progression_route_shift_alert,
    set_piece_pattern_shift_alert,
    sterile_control_alert,
    transition_exposure_alert,
)
from control_room_vision.events import EventStream, NormalizedEvent
from control_room_vision.frontier import RouteProfile
from control_room_vision.hypotheses import (
    build_route_hypothesis,
    monitor_route_hypothesis,
)
from control_room_vision.live import build_live_state
from control_room_vision.possessions import build_possessions
from control_room_vision.sustainable import (
    RouteLabel,
    build_sustainable_estimates,
)

_ALERT_TYPES: tuple[AlertType, ...] = (
    "transition_exposure",
    "sterile_control",
    "progression_route_shift",
    "press_bypass",
    "neutralization_confirmation",
    "key_player_involvement_shift",
    "defensive_block_change",
    "set_piece_pattern_shift",
)


class EvaluationModel(BaseModel):
    """Immutable cross-match evaluation contract."""

    model_config = ConfigDict(frozen=True)


class AlertConditionEvidence(EvaluationModel):
    """First sampled evidence for one unique tactical condition."""

    alert_type: AlertType
    alert_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    minute: float = Field(ge=0)
    baseline: float
    current_value: float
    sample_size: int = Field(gt=0)
    supporting_possession_count: int = Field(gt=0)
    title: str = Field(min_length=1)


class TacticalAlertEvaluation(EvaluationModel):
    """Machine-readable evidence from one leakage-safe historical replay."""

    schema_version: Literal["1.1"] = "1.1"
    evaluation: Literal["chronological_cross_match_replay"] = "chronological_cross_match_replay"
    profile_run_id: str = Field(min_length=1)
    profile_match_ids: tuple[str, ...] = Field(min_length=1)
    profile_latest_match_date: date
    replay_run_id: str = Field(min_length=1)
    replay_match_id: str = Field(min_length=1)
    replay_match_date: date
    event_count: int = Field(gt=0)
    sample_every_events: int = Field(gt=0)
    hypothesis_route: RouteLabel
    scan_hits: dict[AlertType, int]
    unique_condition_counts: dict[AlertType, int]
    first_condition: dict[AlertType, AlertConditionEvidence]
    alert_types_absent: tuple[AlertType, ...]
    limitations: tuple[str, ...]


def evaluate_tactical_alerts(
    events: list[NormalizedEvent],
    profiles: list[RouteProfile],
    *,
    focus_team_name: str,
    profile_run_id: str,
    profile_match_ids: tuple[str, ...],
    profile_latest_match_date: date,
    replay_run_id: str,
    replay_match_id: str,
    replay_match_date: date,
    sample_every_events: int = 25,
    max_exposure: float = 0.2,
) -> TacticalAlertEvaluation:
    """Evaluate all alert families without using the target match in its plan."""

    if not events:
        raise ValueError("alert evaluation requires replay events")
    if sample_every_events <= 0:
        raise ValueError("sample interval must be positive")
    if replay_match_id in profile_match_ids:
        raise ValueError("profile includes replay match")
    if profile_latest_match_date >= replay_match_date:
        raise ValueError("profile must end before replay match")

    hypothesis = build_route_hypothesis(
        profiles,
        max_exposure=max_exposure,
    )
    conditions: dict[str, AlertConditionEvidence] = {}
    scan_hits: dict[AlertType, int] = {}
    sequences = list(range(0, len(events), sample_every_events))
    if sequences[-1] != len(events) - 1:
        sequences.append(len(events) - 1)

    for sequence in sequences:
        state = build_live_state(events, sequence=sequence)
        published = events[: sequence + 1]
        current_possession_id = published[-1].possession_id
        possessions = [
            possession
            for possession in build_possessions(
                EventStream(
                    match_id=published[0].match_id,
                    events=tuple(published),
                )
            )
            if possession.possession_id != current_possession_id
        ]
        assessment = monitor_route_hypothesis(
            hypothesis,
            build_sustainable_estimates(possessions),
        )
        cutoff = max(0.0, state.timestamp_s - 600.0)
        focus_possession_ids = tuple(
            possession.possession_id
            for possession in possessions
            if possession.team_name == focus_team_name and possession.end_timestamp_s >= cutoff
        )
        candidates = (
            transition_exposure_alert(
                hypothesis,
                assessment,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
            sterile_control_alert(
                state,
                focus_team_name=focus_team_name,
                supporting_possession_ids=focus_possession_ids,
            ),
            progression_route_shift_alert(
                possessions,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
            press_bypass_alert(
                possessions,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
            neutralization_confirmation_alert(
                possessions,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
            key_player_involvement_shift_alert(
                published,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
            defensive_block_change_alert(
                published,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
            set_piece_pattern_shift_alert(
                possessions,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
        )
        for alert in candidates:
            if alert is None:
                continue
            scan_hits[alert.alert_type] = scan_hits.get(alert.alert_type, 0) + 1
            conditions.setdefault(
                alert.alert_id,
                AlertConditionEvidence(
                    alert_type=alert.alert_type,
                    alert_id=alert.alert_id,
                    sequence=sequence,
                    minute=round(state.timestamp_s / 60.0, 2),
                    baseline=alert.baseline,
                    current_value=alert.current_value,
                    sample_size=alert.sample_size,
                    supporting_possession_count=len(alert.supporting_possession_ids),
                    title=alert.title,
                ),
            )

    first_condition: dict[AlertType, AlertConditionEvidence] = {}
    unique_condition_counts: dict[AlertType, int] = {}
    for alert_type in _ALERT_TYPES:
        matching = sorted(
            (
                condition
                for condition in conditions.values()
                if condition.alert_type == alert_type
            ),
            key=lambda item: (item.sequence, item.alert_id),
        )
        if matching:
            first_condition[alert_type] = matching[0]
            unique_condition_counts[alert_type] = len(matching)

    return TacticalAlertEvaluation(
        profile_run_id=profile_run_id,
        profile_match_ids=profile_match_ids,
        profile_latest_match_date=profile_latest_match_date,
        replay_run_id=replay_run_id,
        replay_match_id=replay_match_id,
        replay_match_date=replay_match_date,
        event_count=len(events),
        sample_every_events=sample_every_events,
        hypothesis_route=hypothesis.route,
        scan_hits=scan_hits,
        unique_condition_counts=unique_condition_counts,
        first_condition=first_condition,
        alert_types_absent=tuple(
            alert_type
            for alert_type in _ALERT_TYPES
            if alert_type not in first_condition
        ),
        limitations=(
            "Rules are sampled at the configured event interval, so shorter "
            "states between sampled sequences may be absent.",
            "Alert firing is not analyst precision; each condition still "
            "requires event or video review.",
            "The result evaluates deterministic replay behavior and does not "
            "establish causal tactical effects.",
        ),
    )
