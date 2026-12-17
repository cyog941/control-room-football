"""Evidence-backed tactical alerts with bounded attention cost."""

from collections import Counter
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.events import EventType, NormalizedEvent
from control_room_vision.hypotheses import (
    HypothesisAssessment,
    MatchPlanHypothesis,
)
from control_room_vision.live import LiveMatchState
from control_room_vision.possessions import PossessionSummary
from control_room_vision.sustainable import (
    RouteLabel,
    build_sustainable_estimates,
)

type AlertType = Literal[
    "progression_route_shift",
    "press_bypass",
    "sterile_control",
    "transition_exposure",
    "key_player_involvement_shift",
    "defensive_block_change",
    "neutralization_confirmation",
    "set_piece_pattern_shift",
]


class AlertModel(BaseModel):
    """Immutable boundary for a tactical review prompt."""

    model_config = ConfigDict(frozen=True)


class TacticalAlert(AlertModel):
    """One measured change requiring analyst review."""

    schema_version: Literal["1.0"] = "1.0"
    alert_id: str = Field(min_length=1)
    alert_type: AlertType
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    review_action: str = Field(min_length=1)
    priority: int = Field(ge=1, le=100)
    confidence: float = Field(ge=0, le=1)
    triggering_metric: str = Field(min_length=1)
    baseline: float
    current_value: float
    sample_size: int = Field(gt=0)
    supporting_possession_ids: tuple[int, ...] = Field(min_length=1)
    created_sequence: int = Field(ge=0)
    limitations: str = Field(min_length=1)


class AlertBudget:
    """Select a small, deterministic queue for matchday attention."""

    def __init__(self, *, max_active: int = 3) -> None:
        if not 1 <= max_active <= 3:
            raise ValueError("active alert budget must be between one and three")
        self.max_active = max_active

    def select(
        self,
        alerts: list[TacticalAlert],
    ) -> tuple[TacticalAlert, ...]:
        ranked = sorted(
            alerts,
            key=lambda item: (
                -item.priority,
                -item.confidence,
                -item.created_sequence,
                item.alert_id,
            ),
        )
        selected: list[TacticalAlert] = []
        seen_types: set[AlertType] = set()
        for alert in ranked:
            if alert.alert_type in seen_types:
                continue
            selected.append(alert)
            seen_types.add(alert.alert_type)
            if len(selected) == self.max_active:
                break
        return tuple(selected)


class AlertCooldown:
    """Suppress repeated alert types inside an explicit time window."""

    def __init__(self, *, cooldown_seconds: float) -> None:
        if cooldown_seconds <= 0:
            raise ValueError("alert cooldown must be positive")
        self.cooldown_seconds = cooldown_seconds
        self._last_published_at: dict[AlertType, float] = {}

    def accept(
        self,
        alert: TacticalAlert,
        *,
        timestamp_s: float,
    ) -> bool:
        if timestamp_s < 0:
            raise ValueError("alert timestamp cannot be negative")
        last_published = self._last_published_at.get(alert.alert_type)
        if (
            last_published is not None
            and timestamp_s - last_published < self.cooldown_seconds
        ):
            return False
        self._last_published_at[alert.alert_type] = timestamp_s
        return True


def transition_exposure_alert(
    hypothesis: MatchPlanHypothesis,
    assessment: HypothesisAssessment,
    *,
    sequence: int,
    timestamp_s: float,
) -> TacticalAlert | None:
    """Prompt review when danger after loss breaches the live plan limit."""

    if timestamp_s < 0:
        raise ValueError("alert timestamp cannot be negative")
    reason = "danger after loss above the review threshold"
    if assessment.status != "weakened" or reason not in assessment.reasons:
        return None
    return TacticalAlert(
        alert_id=f"transition_exposure:{hypothesis.hypothesis_id}",
        alert_type="transition_exposure",
        title="Transition exposure is above the plan limit",
        summary=(
            "Danger after completed route possessions has moved beyond the "
            "pre-match review threshold."
        ),
        review_action=(
            "Review the supporting losses and the protection behind the attack "
            "before changing the plan."
        ),
        priority=90,
        confidence=min(
            0.95,
            0.55 + assessment.live_possession_count * 0.04,
        ),
        triggering_metric="danger_after_loss_rate",
        baseline=(
            hypothesis.falsifier.maximum_danger_after_loss_rate
        ),
        current_value=assessment.live_danger_after_loss_rate,
        sample_size=assessment.live_possession_count,
        supporting_possession_ids=assessment.supporting_possession_ids,
        created_sequence=sequence,
        limitations=(
            "Completed event-data possessions only; off-ball rest-defence "
            "structure is not observed."
        ),
    )


def sterile_control_alert(
    state: LiveMatchState,
    *,
    focus_team_name: str,
    supporting_possession_ids: tuple[int, ...],
) -> TacticalAlert | None:
    """Prompt review after repeated 10-minute possession without a shot."""

    window = next(
        (item for item in state.windows if item.minutes == 10),
        None,
    )
    if window is None:
        return None
    team = next(
        (
            item
            for item in window.teams
            if item.team_name == focus_team_name
        ),
        None,
    )
    if (
        team is None
        or len(supporting_possession_ids) < 5
        or team.shot_count > 0
    ):
        return None
    sample_size = len(supporting_possession_ids)
    xg_per_possession = team.shot_xg / sample_size
    return TacticalAlert(
        alert_id=f"sterile_control:{state.match_id}",
        alert_type="sterile_control",
        title="Possession is not becoming threat",
        summary=(
            f"{focus_team_name} completed repeated possessions in the last "
            "10 minutes without producing a shot."
        ),
        review_action=(
            "Review whether circulation is moving the opponent or only "
            "preserving low-value possession."
        ),
        priority=60,
        confidence=min(0.9, 0.5 + sample_size * 0.04),
        triggering_metric="10m_shot_xg_per_possession",
        baseline=0.01,
        current_value=xg_per_possession,
        sample_size=sample_size,
        supporting_possession_ids=supporting_possession_ids,
        created_sequence=state.sequence,
        limitations=(
            "Event-data shot output only; spatial manipulation and off-ball "
            "movement are not measured."
        ),
    )


_ROUTE_LABELS: dict[RouteLabel, str] = {
    "box_access": "box access",
    "set_piece": "set pieces",
    "direct_progression": "direct progression",
    "final_third_attack": "final-third attacks",
    "circulation": "circulation",
}


def _opponent_samples(
    possessions: list[PossessionSummary],
    *,
    focus_team_name: str,
    timestamp_s: float,
    recent_window_s: float,
) -> tuple[str, list[PossessionSummary], list[PossessionSummary]] | None:
    opponents = [
        possession
        for possession in possessions
        if possession.team_name != focus_team_name
        and possession.end_timestamp_s <= timestamp_s
    ]
    if not opponents:
        return None
    opponent_name = opponents[-1].team_name
    cutoff = max(0.0, timestamp_s - recent_window_s)
    same_opponent = [
        possession
        for possession in opponents
        if possession.team_name == opponent_name
    ]
    baseline = [
        possession
        for possession in same_opponent
        if possession.end_timestamp_s < cutoff
    ]
    recent = [
        possession
        for possession in same_opponent
        if possession.end_timestamp_s >= cutoff
    ]
    return opponent_name, baseline, recent


def progression_route_shift_alert(
    possessions: list[PossessionSummary],
    *,
    focus_team_name: str,
    sequence: int,
    timestamp_s: float,
    recent_window_s: float = 600.0,
    minimum_sample: int = 5,
    minimum_share_change: float = 0.25,
) -> TacticalAlert | None:
    """Detect an opponent progression route gaining material live share."""

    samples = _opponent_samples(
        possessions,
        focus_team_name=focus_team_name,
        timestamp_s=timestamp_s,
        recent_window_s=recent_window_s,
    )
    if samples is None:
        return None
    opponent_name, baseline_possessions, recent_possessions = samples
    baseline = [
        estimate
        for estimate in build_sustainable_estimates(baseline_possessions)
        if estimate.route != "set_piece"
    ]
    recent = [
        estimate
        for estimate in build_sustainable_estimates(recent_possessions)
        if estimate.route != "set_piece"
    ]
    if len(baseline) < minimum_sample or len(recent) < minimum_sample:
        return None
    current_counts: Counter[RouteLabel] = Counter(
        item.route for item in recent
    )
    current_route, current_count = current_counts.most_common(1)[0]
    current_share = current_count / len(recent)
    baseline_share = (
        sum(item.route == current_route for item in baseline)
        / len(baseline)
    )
    share_change = current_share - baseline_share
    supporting = tuple(
        item.possession_id
        for item in recent
        if item.route == current_route
    )
    if (
        current_count < 3
        or current_share < 0.5
        or share_change < minimum_share_change
    ):
        return None
    route_language = _ROUTE_LABELS[current_route]
    return TacticalAlert(
        alert_id=(
            f"progression_route_shift:{opponent_name}:{current_route}"
        ),
        alert_type="progression_route_shift",
        title=(
            f"{opponent_name}'s possession route has shifted toward "
            f"{route_language}"
        ),
        summary=(
            f"{route_language.capitalize()} now accounts for "
            f"{current_share:.0%} of recent possessions, up "
            f"{share_change:.0%} against the earlier match sample."
        ),
        review_action=(
            "Review the supporting possessions to see whether the current "
            "defensive shape is opening that route."
        ),
        priority=80,
        confidence=min(
            0.95,
            0.55 + len(recent) * 0.03 + share_change * 0.15,
        ),
        triggering_metric=f"{current_route}_route_share",
        baseline=baseline_share,
        current_value=current_share,
        sample_size=len(recent),
        supporting_possession_ids=supporting,
        created_sequence=sequence,
        limitations=(
            "Event-data route proxy from completed opponent possessions; "
            "off-ball rotations and defensive assignments are not observed."
        ),
    )


def set_piece_pattern_shift_alert(
    possessions: list[PossessionSummary],
    *,
    focus_team_name: str,
    sequence: int,
    timestamp_s: float,
    recent_window_s: float = 600.0,
    minimum_sample: int = 5,
    minimum_share_change: float = 0.2,
) -> TacticalAlert | None:
    """Detect a material rise in opponent set-piece possession share."""

    samples = _opponent_samples(
        possessions,
        focus_team_name=focus_team_name,
        timestamp_s=timestamp_s,
        recent_window_s=recent_window_s,
    )
    if samples is None:
        return None
    opponent_name, baseline, recent = samples
    if len(baseline) < minimum_sample or len(recent) < minimum_sample:
        return None
    baseline_share = sum(item.set_piece for item in baseline) / len(baseline)
    recent_set_pieces = [
        possession for possession in recent if possession.set_piece
    ]
    current_share = len(recent_set_pieces) / len(recent)
    share_change = current_share - baseline_share
    if len(recent_set_pieces) < 2 or share_change < minimum_share_change:
        return None
    return TacticalAlert(
        alert_id=f"set_piece_pattern_shift:{opponent_name}",
        alert_type="set_piece_pattern_shift",
        title=f"{opponent_name}'s set-piece usage has increased",
        summary=(
            f"Set pieces have gained {share_change:.0%} of "
            f"{opponent_name}'s possession share against the earlier sample."
        ),
        review_action=(
            "Review the recent restarts for a repeated first or second action "
            "before adjusting the defensive assignment."
        ),
        priority=75,
        confidence=min(
            0.9,
            0.5 + len(recent_set_pieces) * 0.08 + share_change * 0.15,
        ),
        triggering_metric="opponent_set_piece_possession_share",
        baseline=baseline_share,
        current_value=current_share,
        sample_size=len(recent),
        supporting_possession_ids=tuple(
            possession.possession_id
            for possession in recent_set_pieces
        ),
        created_sequence=sequence,
        limitations=(
            "Event data identifies restart possessions but not delivery shape, "
            "marking assignment, or rehearsed off-ball movement."
        ),
    )


def press_bypass_alert(
    possessions: list[PossessionSummary],
    *,
    focus_team_name: str,
    sequence: int,
    timestamp_s: float,
    recent_window_s: float = 600.0,
    minimum_sample: int = 5,
    minimum_share_change: float = 0.2,
) -> TacticalAlert | None:
    """Detect pressured opponent possessions that still progress materially."""

    samples = _opponent_samples(
        possessions,
        focus_team_name=focus_team_name,
        timestamp_s=timestamp_s,
        recent_window_s=recent_window_s,
    )
    if samples is None:
        return None
    opponent_name, baseline, recent = samples
    if len(baseline) < minimum_sample or len(recent) < minimum_sample:
        return None

    def bypassed(possession: PossessionSummary) -> bool:
        progressed = (
            (possession.progression_m or 0.0) >= 35.0
            or possession.final_third_entry
            or possession.box_entry
        )
        return possession.under_pressure_rate >= 0.25 and progressed

    baseline_share = sum(bypassed(item) for item in baseline) / len(baseline)
    recent_bypasses = [item for item in recent if bypassed(item)]
    current_share = len(recent_bypasses) / len(recent)
    share_change = current_share - baseline_share
    if len(recent_bypasses) < 2 or share_change < minimum_share_change:
        return None
    return TacticalAlert(
        alert_id=f"press_bypass:{opponent_name}",
        alert_type="press_bypass",
        title=f"{opponent_name} are bypassing pressure more often",
        summary=(
            f"{current_share:.0%} of recent possessions absorbed pressure and "
            f"still progressed, up {share_change:.0%} from the earlier sample."
        ),
        review_action=(
            "Review the first line of engagement and the protection behind it "
            "before changing the pressing trigger."
        ),
        priority=85,
        confidence=min(
            0.95,
            0.55 + len(recent) * 0.03 + share_change * 0.15,
        ),
        triggering_metric="opponent_press_bypass_share",
        baseline=baseline_share,
        current_value=current_share,
        sample_size=len(recent),
        supporting_possession_ids=tuple(
            possession.possession_id
            for possession in recent_bypasses
        ),
        created_sequence=sequence,
        limitations=(
            "Event-data pressure and progression proxy only; pressing "
            "distances, off-ball cover, and player assignments are not observed."
        ),
    )


def neutralization_confirmation_alert(
    possessions: list[PossessionSummary],
    *,
    focus_team_name: str,
    sequence: int,
    timestamp_s: float,
    recent_window_s: float = 600.0,
    minimum_sample: int = 6,
    maximum_xg_per_possession: float = 0.02,
    maximum_box_entry_share: float = 0.2,
) -> TacticalAlert | None:
    """Confirm sustained suppression of opponent chance and box access."""

    samples = _opponent_samples(
        possessions,
        focus_team_name=focus_team_name,
        timestamp_s=timestamp_s,
        recent_window_s=recent_window_s,
    )
    if samples is None:
        return None
    opponent_name, _, recent = samples
    if len(recent) < minimum_sample:
        return None
    xg_per_possession = sum(item.realized_xg for item in recent) / len(recent)
    box_entries = [item for item in recent if item.box_entry]
    box_entry_share = len(box_entries) / len(recent)
    shot_count = sum(item.shot_count for item in recent)
    if (
        xg_per_possession > maximum_xg_per_possession
        or box_entry_share > maximum_box_entry_share
        or shot_count > 1
    ):
        return None
    return TacticalAlert(
        alert_id=f"neutralization_confirmation:{opponent_name}",
        alert_type="neutralization_confirmation",
        title=f"{opponent_name}'s threat remains contained",
        summary=(
            f"{opponent_name} have produced {xg_per_possession:.3f} xG per "
            f"possession with {len(box_entries)} box "
            f"{'entry' if len(box_entries) == 1 else 'entries'} in the recent "
            "sample."
        ),
        review_action=(
            "Keep the current defensive distances and review only if the next "
            "possessions break the limit."
        ),
        priority=40,
        confidence=min(0.9, 0.5 + len(recent) * 0.035),
        triggering_metric="opponent_xg_per_possession",
        baseline=maximum_xg_per_possession,
        current_value=xg_per_possession,
        sample_size=len(recent),
        supporting_possession_ids=tuple(
            possession.possession_id for possession in recent
        ),
        created_sequence=sequence,
        limitations=(
            "Completed event-data possessions only; off-ball defensive shape "
            "and unrecorded territorial pressure are not observed."
        ),
    )


def _same_half_opponent_events(
    events: list[NormalizedEvent],
    *,
    focus_team_name: str,
    timestamp_s: float,
    recent_window_s: float,
) -> tuple[str, list[NormalizedEvent], list[NormalizedEvent]] | None:
    published = [event for event in events if event.timestamp_s <= timestamp_s]
    if not published:
        return None
    current_period = published[-1].period
    opponent_events = [
        event
        for event in published
        if event.period == current_period
        and event.team_name != focus_team_name
    ]
    if not opponent_events:
        return None
    opponent_name = opponent_events[-1].team_name
    same_opponent = [
        event for event in opponent_events if event.team_name == opponent_name
    ]
    cutoff = max(0.0, timestamp_s - recent_window_s)
    baseline = [event for event in same_opponent if event.timestamp_s < cutoff]
    recent = [event for event in same_opponent if event.timestamp_s >= cutoff]
    return opponent_name, baseline, recent


def key_player_involvement_shift_alert(
    events: list[NormalizedEvent],
    *,
    focus_team_name: str,
    sequence: int,
    timestamp_s: float,
    recent_window_s: float = 600.0,
    minimum_actions: int = 8,
    minimum_share_change: float = 0.15,
    minimum_baseline_span_s: float = 180.0,
) -> TacticalAlert | None:
    """Detect a named opponent player's material change in action share."""

    samples = _same_half_opponent_events(
        events,
        focus_team_name=focus_team_name,
        timestamp_s=timestamp_s,
        recent_window_s=recent_window_s,
    )
    if samples is None:
        return None
    opponent_name, baseline_events, recent_events = samples
    baseline = [event for event in baseline_events if event.player_id is not None]
    recent = [event for event in recent_events if event.player_id is not None]
    if len(baseline) < minimum_actions or len(recent) < minimum_actions:
        return None
    if baseline[-1].timestamp_s - baseline[0].timestamp_s < minimum_baseline_span_s:
        return None
    baseline_counts = Counter(event.player_id for event in baseline)
    recent_counts = Counter(event.player_id for event in recent)
    names = {
        event.player_id: event.player_name
        for event in baseline + recent
        if event.player_id is not None and event.player_name is not None
    }
    candidates: list[tuple[float, int, float, float]] = []
    for player_id in baseline_counts.keys() | recent_counts.keys():
        if player_id is None or player_id not in names:
            continue
        baseline_share = baseline_counts[player_id] / len(baseline)
        current_share = recent_counts[player_id] / len(recent)
        share_change = current_share - baseline_share
        if (
            max(baseline_share, current_share) < 0.15
            or abs(share_change) < minimum_share_change
        ):
            continue
        candidates.append(
            (abs(share_change), player_id, baseline_share, current_share)
        )
    if not candidates:
        return None
    _, player_id, baseline_share, current_share = sorted(
        candidates,
        key=lambda item: (-item[0], item[1]),
    )[0]
    player_name = names[player_id]
    involved = [event for event in recent if event.player_id == player_id]
    supporting = tuple(
        dict.fromkeys(
            event.possession_id
            for event in (involved if involved else recent)
        )
    )
    direction = "risen" if current_share > baseline_share else "fallen"
    return TacticalAlert(
        alert_id=(
            f"key_player_involvement_shift:{opponent_name}:{player_id}"
        ),
        alert_type="key_player_involvement_shift",
        title=f"{player_name}'s involvement has {direction}",
        summary=(
            f"{player_name} accounts for {current_share:.0%} of "
            f"{opponent_name}'s recent recorded actions, compared with "
            f"{baseline_share:.0%} earlier in the half."
        ),
        review_action=(
            "Review whether the change reflects a role adjustment, reduced "
            "access, or a different progression route."
        ),
        priority=70,
        confidence=min(
            0.9,
            0.5 + len(recent) * 0.015
            + abs(current_share - baseline_share) * 0.2,
        ),
        triggering_metric="opponent_key_player_action_share",
        baseline=baseline_share,
        current_value=current_share,
        sample_size=len(recent),
        supporting_possession_ids=supporting,
        created_sequence=sequence,
        limitations=(
            "Named event involvement only; touches away from recorded actions, "
            "role changes, and substitution state are not modeled."
        ),
    )


_DEFENSIVE_ACTION_TYPES = {
    EventType.BALL_RECOVERY,
    EventType.DUEL,
    EventType.INTERCEPTION,
    EventType.PRESSURE,
}


def defensive_block_change_alert(
    events: list[NormalizedEvent],
    *,
    focus_team_name: str,
    sequence: int,
    timestamp_s: float,
    recent_window_s: float = 600.0,
    minimum_actions: int = 10,
    minimum_location_change_m: float = 12.0,
    minimum_baseline_span_s: float = 180.0,
) -> TacticalAlert | None:
    """Detect a same-half shift in opponent defensive-action locations."""

    samples = _same_half_opponent_events(
        events,
        focus_team_name=focus_team_name,
        timestamp_s=timestamp_s,
        recent_window_s=recent_window_s,
    )
    if samples is None:
        return None
    opponent_name, baseline_events, recent_events = samples

    def defensive_actions(
        sample: list[NormalizedEvent],
    ) -> list[NormalizedEvent]:
        return [
            event
            for event in sample
            if event.possession_team_name == focus_team_name
            and event.event_type in _DEFENSIVE_ACTION_TYPES
            and event.location is not None
        ]

    baseline = defensive_actions(baseline_events)
    recent = defensive_actions(recent_events)
    if len(baseline) < minimum_actions or len(recent) < minimum_actions:
        return None
    if baseline[-1].timestamp_s - baseline[0].timestamp_s < minimum_baseline_span_s:
        return None
    baseline_x = float(median(event.location.x for event in baseline if event.location))
    current_x = float(median(event.location.x for event in recent if event.location))
    location_change = current_x - baseline_x
    if abs(location_change) < minimum_location_change_m:
        return None
    supporting = tuple(
        dict.fromkeys(event.possession_id for event in recent)
    )
    direction = "higher" if location_change > 0 else "lower"
    return TacticalAlert(
        alert_id=f"defensive_block_change:{opponent_name}",
        alert_type="defensive_block_change",
        title=f"{opponent_name}'s defensive-action zone has shifted",
        summary=(
            f"The median recorded defensive-action location has moved "
            f"{abs(location_change):.1f} metres {direction} on the event-data "
            "pitch compared with the earlier sample."
        ),
        review_action=(
            "Review the supporting possessions to judge whether the block "
            "height or only the action locations have changed."
        ),
        priority=65,
        confidence=min(
            0.9,
            0.5 + len(recent) * 0.02 + abs(location_change) * 0.005,
        ),
        triggering_metric="opponent_defensive_action_x_m",
        baseline=baseline_x,
        current_value=current_x,
        sample_size=len(recent),
        supporting_possession_ids=supporting,
        created_sequence=sequence,
        limitations=(
            "Same-half event-location proxy only; it does not recover a full "
            "defensive line, formation, or off-camera player positions."
        ),
    )
