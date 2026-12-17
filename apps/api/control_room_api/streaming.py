"""Versioned WebSocket envelopes for deterministic replay delivery."""

from datetime import UTC, datetime
from typing import Any, Literal, Self

from control_room_vision.alerts import (
    AlertBudget,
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
from control_room_vision.hypotheses import (
    MatchPlanHypothesis,
    monitor_route_hypothesis,
)
from control_room_vision.live import build_live_state
from control_room_vision.possessions import build_possessions
from control_room_vision.sustainable import build_sustainable_estimates
from pydantic import BaseModel, ConfigDict, Field


class StreamEnvelope(BaseModel):
    """One ordered, reconnect-safe replay transport message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    kind: Literal[
        "replay.frame",
        "replay.completed",
        "replay.heartbeat",
    ]
    match_id: str = Field(min_length=1)
    replay_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    server_timestamp: str = Field(min_length=1)
    payload: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        kind: Literal[
            "replay.frame",
            "replay.completed",
            "replay.heartbeat",
        ],
        match_id: str,
        replay_id: str,
        sequence: int,
        timestamp_s: float,
        payload: dict[str, Any],
    ) -> Self:
        """Create an envelope with an explicit delivery timestamp."""

        return cls(
            kind=kind,
            match_id=match_id,
            replay_id=replay_id,
            sequence=sequence,
            timestamp_s=timestamp_s,
            server_timestamp=datetime.now(UTC).isoformat(),
            payload=payload,
        )


def build_stream_frame_payload(
    events: list[NormalizedEvent],
    *,
    sequence: int,
    hypothesis: MatchPlanHypothesis,
    focus_team_name: str,
) -> dict[str, Any]:
    """Compute one stream frame without repeating shared live-state work."""

    state = build_live_state(events, sequence=sequence)
    published = events[: sequence + 1]
    current_possession_id = published[-1].possession_id
    summaries = [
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
        build_sustainable_estimates(summaries),
    )
    cutoff = max(0.0, state.timestamp_s - 600.0)
    focus_possession_ids = tuple(
        possession.possession_id
        for possession in summaries
        if possession.team_name == focus_team_name
        and possession.end_timestamp_s >= cutoff
    )
    candidates = [
        alert
        for alert in (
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
                summaries,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
            press_bypass_alert(
                summaries,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
            neutralization_confirmation_alert(
                summaries,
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
                summaries,
                focus_team_name=focus_team_name,
                sequence=sequence,
                timestamp_s=state.timestamp_s,
            ),
        )
        if alert is not None
    ]
    alerts = AlertBudget(max_active=3).select(candidates)
    return {
        "event": events[sequence].model_dump(mode="json"),
        "state": state.model_dump(mode="json"),
        "hypothesis_status": {
            "sequence": sequence,
            "timestamp_s": state.timestamp_s,
            "hypothesis": hypothesis.model_dump(mode="json"),
            "assessment": assessment.model_dump(mode="json"),
        },
        "alerts": [
            alert.model_dump(mode="json")
            for alert in alerts
        ],
    }
