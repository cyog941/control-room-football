"""Durable analyst decisions for replay alerts."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self, cast

from control_room_vision.alerts import AlertType, TacticalAlert
from control_room_vision.sustainable import RouteLabel
from pydantic import BaseModel, ConfigDict, Field


class DecisionModel(BaseModel):
    """Strict decision boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DecisionRequest(DecisionModel):
    """Analyst mutation tied to a verifiable replay alert."""

    status: Literal["confirmed", "dismissed", "pinned"]
    note: str = Field(default="", max_length=500)
    sequence: int = Field(ge=0)
    profile_run_id: str = Field(min_length=1)
    max_exposure: float = Field(gt=0, le=1)
    route: RouteLabel | None = None


class AnalystDecision(DecisionModel):
    """One persisted human judgement."""

    schema_version: Literal["1.0"] = "1.0"
    replay_id: str = Field(min_length=1)
    alert_id: str = Field(min_length=1)
    status: Literal["confirmed", "dismissed", "pinned"]
    note: str = Field(default="", max_length=500)
    sequence: int = Field(ge=0)
    decided_at: str = Field(min_length=1)
    alert: TacticalAlert | None = None

    @classmethod
    def from_request(
        cls,
        replay_id: str,
        alert_id: str,
        request: DecisionRequest,
        alert: TacticalAlert,
    ) -> Self:
        return cls(
            replay_id=replay_id,
            alert_id=alert_id,
            status=request.status,
            note=request.note,
            sequence=request.sequence,
            decided_at=datetime.now(UTC).isoformat(),
            alert=alert,
        )


_CONDITION_ID_PARTS: dict[AlertType, int] = {
    "transition_exposure": 4,
    "sterile_control": 2,
    "progression_route_shift": 3,
    "press_bypass": 2,
    "neutralization_confirmation": 2,
    "key_player_involvement_shift": 3,
    "defensive_block_change": 2,
    "set_piece_pattern_shift": 2,
}


def _condition_id(alert_id: str, alert_type: str) -> str:
    """Remove the retired trailing time bucket from a legacy alert ID."""

    parts = alert_id.split(":")
    if alert_type not in _CONDITION_ID_PARTS:
        return alert_id
    expected_parts = _CONDITION_ID_PARTS[alert_type]
    if len(parts) == expected_parts + 1 and parts[-1].isdigit():
        return ":".join(parts[:-1])
    return alert_id


def _normalize_decision(decision: AnalystDecision) -> AnalystDecision:
    alert_type: str = (
        decision.alert.alert_type
        if decision.alert is not None
        else decision.alert_id.split(":", 1)[0]
    )
    alert_id = _condition_id(decision.alert_id, alert_type)
    alert = decision.alert
    if alert is not None and alert.alert_id != alert_id:
        alert = alert.model_copy(update={"alert_id": alert_id})
    if alert_id == decision.alert_id and alert is decision.alert:
        return decision
    return decision.model_copy(
        update={
            "alert_id": alert_id,
            "alert": alert,
        }
    )


class DecisionStore:
    """Atomic JSON persistence scoped to one artifacts root."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _path(self, replay_id: str) -> Path:
        digest = hashlib.sha256(replay_id.encode()).hexdigest()
        return self.root / f"{digest}.json"

    def for_replay(self, replay_id: str) -> list[AnalystDecision]:
        path = self._path(replay_id)
        if not path.exists():
            return []
        payload: object = json.loads(path.read_text())
        if not isinstance(payload, list):
            raise ValueError("decision artifact must contain an array")
        normalized = [
            _normalize_decision(AnalystDecision.model_validate(item))
            for item in cast(list[object], payload)
        ]
        latest_by_condition: dict[str, AnalystDecision] = {}
        for decision in normalized:
            current = latest_by_condition.get(decision.alert_id)
            if current is None or (
                decision.decided_at,
                decision.sequence,
            ) > (
                current.decided_at,
                current.sequence,
            ):
                latest_by_condition[decision.alert_id] = decision
        return sorted(
            latest_by_condition.values(),
            key=lambda item: (item.sequence, item.alert_id),
        )

    def save(self, decision: AnalystDecision) -> AnalystDecision:
        decisions = [
            item
            for item in self.for_replay(decision.replay_id)
            if item.alert_id != decision.alert_id
        ]
        decisions.append(decision)
        decisions.sort(key=lambda item: (item.sequence, item.alert_id))
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(decision.replay_id)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                [item.model_dump(mode="json") for item in decisions],
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        temporary.replace(path)
        return decision
