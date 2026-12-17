"""Deterministic halftime brief from analyst-approved alert evidence."""

from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from control_room_api.decisions import AnalystDecision

type BriefSectionId = Literal[
    "what_is_working",
    "what_changed",
    "primary_risk",
    "possible_responses",
]


class BriefModel(BaseModel):
    """Immutable halftime-report boundary."""

    model_config = ConfigDict(frozen=True)


class HalftimeBriefItem(BriefModel):
    """One analyst-approved review with full evidence traceability."""

    alert_id: str = Field(min_length=1)
    alert_type: str = Field(min_length=1)
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    review_action: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    supporting_possession_ids: tuple[int, ...] = Field(min_length=1)
    limitations: str = Field(min_length=1)
    decision_status: Literal["confirmed", "pinned"]
    note: str


class HalftimeBriefSection(BriefModel):
    """One concise coaching question."""

    section_id: BriefSectionId
    title: str = Field(min_length=1)
    items: tuple[HalftimeBriefItem, ...] = Field(min_length=1)


class HalftimeBrief(BriefModel):
    """Approved replay evidence organized for halftime review."""

    schema_version: Literal["1.0"] = "1.0"
    replay_id: str = Field(min_length=1)
    approved_evidence_count: int = Field(ge=0)
    dismissed_evidence_count: int = Field(ge=0)
    sections: tuple[HalftimeBriefSection, ...]
    limitations: str = Field(min_length=1)


_SECTION_BY_ALERT: dict[str, BriefSectionId] = {
    "neutralization_confirmation": "what_is_working",
    "progression_route_shift": "what_changed",
    "defensive_block_change": "what_changed",
    "key_player_involvement_shift": "what_changed",
    "press_bypass": "primary_risk",
    "transition_exposure": "primary_risk",
    "sterile_control": "possible_responses",
    "set_piece_pattern_shift": "possible_responses",
}

_SECTION_TITLES: dict[BriefSectionId, str] = {
    "what_is_working": "What is working",
    "what_changed": "What changed",
    "primary_risk": "Primary risk",
    "possible_responses": "Possible responses",
}

_SECTION_ORDER: tuple[BriefSectionId, ...] = (
    "what_is_working",
    "what_changed",
    "primary_risk",
    "possible_responses",
)


def build_halftime_brief(
    replay_id: str,
    decisions: list[AnalystDecision],
) -> HalftimeBrief:
    """Organize confirmed and pinned evidence, excluding dismissals."""

    grouped: dict[BriefSectionId, list[HalftimeBriefItem]] = {
        section_id: [] for section_id in _SECTION_ORDER
    }
    approved = [
        decision
        for decision in decisions
        if decision.status in ("confirmed", "pinned")
        and decision.alert is not None
    ]
    for decision in approved:
        alert = decision.alert
        if alert is None:  # Narrow the optional legacy schema for type checkers.
            continue
        section_id = _SECTION_BY_ALERT.get(
            alert.alert_type,
            "what_changed",
        )
        grouped[section_id].append(
            HalftimeBriefItem(
                alert_id=alert.alert_id,
                alert_type=alert.alert_type,
                title=alert.title,
                summary=alert.summary,
                review_action=alert.review_action,
                confidence=alert.confidence,
                supporting_possession_ids=(
                    alert.supporting_possession_ids
                ),
                limitations=alert.limitations,
                decision_status=cast(
                    Literal["confirmed", "pinned"],
                    decision.status,
                ),
                note=decision.note,
            )
        )
    sections = tuple(
        HalftimeBriefSection(
            section_id=section_id,
            title=_SECTION_TITLES[section_id],
            items=tuple(grouped[section_id]),
        )
        for section_id in _SECTION_ORDER
        if grouped[section_id]
    )
    return HalftimeBrief(
        replay_id=replay_id,
        approved_evidence_count=len(approved),
        dismissed_evidence_count=sum(
            decision.status == "dismissed" for decision in decisions
        ),
        sections=sections,
        limitations=(
            "Historical event-replay brief from analyst-approved evidence. "
            "It does not replace staff judgement or include unobserved off-ball "
            "structure."
        ),
    )
