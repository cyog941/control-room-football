"""Conservative, inspectable coach-facing interpretations of replay evidence."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Literal

from control_room_vision.contracts import (
    BallEvidenceSource,
    ObjectClass,
    TrackFrame,
)
from pydantic import BaseModel, ConfigDict, Field


class CoachModel(BaseModel):
    """Immutable base for coach-facing API contracts."""

    model_config = ConfigDict(frozen=True)


class CoachState(StrEnum):
    """The one priority state published for a replay moment."""

    THREAT = "threat"
    OPPORTUNITY = "opportunity"
    BALANCED = "balanced"
    NO_RELIABLE_VIEW = "no_reliable_view"


class EvidenceStrength(StrEnum):
    """How much visible evidence supports the interpretation."""

    STRONG = "strong"
    LIMITED = "limited"
    INSUFFICIENT = "insufficient"


class CoachReviewMode(StrEnum):
    """Whether the current evidence supports action, monitoring, or neither."""

    ACT = "act"
    MONITOR = "monitor"
    WITHHELD = "withheld"


class CoachEvidence(CoachModel):
    """The measurements required to explain one coach insight."""

    frame_usable: bool
    visible_players: int = Field(ge=0)
    our_control_share: float | None = Field(default=None, ge=0, le=1)
    opponent_control_share: float | None = Field(default=None, ge=0, le=1)
    ball_evidence_source: Literal["observed", "forecast", "missing"]
    ball_evidence_age_frames: int = Field(ge=0, le=2)
    ball_evidence_reliability: float = Field(ge=0, le=1)


class CoachInsight(CoachModel):
    """Versioned, time-aligned coach interpretation."""

    schema_version: Literal["1.0"] = "1.0"
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    our_team_id: Literal[0, 1]
    state: CoachState
    headline: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    suggested_review: str | None = None
    tradeoff: str | None = None
    review_mode: CoachReviewMode
    evidence_strength: EvidenceStrength
    evidence: CoachEvidence


def _number(row: Mapping[str, object], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if 0 <= number <= 1 else None


def _visible_players(row: Mapping[str, object]) -> int:
    value = row.get("visible_players")
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _ball_evidence(
    frame: TrackFrame,
) -> tuple[
    Literal["observed", "forecast", "missing"],
    int,
    float,
]:
    balls = [
        item
        for item in frame.objects
        if item.object_class is ObjectClass.BALL
    ]
    observed = [
        item
        for item in balls
        if item.evidence_source is BallEvidenceSource.OBSERVED
    ]
    selected = max(
        observed or balls,
        key=lambda item: item.confidence,
        default=None,
    )
    if selected is None:
        return "missing", 0, 0
    return (
        selected.evidence_source.value,
        selected.evidence_age_frames,
        selected.evidence_reliability,
    )


def _withheld(
    frame: TrackFrame,
    *,
    our_team_id: Literal[0, 1],
    explanation: str,
    visible_players: int = 0,
) -> CoachInsight:
    ball_source, ball_age, ball_reliability = _ball_evidence(frame)
    return CoachInsight(
        frame_index=frame.frame_index,
        timestamp_s=frame.timestamp_s,
        our_team_id=our_team_id,
        state=CoachState.NO_RELIABLE_VIEW,
        headline="No reliable tactical view for this moment",
        explanation=explanation,
        review_mode=CoachReviewMode.WITHHELD,
        evidence_strength=EvidenceStrength.INSUFFICIENT,
        evidence=CoachEvidence(
            frame_usable=frame.quality.usable,
            visible_players=visible_players,
            our_control_share=None,
            opponent_control_share=None,
            ball_evidence_source=ball_source,
            ball_evidence_age_frames=ball_age,
            ball_evidence_reliability=ball_reliability,
        ),
    )


def derive_coach_insight(
    frame: TrackFrame,
    control: Mapping[str, object] | None,
    *,
    our_team_id: Literal[0, 1],
    mapping_validated: bool = True,
    team_validated: bool = True,
) -> CoachInsight:
    """Translate visible-area evidence into one conservative coaching prompt."""

    if not mapping_validated:
        return _withheld(
            frame,
            our_team_id=our_team_id,
            explanation=(
                "This camera map has not passed professional-footage validation."
            ),
        )
    if not team_validated:
        return _withheld(
            frame,
            our_team_id=our_team_id,
            explanation=(
                "Team separation has not passed professional-footage validation."
            ),
        )
    if not frame.quality.usable:
        return _withheld(
            frame,
            our_team_id=our_team_id,
            explanation="Pitch alignment is not reliable enough to interpret this moment.",
        )
    if control is None or control.get("available") is not True:
        return _withheld(
            frame,
            our_team_id=our_team_id,
            explanation="Not enough visible team information is available.",
            visible_players=_visible_players(control) if control is not None else 0,
        )

    team_zero = _number(control, "team_zero_control_share")
    team_one = _number(control, "team_one_control_share")
    if team_zero is None or team_one is None:
        return _withheld(
            frame,
            our_team_id=our_team_id,
            explanation="Visible-area control could not be calculated for this moment.",
            visible_players=_visible_players(control),
        )

    our_share, opponent_share = (
        (team_zero, team_one) if our_team_id == 0 else (team_one, team_zero)
    )
    visible_players = _visible_players(control)
    ball_source, ball_age, ball_reliability = _ball_evidence(frame)
    monitor_only = ball_source != BallEvidenceSource.OBSERVED.value
    strength = (
        EvidenceStrength.LIMITED
        if monitor_only
        else (
        EvidenceStrength.STRONG
        if visible_players >= 14
        else EvidenceStrength.LIMITED
        )
    )
    review_mode = (
        CoachReviewMode.MONITOR
        if monitor_only
        else CoachReviewMode.ACT
    )
    monitor_review = (
        "Monitor the next direct ball observation before changing the "
        "structure."
    )
    monitor_tradeoff = (
        "The ball position is estimated for this moment and may change on "
        "reacquisition."
    )
    evidence = CoachEvidence(
        frame_usable=True,
        visible_players=visible_players,
        our_control_share=our_share,
        opponent_control_share=opponent_share,
        ball_evidence_source=ball_source,
        ball_evidence_age_frames=ball_age,
        ball_evidence_reliability=ball_reliability,
    )

    if our_share <= 0.35:
        return CoachInsight(
            frame_index=frame.frame_index,
            timestamp_s=frame.timestamp_s,
            our_team_id=our_team_id,
            state=CoachState.THREAT,
            headline="Opponent can reach the visible space first",
            explanation=(
                "The opponent has the stronger arrival advantage across the visible area."
            ),
            suggested_review=(
                monitor_review
                if monitor_only
                else "Review team compactness before increasing pressure."
            ),
            tradeoff=(
                monitor_tradeoff
                if monitor_only
                else (
                    "More pressure may reduce protection behind the first "
                    "line."
                )
            ),
            review_mode=review_mode,
            evidence_strength=strength,
            evidence=evidence,
        )
    if our_share >= 0.65:
        return CoachInsight(
            frame_index=frame.frame_index,
            timestamp_s=frame.timestamp_s,
            our_team_id=our_team_id,
            state=CoachState.OPPORTUNITY,
            headline="Our team can reach the visible space first",
            explanation=(
                "Our team has the stronger arrival advantage across the visible area."
            ),
            suggested_review=(
                monitor_review
                if monitor_only
                else (
                    "Review whether the next progression has enough support "
                    "behind it."
                )
            ),
            tradeoff=(
                monitor_tradeoff
                if monitor_only
                else (
                    "Committing another player forward may weaken protection "
                    "behind the ball."
                )
            ),
            review_mode=review_mode,
            evidence_strength=strength,
            evidence=evidence,
        )
    return CoachInsight(
        frame_index=frame.frame_index,
        timestamp_s=frame.timestamp_s,
        our_team_id=our_team_id,
        state=CoachState.BALANCED,
        headline="Neither team controls the visible space clearly",
        explanation=(
            "Arrival times are balanced across the players currently visible."
        ),
        suggested_review=(
            monitor_review
            if monitor_only
            else "Hold the structure and review the next change in spacing."
        ),
        tradeoff=(
            monitor_tradeoff
            if monitor_only
            else "Forcing the action may create unnecessary transition risk."
        ),
        review_mode=review_mode,
        evidence_strength=strength,
        evidence=evidence,
    )
