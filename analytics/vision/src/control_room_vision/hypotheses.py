"""Deterministic, falsifiable pre-match hypothesis contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.frontier import RouteProfile
from control_room_vision.sustainable import (
    RouteLabel,
    SustainablePossessionEstimate,
)


class HypothesisModel(BaseModel):
    """Immutable match-plan boundary."""

    model_config = ConfigDict(frozen=True)


class HypothesisEvidence(HypothesisModel):
    """Measured and estimated support kept separate."""

    sample_size: int = Field(gt=0)
    estimated_xg_potential: float = Field(ge=0, le=1)
    estimated_defensive_exposure: float = Field(ge=0, le=1)
    observed_shot_rate: float = Field(ge=0, le=1)
    observed_danger_after_loss_rate: float = Field(ge=0, le=1)


class HypothesisFalsifier(HypothesisModel):
    """Live sample conditions that would weaken the hypothesis."""

    minimum_live_possessions: int = Field(gt=0)
    maximum_danger_after_loss_rate: float = Field(ge=0, le=1)
    minimum_shot_rate: float = Field(ge=0, le=1)


class MatchPlanHypothesis(HypothesisModel):
    """One draft hypothesis requiring analyst review."""

    schema_version: Literal["1.0"] = "1.0"
    hypothesis_id: str = Field(min_length=1)
    status: Literal["draft"] = "draft"
    opponent_name: str = Field(min_length=1)
    route: RouteLabel
    statement: str = Field(min_length=1)
    risk_ceiling: float = Field(gt=0, le=1)
    evidence: HypothesisEvidence
    falsifier: HypothesisFalsifier
    limitations: str = Field(min_length=1)


class HypothesisAssessment(HypothesisModel):
    """Measured live status for one pre-match route hypothesis."""

    schema_version: Literal["1.0"] = "1.0"
    hypothesis_id: str = Field(min_length=1)
    status: Literal["pending", "supported", "weakened"]
    route: RouteLabel
    live_possession_count: int = Field(ge=0)
    minimum_live_possessions: int = Field(gt=0)
    live_shot_rate: float = Field(ge=0, le=1)
    live_danger_after_loss_rate: float = Field(ge=0, le=1)
    supporting_possession_ids: tuple[int, ...]
    reasons: tuple[str, ...]


_ROUTE_LANGUAGE: dict[RouteLabel, str] = {
    "box_access": "Box-access possessions",
    "set_piece": "Set-piece possessions",
    "direct_progression": "Direct-progression possessions",
    "final_third_attack": "Final-third possessions",
    "circulation": "Circulation possessions",
}


def build_route_hypothesis(
    profiles: list[RouteProfile],
    *,
    max_exposure: float,
    minimum_live_possessions: int = 5,
    preferred_route: RouteLabel | None = None,
) -> MatchPlanHypothesis:
    """Create one evidence-backed hypothesis inside the analyst's risk limit."""

    if not 0 < max_exposure <= 1:
        raise ValueError("max exposure must be between zero and one")
    candidates = [
        profile
        for profile in profiles
        if profile.on_frontier
        and profile.mean_defensive_exposure_probability <= max_exposure
    ]
    if not candidates:
        if preferred_route is not None:
            raise ValueError("selected route does not fit the risk limit")
        raise ValueError("no efficient route fits the selected risk limit")
    if preferred_route is not None:
        selected = next(
            (
                profile
                for profile in candidates
                if profile.route == preferred_route
            ),
            None,
        )
        if selected is None:
            raise ValueError("selected route does not fit the risk limit")
    else:
        selected = max(
            candidates,
            key=lambda profile: profile.mean_estimated_xg_potential,
        )
    return _hypothesis_from_profile(
        selected,
        max_exposure=max_exposure,
        minimum_live_possessions=minimum_live_possessions,
    )


def _hypothesis_from_profile(
    selected: RouteProfile,
    *,
    max_exposure: float,
    minimum_live_possessions: int,
) -> MatchPlanHypothesis:
    """Build the immutable hypothesis contract for one selected route."""

    risk_percent = round(max_exposure * 100)
    return MatchPlanHypothesis(
        hypothesis_id=(
            f"{selected.opponent_name}:{selected.route}:{risk_percent}"
        ),
        opponent_name=selected.opponent_name,
        route=selected.route,
        statement=(
            f"{_ROUTE_LANGUAGE[selected.route]} should offer the strongest "
            f"sustainable attacking return inside the {risk_percent}% "
            "defensive-exposure ceiling."
        ),
        risk_ceiling=max_exposure,
        evidence=HypothesisEvidence(
            sample_size=selected.sample_size,
            estimated_xg_potential=selected.mean_estimated_xg_potential,
            estimated_defensive_exposure=(
                selected.mean_defensive_exposure_probability
            ),
            observed_shot_rate=selected.observed_shot_rate,
            observed_danger_after_loss_rate=(
                selected.observed_danger_after_loss_rate
            ),
        ),
        falsifier=HypothesisFalsifier(
            minimum_live_possessions=minimum_live_possessions,
            maximum_danger_after_loss_rate=min(
                1.0,
                selected.observed_danger_after_loss_rate + 0.1,
            ),
            minimum_shot_rate=selected.observed_shot_rate * 0.6,
        ),
        limitations=(
            "Draft deterministic hypothesis from sampled route evidence. "
            "An analyst must review and lock it before match use."
        ),
    )


def build_route_hypotheses(
    profiles: list[RouteProfile],
    *,
    max_exposure: float,
    minimum_live_possessions: int = 5,
    limit: int = 3,
) -> tuple[MatchPlanHypothesis, ...]:
    """Return ranked efficient route hypotheses inside the analyst limit."""

    if not 0 < max_exposure <= 1:
        raise ValueError("max exposure must be between zero and one")
    if not 1 <= limit <= 5:
        raise ValueError("hypothesis limit must be between one and five")
    candidates = sorted(
        (
            profile
            for profile in profiles
            if profile.on_frontier
            and profile.mean_defensive_exposure_probability <= max_exposure
        ),
        key=lambda profile: (
            -profile.mean_estimated_xg_potential,
            profile.mean_defensive_exposure_probability,
            profile.route,
        ),
    )
    if not candidates:
        raise ValueError("no efficient route fits the selected risk limit")
    return tuple(
        _hypothesis_from_profile(
            profile,
            max_exposure=max_exposure,
            minimum_live_possessions=minimum_live_possessions,
        )
        for profile in candidates[:limit]
    )


def monitor_route_hypothesis(
    hypothesis: MatchPlanHypothesis,
    estimates: list[SustainablePossessionEstimate],
) -> HypothesisAssessment:
    """Test a draft route hypothesis against completed live possessions."""

    observed = [
        estimate
        for estimate in estimates
        if estimate.route == hypothesis.route
        and estimate.opponent_name == hypothesis.opponent_name
    ]
    count = len(observed)
    shot_rate = (
        sum(item.realized_shot_count > 0 for item in observed) / count
        if count
        else 0.0
    )
    danger_rate = (
        sum(item.observed_danger_after_loss for item in observed) / count
        if count
        else 0.0
    )
    minimum = hypothesis.falsifier.minimum_live_possessions
    reasons: list[str] = []
    if count < minimum:
        status: Literal["pending", "supported", "weakened"] = "pending"
        reasons.append("minimum live sample not reached")
    else:
        if (
            danger_rate
            > hypothesis.falsifier.maximum_danger_after_loss_rate
        ):
            reasons.append("danger after loss above the review threshold")
        if shot_rate < hypothesis.falsifier.minimum_shot_rate:
            reasons.append("shot rate below the review threshold")
        status = "weakened" if reasons else "supported"
    return HypothesisAssessment(
        hypothesis_id=hypothesis.hypothesis_id,
        status=status,
        route=hypothesis.route,
        live_possession_count=count,
        minimum_live_possessions=minimum,
        live_shot_rate=shot_rate,
        live_danger_after_loss_rate=danger_rate,
        supporting_possession_ids=tuple(
            item.possession_id for item in observed
        ),
        reasons=tuple(reasons),
    )
