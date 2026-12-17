"""Model-versus-annotation gate for spatial tactical evidence."""

from collections.abc import Mapping
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.contracts import TrackFrame
from control_room_vision.spatial_tactics import (
    AttackingDirection,
    SpatialTacticalState,
    derive_spatial_tactical_state,
)


class SpatialModelEvaluationModel(BaseModel):
    """Immutable contract for spatial-model verification."""

    model_config = ConfigDict(frozen=True)


class SpatialModelGate(SpatialModelEvaluationModel):
    """Explicit minimum evidence and agreement thresholds."""

    minimum_reference_states: int = Field(default=25, gt=0)
    minimum_reference_state_recall: float = Field(default=0.7, ge=0, le=1)
    minimum_possession_team_agreement: float = Field(
        default=0.8,
        ge=0,
        le=1,
    )
    maximum_attack_potential_mae: float = Field(default=0.15, ge=0, le=1)
    maximum_defensive_stability_mae: float = Field(default=0.15, ge=0, le=1)
    maximum_sustainable_threat_mae: float = Field(default=0.15, ge=0, le=1)


class SpatialModelEvaluation(SpatialModelEvaluationModel):
    """Coverage and agreement against professional spatial annotations."""

    schema_version: Literal["1.0"] = "1.0"
    evaluation: Literal["spatial_model_vs_reference"] = (
        "spatial_model_vs_reference"
    )
    source: Literal["model_vs_professional_annotation"] = (
        "model_vs_professional_annotation"
    )
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    model_run_id: str = Field(min_length=1)
    sequence: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    status: Literal["passed", "failed", "insufficient_reference"]
    gate: SpatialModelGate
    attacking_directions: dict[int, AttackingDirection]
    model_frame_count: int = Field(ge=0)
    reference_frame_count: int = Field(ge=0)
    overlapping_frame_count: int = Field(ge=0)
    reference_state_count: int = Field(ge=0)
    model_state_count: int = Field(ge=0)
    jointly_observed_state_count: int = Field(ge=0)
    possession_agreement_count: int = Field(ge=0)
    unsupported_model_state_count: int = Field(ge=0)
    reference_state_recall: float | None = Field(default=None, ge=0, le=1)
    possession_team_agreement: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    attack_potential_mae: float | None = Field(default=None, ge=0, le=1)
    defensive_stability_mae: float | None = Field(default=None, ge=0, le=1)
    sustainable_threat_mae: float | None = Field(default=None, ge=0, le=1)
    reasons: tuple[str, ...]
    limitations: tuple[str, ...]


def _states_by_frame(
    frames: list[TrackFrame],
    attacking_directions: Mapping[int, AttackingDirection],
) -> dict[int, SpatialTacticalState]:
    states: dict[int, SpatialTacticalState] = {}
    previous = None
    for frame in sorted(
        frames,
        key=lambda item: (item.frame_index, item.timestamp_s),
    ):
        state = derive_spatial_tactical_state(
            frame,
            previous,
            attacking_directions=attacking_directions,
        )
        if state is not None:
            states[frame.frame_index] = state
        previous = frame
    return states


def evaluate_spatial_model(
    model_frames: list[TrackFrame],
    reference_frames: list[TrackFrame],
    *,
    model_run_id: str,
    sequence: str,
    dataset_version: str,
    attacking_directions: Mapping[int, AttackingDirection],
    gate: SpatialModelGate,
) -> SpatialModelEvaluation:
    """Measure model-derived tactical states on identical reference frames."""

    if set(attacking_directions) != {0, 1}:
        raise ValueError("attacking directions are required for both teams")
    model_by_frame = {frame.frame_index: frame for frame in model_frames}
    reference_by_frame = {
        frame.frame_index: frame for frame in reference_frames
    }
    overlapping_indices = sorted(
        set(model_by_frame).intersection(reference_by_frame)
    )
    model_states = _states_by_frame(
        [model_by_frame[index] for index in overlapping_indices],
        attacking_directions,
    )
    reference_states = _states_by_frame(
        [reference_by_frame[index] for index in overlapping_indices],
        attacking_directions,
    )
    joint_indices = sorted(set(model_states).intersection(reference_states))
    agreement_indices = [
        index
        for index in joint_indices
        if (
            model_states[index].possession_team_id
            == reference_states[index].possession_team_id
        )
    ]
    reference_state_count = len(reference_states)
    joint_count = len(joint_indices)
    agreement_count = len(agreement_indices)
    recall = (
        joint_count / reference_state_count
        if reference_state_count
        else None
    )
    possession_agreement = (
        agreement_count / joint_count if joint_count else None
    )

    def mean_absolute_error(attribute: str) -> float | None:
        if not agreement_indices:
            return None
        return fmean(
            abs(
                float(getattr(model_states[index], attribute))
                - float(getattr(reference_states[index], attribute))
            )
            for index in agreement_indices
        )

    attack_mae = mean_absolute_error("attack_potential")
    stability_mae = mean_absolute_error("defensive_stability")
    sustainable_mae = mean_absolute_error("sustainable_threat")
    reasons: list[str] = []
    if reference_state_count < gate.minimum_reference_states:
        status: Literal[
            "passed",
            "failed",
            "insufficient_reference",
        ] = "insufficient_reference"
        reasons.append(
            f"reference_state_count_below_{gate.minimum_reference_states}"
        )
    else:
        if (
            recall is None
            or recall < gate.minimum_reference_state_recall
        ):
            reasons.append("reference_state_recall_below_threshold")
        if (
            possession_agreement is None
            or possession_agreement
            < gate.minimum_possession_team_agreement
        ):
            reasons.append("possession_team_agreement_below_threshold")
        if (
            attack_mae is None
            or attack_mae > gate.maximum_attack_potential_mae
        ):
            reasons.append("attack_potential_mae_above_threshold")
        if (
            stability_mae is None
            or stability_mae > gate.maximum_defensive_stability_mae
        ):
            reasons.append("defensive_stability_mae_above_threshold")
        if (
            sustainable_mae is None
            or sustainable_mae > gate.maximum_sustainable_threat_mae
        ):
            reasons.append("sustainable_threat_mae_above_threshold")
        status = "failed" if reasons else "passed"
    return SpatialModelEvaluation(
        model_run_id=model_run_id,
        sequence=sequence,
        dataset_version=dataset_version,
        status=status,
        gate=gate,
        attacking_directions=dict(attacking_directions),
        model_frame_count=len(model_frames),
        reference_frame_count=len(reference_frames),
        overlapping_frame_count=len(overlapping_indices),
        reference_state_count=reference_state_count,
        model_state_count=len(model_states),
        jointly_observed_state_count=joint_count,
        possession_agreement_count=agreement_count,
        unsupported_model_state_count=len(
            set(model_states).difference(reference_states)
        ),
        reference_state_recall=recall,
        possession_team_agreement=possession_agreement,
        attack_potential_mae=attack_mae,
        defensive_stability_mae=stability_mae,
        sustainable_threat_mae=sustainable_mae,
        reasons=tuple(reasons),
        limitations=(
            "This scores model-derived visible spatial proxies against "
            "professional annotations on identical frames; it is not xG.",
            "Metric error is calculated only where both sources agree on the "
            "visible possession team.",
            "A passing window does not establish performance across matches, "
            "camera systems, weather, kits, or stadiums.",
        ),
    )
