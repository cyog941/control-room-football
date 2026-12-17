"""Professional-annotation evaluation for transparent spatial tactics."""

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.contracts import ObjectClass
from control_room_vision.gamestate import (
    GameStateSequence,
    build_reference_track_frames,
)
from control_room_vision.spatial_tactics import (
    AttackingDirection,
    SpatialTacticalState,
    SpatialTacticalTrend,
    derive_spatial_tactical_state,
    summarize_spatial_trend,
)


class SpatialEvaluationModel(BaseModel):
    """Immutable professional-reference evaluation boundary."""

    model_config = ConfigDict(frozen=True)


class SpatialReferenceEvaluation(SpatialEvaluationModel):
    """Machine-readable coverage and trend evidence from annotated video."""

    schema_version: Literal["1.0"] = "1.0"
    evaluation: Literal["spatial_tactical_reference"] = "spatial_tactical_reference"
    source: Literal["professional_annotation_ground_truth"] = (
        "professional_annotation_ground_truth"
    )
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    sequence: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    fps: float = Field(gt=0)
    team_zero_label: Literal["left", "right"]
    team_zero_attacking_direction: AttackingDirection
    reference_frame_count: int = Field(ge=0)
    ball_frame_count: int = Field(ge=0)
    tactical_state_count: int = Field(ge=0)
    possession_state_counts: dict[int, int]
    trends: dict[int, SpatialTacticalTrend]
    teams_without_trend: tuple[Literal[0, 1], ...]
    limitations: tuple[str, ...]


def evaluate_spatial_reference(
    sequence: GameStateSequence,
    *,
    fps: float,
    source_width: int,
    source_height: int,
    team_zero_label: Literal["left", "right"],
    team_zero_attacking_direction: AttackingDirection,
) -> SpatialReferenceEvaluation:
    """Run visible attacking/stability rules on authoritative annotations."""

    frames = build_reference_track_frames(
        sequence,
        fps=fps,
        source_width=source_width,
        source_height=source_height,
        team_zero_label=team_zero_label,
    )
    directions: dict[int, AttackingDirection] = {
        0: team_zero_attacking_direction,
        1: -team_zero_attacking_direction,
    }
    states: list[SpatialTacticalState] = []
    previous = None
    for frame in frames:
        state = derive_spatial_tactical_state(
            frame,
            previous,
            attacking_directions=directions,
        )
        if state is not None:
            states.append(state)
        previous = frame
    trends = {
        team_id: trend
        for team_id in (0, 1)
        if (
            trend := summarize_spatial_trend(
                states,
                team_id=team_id,
            )
        )
        is not None
    }
    counts: Counter[int] = Counter(
        item.possession_team_id for item in states
    )
    return SpatialReferenceEvaluation(
        sequence=sequence.name,
        dataset_version=sequence.version,
        fps=fps,
        team_zero_label=team_zero_label,
        team_zero_attacking_direction=team_zero_attacking_direction,
        reference_frame_count=len(frames),
        ball_frame_count=sum(
            any(
                item.object_class is ObjectClass.BALL
                for item in frame.objects
            )
            for frame in frames
        ),
        tactical_state_count=len(states),
        possession_state_counts=dict(counts),
        trends=trends,
        teams_without_trend=tuple(
            team_id for team_id in (0, 1) if team_id not in trends
        ),
        limitations=(
            "This validates tactical-rule behavior on professional ground-truth "
            "annotations; it is not model accuracy.",
            "Possession is a nearest-visible-player proxy within four metres.",
            "Attack potential is a transparent spatial index, not xG.",
            "Rest-defence stability uses visible players only and cannot recover "
            "off-camera structure.",
        ),
    )
