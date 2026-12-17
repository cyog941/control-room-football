"""Robust development-only selection for a causal ball policy."""

import gzip
import json
from collections.abc import Mapping
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.ball_threshold import evaluate_ball_threshold
from control_room_vision.ball_tracking import (
    BallTemporalConfig,
    track_ball_candidates,
)
from control_room_vision.contracts import BoundingBox, ImageDetection


class BallPolicySelectionModel(BaseModel):
    """Immutable base for policy-selection evidence."""

    model_config = ConfigDict(frozen=True)


class BallPolicySequenceScore(BallPolicySelectionModel):
    """One candidate policy measured on one development sequence."""

    sequence: str = Field(min_length=1)
    frame_stride: int = Field(ge=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)


class BallPolicyDevelopmentSource(BallPolicySelectionModel):
    """One declared labelled source used only for policy development."""

    sequence: str = Field(min_length=1)
    labels_path: str = Field(min_length=1)
    frames_root: str = Field(min_length=1)
    first_source_frame: int = Field(ge=1)
    frame_count: int = Field(ge=1)
    frame_stride: int = Field(ge=1)


class BallCandidateCache(BallPolicySelectionModel):
    """Compressed, hash-bound detector candidates for policy iteration."""

    schema_version: Literal["1.0"] = "1.0"
    sequence: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_floor: float = Field(ge=0, le=1)
    tile_size: int = Field(gt=0)
    maximum_detections: int = Field(default=50, gt=0)
    source_frame_indices: tuple[int, ...] = Field(min_length=1)
    candidates_by_frame: dict[int, tuple[ImageDetection, ...]]


class BallPolicyDevelopmentGrid(BallPolicySelectionModel):
    """Finite causal-policy search space frozen before selection."""

    activation_thresholds: tuple[float, ...] = Field(min_length=1)
    continuation_thresholds: tuple[float, ...] = Field(min_length=1)
    maximum_displacements_px_per_sample: tuple[float, ...] = Field(min_length=1)
    maximum_gap_samples: tuple[int, ...] = Field(min_length=1)


class BallPolicyDevelopmentContract(BallPolicySelectionModel):
    """Auditable inputs and objective for one development policy search."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: str = Field(min_length=1)
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_evidence_path: str = Field(min_length=1)
    training_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_floor: float = Field(ge=0, le=1)
    tile_size: int = Field(gt=0)
    maximum_center_error_px: float = Field(ge=0)
    minimum_precision: float = Field(ge=0, le=1)
    minimum_recall: float = Field(ge=0, le=1)
    nominal_frame_step: int = Field(ge=1)
    continuity_weight: float = Field(ge=0)
    use_velocity: bool
    sources: tuple[BallPolicyDevelopmentSource, ...] = Field(min_length=1)
    grid: BallPolicyDevelopmentGrid


class BallPolicyDevelopmentScore(BallPolicySelectionModel):
    """One frozen policy candidate and all its development results."""

    temporal_config: BallTemporalConfig
    sequences: tuple[BallPolicySequenceScore, ...] = Field(min_length=1)


def write_ball_candidate_cache(
    cache: BallCandidateCache,
    path: Path,
) -> None:
    """Persist candidate evidence once without silently replacing it."""

    if path.exists():
        raise FileExistsError(f"ball candidate cache already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "xt", encoding="utf-8") as output:
        json.dump(cache.model_dump(mode="json"), output, sort_keys=True)
        output.write("\n")


def read_ball_candidate_cache(path: Path) -> BallCandidateCache:
    """Load one compressed candidate artifact through its strict schema."""

    with gzip.open(path, "rt", encoding="utf-8") as source:
        return BallCandidateCache.model_validate(json.load(source))


def development_source_frame_indices(
    source: BallPolicyDevelopmentSource,
) -> tuple[int, ...]:
    """Return the declared one-based image-file indices without rebasing."""

    return tuple(
        range(
            source.first_source_frame,
            source.first_source_frame + source.frame_count,
            source.frame_stride,
        )
    )


def build_ball_policy_grid(
    contract: BallPolicyDevelopmentContract,
) -> tuple[BallTemporalConfig, ...]:
    """Expand the frozen finite grid, excluding impossible threshold pairs."""

    policies = tuple(
        BallTemporalConfig(
            activation_threshold=activation,
            continuation_threshold=continuation,
            maximum_displacement_px_per_sample=displacement,
            nominal_frame_step=contract.nominal_frame_step,
            maximum_gap_samples=gap,
            continuity_weight=contract.continuity_weight,
            use_velocity=contract.use_velocity,
        )
        for activation, continuation, displacement, gap in product(
            contract.grid.activation_thresholds,
            contract.grid.continuation_thresholds,
            contract.grid.maximum_displacements_px_per_sample,
            contract.grid.maximum_gap_samples,
        )
        if continuation <= activation
    )
    if not policies:
        raise ValueError("development grid contains no valid temporal policies")
    return policies


def score_ball_policy_development_sequence(
    *,
    sequence: str,
    frame_stride: int,
    candidates_by_frame: Mapping[int, tuple[ImageDetection, ...]],
    truth_by_frame: Mapping[int, tuple[BoundingBox, ...]],
    temporal_config: BallTemporalConfig,
    maximum_center_error_px: float,
) -> BallPolicySequenceScore:
    """Measure one causal policy candidate on one development sequence."""

    metrics = evaluate_ball_threshold(
        predictions_by_frame=track_ball_candidates(
            candidates_by_frame,
            config=temporal_config,
        ),
        truth_by_frame=truth_by_frame,
        threshold=0,
        maximum_center_error_px=maximum_center_error_px,
    )
    return BallPolicySequenceScore(
        sequence=sequence,
        frame_stride=frame_stride,
        precision=metrics.precision,
        recall=metrics.recall,
        f1=metrics.f1,
    )


def select_robust_ball_policy(
    candidates: tuple[BallPolicyDevelopmentScore, ...],
    *,
    minimum_precision: float,
    minimum_recall: float,
) -> BallPolicyDevelopmentScore:
    """Maximize worst-sequence F1 after every sequence passes both gates."""

    passing = tuple(
        candidate
        for candidate in candidates
        if all(
            score.precision >= minimum_precision
            and score.recall >= minimum_recall
            for score in candidate.sequences
        )
    )
    if not passing:
        raise ValueError("no temporal policy passes every development sequence")

    def rank(candidate: BallPolicyDevelopmentScore) -> tuple[float, ...]:
        config = candidate.temporal_config
        return (
            min(score.f1 for score in candidate.sequences),
            fmean(score.f1 for score in candidate.sequences),
            min(score.precision for score in candidate.sequences),
            min(score.recall for score in candidate.sequences),
            config.activation_threshold,
            config.continuation_threshold,
            -config.maximum_displacement_px_per_sample,
            -config.maximum_gap_samples,
        )

    return max(passing, key=rank)
