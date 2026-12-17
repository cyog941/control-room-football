"""Development-only selection for a causal pitch-aware ball policy."""

from collections.abc import Mapping
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Literal

from pydantic import Field

from control_room_vision.assets import sha256_file
from control_room_vision.ball_policy_selection import (
    BallPolicyDevelopmentGrid,
    BallPolicyDevelopmentSource,
    BallPolicySelectionModel,
    BallPolicySequenceScore,
    score_ball_policy_development_sequence,
)
from control_room_vision.ball_spatial_filter import (
    filter_ball_candidates_to_pitch,
)
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.contracts import BoundingBox, ImageDetection
from control_room_vision.homography_import import GroundHomographySequence
from control_room_vision.spatial_ball_policy import CalibrationModelLineage


class SpatialBallPolicyDevelopmentSource(BallPolicyDevelopmentSource):
    """One labelled development sequence with calibration evidence."""

    video_path: str = Field(min_length=1)
    homographies_path: str = Field(min_length=1)


class SpatialBallPolicyDevelopmentGrid(BallPolicyDevelopmentGrid):
    """Finite temporal and pitch-boundary search space."""

    pitch_margins_m: tuple[float, ...] = Field(min_length=1)
    maximum_homography_ages_frames: tuple[int, ...] = Field(min_length=1)


class SpatialBallPolicyDevelopmentContract(BallPolicySelectionModel):
    """Frozen detector, calibration, sources, gates, and finite search grid."""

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
    calibration_lineage: CalibrationModelLineage
    minimum_calibration_sample_coverage: float = Field(ge=0, le=1)
    maximum_detections: int = Field(gt=0)
    sources: tuple[SpatialBallPolicyDevelopmentSource, ...] = Field(min_length=1)
    grid: SpatialBallPolicyDevelopmentGrid


class SpatialBallPolicyCandidate(BallPolicySelectionModel):
    """One pitch-aware causal policy candidate."""

    temporal_config: BallTemporalConfig
    pitch_margin_m: float = Field(ge=0)
    maximum_homography_age_frames: int = Field(ge=0)


class SpatialBallPolicyDevelopmentScore(BallPolicySelectionModel):
    """One policy candidate and all sequence-level development metrics."""

    policy: SpatialBallPolicyCandidate
    sequences: tuple[BallPolicySequenceScore, ...] = Field(min_length=1)


def build_spatial_ball_policy_grid(
    contract: SpatialBallPolicyDevelopmentContract,
) -> tuple[SpatialBallPolicyCandidate, ...]:
    """Expand the preregistered finite temporal and spatial search grid."""

    temporal_policies = tuple(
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
    if not temporal_policies:
        raise ValueError("development grid contains no valid temporal policies")
    return tuple(
        SpatialBallPolicyCandidate(
            temporal_config=temporal,
            pitch_margin_m=pitch_margin,
            maximum_homography_age_frames=homography_age,
        )
        for temporal, pitch_margin, homography_age in product(
            temporal_policies,
            contract.grid.pitch_margins_m,
            contract.grid.maximum_homography_ages_frames,
        )
    )


def validate_spatial_development_calibration(
    *,
    contract: SpatialBallPolicyDevelopmentContract,
    homographies: GroundHomographySequence,
    source_video_path: Path,
) -> float:
    """Verify exact calibration lineage and direct-sample coverage."""

    generation = homographies.generation
    if generation is None:
        raise ValueError("homography generation provenance is missing")
    expected = contract.calibration_lineage
    if homographies.provider != expected.provider:
        raise ValueError("calibration provider differs from development contract")
    if generation.source_video_sha256 != sha256_file(source_video_path):
        raise ValueError("calibration source video hash differs")
    if generation.calibration_checkout_commit != expected.checkout_commit:
        raise ValueError("calibration checkout commit differs")
    if generation.keypoint_weights_sha256 != expected.keypoint_weights_sha256:
        raise ValueError("calibration keypoint weights differ")
    if generation.line_weights_sha256 != expected.line_weights_sha256:
        raise ValueError("calibration line weights differ")
    if generation.frame_stride != expected.calibration_frame_stride:
        raise ValueError("calibration frame stride differs")
    expected_indices = {
        generation.start_frame + offset * generation.frame_stride
        for offset in range(generation.sample_count)
    }
    observed_indices = {
        projection.frame_index for projection in homographies.projections
    }
    if not observed_indices <= expected_indices:
        raise ValueError("calibration contains undeclared source frames")
    coverage = len(observed_indices) / generation.sample_count
    if coverage < contract.minimum_calibration_sample_coverage:
        raise ValueError("calibration sample coverage is below the frozen gate")
    return coverage


def score_spatial_ball_policy_development_sequence(
    *,
    sequence: str,
    frame_stride: int,
    candidates_by_frame: Mapping[int, tuple[ImageDetection, ...]],
    truth_by_frame: Mapping[int, tuple[BoundingBox, ...]],
    homographies: GroundHomographySequence,
    policy: SpatialBallPolicyCandidate,
    maximum_center_error_px: float,
) -> BallPolicySequenceScore:
    """Measure one causal pitch-aware policy on one development sequence."""

    filtered = filter_ball_candidates_to_pitch(
        candidates_by_frame,
        homographies,
        pitch_margin_m=policy.pitch_margin_m,
        maximum_homography_age_frames=(
            policy.maximum_homography_age_frames
        ),
    )
    return score_ball_policy_development_sequence(
        sequence=sequence,
        frame_stride=frame_stride,
        candidates_by_frame=filtered,
        truth_by_frame=truth_by_frame,
        temporal_config=policy.temporal_config,
        maximum_center_error_px=maximum_center_error_px,
    )


def select_robust_spatial_ball_policy(
    candidates: tuple[SpatialBallPolicyDevelopmentScore, ...],
    *,
    minimum_precision: float,
    minimum_recall: float,
) -> SpatialBallPolicyDevelopmentScore:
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
        raise ValueError(
            "no spatial ball policy passes every development sequence"
        )

    def rank(
        candidate: SpatialBallPolicyDevelopmentScore,
    ) -> tuple[float, ...]:
        policy = candidate.policy
        config = policy.temporal_config
        return (
            min(score.f1 for score in candidate.sequences),
            fmean(score.f1 for score in candidate.sequences),
            min(score.precision for score in candidate.sequences),
            min(score.recall for score in candidate.sequences),
            config.activation_threshold,
            config.continuation_threshold,
            -policy.pitch_margin_m,
            policy.maximum_homography_age_frames,
            -config.maximum_displacement_px_per_sample,
            -config.maximum_gap_samples,
        )

    return max(passing, key=rank)
