"""Release lineage for pitch-aware causal ball selection."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.assets import sha256_file
from control_room_vision.ball_policy import (
    BallPolicyExperimentContract,
    BallPolicyLineage,
    validate_ball_policy_lineage,
)
from control_room_vision.ball_spatial_filter import (
    filter_ball_candidates_to_pitch,
)
from control_room_vision.ball_threshold import (
    BallThresholdMetrics,
    evaluate_ball_threshold,
)
from control_room_vision.ball_tracking import track_ball_candidates
from control_room_vision.contracts import BoundingBox, ImageDetection
from control_room_vision.homography_import import GroundHomographySequence


class SpatialBallPolicyModel(BaseModel):
    """Immutable base for pitch-aware ball policy evidence."""

    model_config = ConfigDict(frozen=True)


class CalibrationModelLineage(SpatialBallPolicyModel):
    """Exact external calibration model used by the spatial filter."""

    provider: str = Field(min_length=1)
    checkout_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    keypoint_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    line_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_frame_stride: int = Field(ge=1)


class SpatialBallFilterPolicy(SpatialBallPolicyModel):
    """Frozen fail-open pitch boundary used before temporal selection."""

    pitch_margin_m: float = Field(ge=0)
    maximum_homography_age_frames: int = Field(ge=0)
    missing_calibration_policy: Literal["preserve_candidates"]
    minimum_calibration_sample_coverage: float = Field(ge=0, le=1)


class SpatialBallDevelopmentSelectionEvidence(SpatialBallPolicyModel):
    """Public development result frozen into a qualification contract."""

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class SpatialBallPolicyExperimentContract(BallPolicyExperimentContract):
    """Base detector policy plus calibration lineage and spatial behavior."""

    maximum_detections: int = Field(default=50, gt=0)
    tile_size: int = Field(default=640, gt=0)
    calibration_lineage: CalibrationModelLineage
    spatial_filter_policy: SpatialBallFilterPolicy
    development_selection_evidence: (
        SpatialBallDevelopmentSelectionEvidence | None
    ) = None


class SpatialBallPolicyLineage(SpatialBallPolicyModel):
    """Verified frozen inputs used by qualification and one-shot testing."""

    contract: SpatialBallPolicyExperimentContract
    ball_policy: BallPolicyLineage


def validate_spatial_ball_policy_lineage(
    *,
    contract_path: Path,
    training_evidence_path: Path,
    checkpoint_path: Path,
    development_evidence_path: Path | None = None,
) -> SpatialBallPolicyLineage:
    """Verify detector lineage while requiring the spatial contract fields."""

    contract = SpatialBallPolicyExperimentContract.model_validate_json(
        contract_path.read_text()
    )
    ball_policy = validate_ball_policy_lineage(
        contract_path=contract_path,
        training_evidence_path=training_evidence_path,
        checkpoint_path=checkpoint_path,
    )
    if ball_policy.experiment_id != contract.experiment_id:
        raise ValueError("spatial contract experiment differs from ball lineage")
    expected_development = contract.development_selection_evidence
    if expected_development is not None:
        if development_evidence_path is None:
            raise ValueError("frozen development evidence is required")
        if not development_evidence_path.is_file():
            raise FileNotFoundError(
                f"development evidence is missing: {development_evidence_path}"
            )
        if (
            sha256_file(development_evidence_path)
            != expected_development.sha256
        ):
            raise ValueError("development evidence hash differs")
    return SpatialBallPolicyLineage(
        contract=contract,
        ball_policy=ball_policy,
    )


def validate_spatial_calibration_evidence(
    *,
    lineage: SpatialBallPolicyLineage,
    homographies: GroundHomographySequence,
    source_video_path: Path,
) -> float:
    """Verify calibration provenance and return direct sample coverage."""

    generation = homographies.generation
    if generation is None:
        raise ValueError("homography generation provenance is missing")
    expected = lineage.contract.calibration_lineage
    if homographies.provider != expected.provider:
        raise ValueError("calibration provider differs from spatial contract")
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
    minimum = (
        lineage.contract.spatial_filter_policy
        .minimum_calibration_sample_coverage
    )
    if coverage < minimum:
        raise ValueError("calibration sample coverage is below the frozen gate")
    return coverage


def evaluate_spatial_ball_policy_candidates(
    *,
    lineage: SpatialBallPolicyLineage,
    phase: Literal["validation", "test"],
    sequence: str,
    candidates_by_frame: Mapping[int, tuple[ImageDetection, ...]],
    truth_by_frame: Mapping[int, tuple[BoundingBox, ...]],
    homographies: GroundHomographySequence,
) -> BallThresholdMetrics:
    """Measure the frozen spatial filter and tracker on one declared gate."""

    gate = (
        lineage.ball_policy.validation_gate
        if phase == "validation"
        else lineage.ball_policy.release_gate
    )
    if sequence != gate.sequence:
        raise ValueError("sequence differs from frozen spatial policy gate")
    spatial = lineage.contract.spatial_filter_policy
    filtered = filter_ball_candidates_to_pitch(
        candidates_by_frame,
        homographies,
        pitch_margin_m=spatial.pitch_margin_m,
        maximum_homography_age_frames=(
            spatial.maximum_homography_age_frames
        ),
    )
    predictions = track_ball_candidates(
        filtered,
        config=lineage.ball_policy.temporal_config,
    )
    return evaluate_ball_threshold(
        predictions_by_frame=predictions,
        truth_by_frame=truth_by_frame,
        threshold=0,
        maximum_center_error_px=gate.maximum_center_error_px,
    )
