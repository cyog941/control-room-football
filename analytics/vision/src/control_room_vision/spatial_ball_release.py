"""Release-gated product integration for a pitch-aware ball policy."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from control_room_vision.assets import sha256_file
from control_room_vision.ball_inference import (
    BallTilePredictor,
    infer_full_frame_ball_candidates,
)
from control_room_vision.ball_policy import (
    BallPolicyGateEvidence,
    authorize_ball_policy_test,
)
from control_room_vision.ball_replacement import replace_ball_detections
from control_room_vision.ball_spatial_filter import (
    filter_ball_candidates_to_pitch,
)
from control_room_vision.ball_tracking import (
    BallTemporalConfig,
    track_ball_candidates,
)
from control_room_vision.contracts import ImageDetection, TrackFrame
from control_room_vision.homography_import import GroundHomographySequence
from control_room_vision.spatial_ball_policy import (
    SpatialBallFilterPolicy,
    SpatialBallPolicyLineage,
    SpatialBallPolicyModel,
    validate_spatial_ball_policy_lineage,
)
from control_room_vision.video import iter_frames


class SpatialBallPolicyGateEvidence(BallPolicyGateEvidence):
    """Held-out result with the frozen pitch-boundary policy attached."""

    policy_mode: Literal[
        "pitch_aware_causal_constant_velocity",
        (
            "pitch_aware_causal_constant_velocity_"
            "with_confident_reacquisition"
        ),
    ]
    spatial_filter_policy: SpatialBallFilterPolicy


class SpatialBallReleaseLineage(SpatialBallPolicyModel):
    """All unchanged evidence required to publish a spatial ball layer."""

    policy: SpatialBallPolicyLineage
    qualification_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    test_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    test_evidence: SpatialBallPolicyGateEvidence


def validate_spatial_ball_release_lineage(
    *,
    contract_path: Path,
    training_evidence_path: Path,
    development_evidence_path: Path,
    checkpoint_path: Path,
    qualification_evidence_path: Path,
    qualification_evidence_sha256: str,
    test_evidence_path: Path,
    test_evidence_sha256: str,
) -> SpatialBallReleaseLineage:
    """Require unchanged development, qualification, and passing test evidence."""

    if not test_evidence_path.is_file():
        raise FileNotFoundError(f"test evidence is missing: {test_evidence_path}")
    if sha256_file(test_evidence_path) != test_evidence_sha256:
        raise ValueError("test evidence hash differs")
    policy = validate_spatial_ball_policy_lineage(
        contract_path=contract_path,
        training_evidence_path=training_evidence_path,
        checkpoint_path=checkpoint_path,
        development_evidence_path=development_evidence_path,
    )
    authorized = authorize_ball_policy_test(
        contract_path=contract_path,
        training_evidence_path=training_evidence_path,
        checkpoint_path=checkpoint_path,
        qualification_evidence_path=qualification_evidence_path,
        qualification_evidence_sha256=qualification_evidence_sha256,
    )
    if authorized != policy.ball_policy:
        raise ValueError("spatial and qualification policy lineage differ")
    qualification = SpatialBallPolicyGateEvidence.model_validate_json(
        qualification_evidence_path.read_text()
    )
    if qualification.phase != "validation":
        raise ValueError("qualification evidence is not a validation gate")
    if (
        qualification.spatial_filter_policy
        != policy.contract.spatial_filter_policy
    ):
        raise ValueError("qualification spatial filter differs from policy")
    if (
        qualification.full_frame_metrics.precision
        < qualification.minimum_full_frame_precision
        or qualification.full_frame_metrics.recall
        < qualification.minimum_full_frame_recall
    ):
        raise ValueError("qualification metrics do not pass the frozen gate")
    evidence = SpatialBallPolicyGateEvidence.model_validate_json(
        test_evidence_path.read_text()
    )
    if evidence.phase != "test":
        raise ValueError("spatial ball evidence is not a held-out test")
    if evidence.status != "passed" or evidence.reasons:
        raise ValueError("spatial ball policy did not pass the release gate")
    if (
        evidence.full_frame_metrics.precision
        < evidence.minimum_full_frame_precision
        or evidence.full_frame_metrics.recall
        < evidence.minimum_full_frame_recall
    ):
        raise ValueError("test metrics do not pass the frozen release gate")
    if (
        evidence.full_frame_metrics.threshold
        != evidence.temporal_config.activation_threshold
    ):
        raise ValueError("test metric threshold differs from spatial policy")
    if evidence.experiment_id != policy.ball_policy.experiment_id:
        raise ValueError("test experiment differs from spatial policy")
    if evidence.contract_sha256 != policy.ball_policy.contract_sha256:
        raise ValueError("test contract hash differs from spatial policy")
    if (
        evidence.training_evidence_sha256
        != policy.ball_policy.training_evidence_sha256
    ):
        raise ValueError("test training evidence differs from spatial policy")
    if evidence.checkpoint_sha256 != policy.ball_policy.checkpoint_sha256:
        raise ValueError("test checkpoint differs from spatial policy")
    if evidence.sequence != policy.ball_policy.test_sequence:
        raise ValueError("test sequence differs from spatial policy")
    if evidence.candidate_floor != policy.ball_policy.candidate_floor:
        raise ValueError("test candidate floor differs from spatial policy")
    if evidence.temporal_config != policy.ball_policy.temporal_config:
        raise ValueError("test temporal policy differs from spatial policy")
    if evidence.spatial_filter_policy != policy.contract.spatial_filter_policy:
        raise ValueError("test spatial filter differs from spatial policy")
    gate = policy.ball_policy.release_gate
    if (
        evidence.frame_stride != gate.frame_stride
        or evidence.maximum_center_error_px != gate.maximum_center_error_px
        or evidence.minimum_full_frame_precision
        != gate.minimum_full_frame_precision
        or evidence.minimum_full_frame_recall
        != gate.minimum_full_frame_recall
    ):
        raise ValueError("test gate differs from spatial policy")
    return SpatialBallReleaseLineage(
        policy=policy,
        qualification_evidence_sha256=qualification_evidence_sha256,
        test_evidence_sha256=test_evidence_sha256,
        test_evidence=evidence,
    )


def replace_spatial_ball_track_window(
    *,
    frames: list[TrackFrame],
    video_path: Path,
    predictor: BallTilePredictor,
    tile_size: int,
    candidate_floor: float,
    temporal_config: BallTemporalConfig,
    homographies: GroundHomographySequence,
    spatial_filter_policy: SpatialBallFilterPolicy,
) -> list[TrackFrame]:
    """Replace only ball tracks using the frozen pitch-aware causal policy."""

    if not frames:
        return []
    if candidate_floor > temporal_config.continuation_threshold:
        raise ValueError("candidate floor exceeds continuation threshold")
    by_index = {frame.frame_index: frame for frame in frames}
    if len(by_index) != len(frames):
        raise ValueError("track window contains duplicate frame indices")
    target_indices = set(by_index)
    final_index = max(target_indices)
    candidates: dict[int, tuple[ImageDetection, ...]] = {}
    for video_frame in iter_frames(video_path):
        if video_frame.index > final_index:
            break
        track_frame = by_index.get(video_frame.index)
        if track_frame is None:
            continue
        height, width = video_frame.image.shape[:2]
        if (width, height) != (
            track_frame.source_width,
            track_frame.source_height,
        ):
            raise ValueError(
                "video dimensions differ from persisted tracks at frame "
                f"{video_frame.index}"
            )
        candidates[video_frame.index] = infer_full_frame_ball_candidates(
            video_frame.image,
            predictor=predictor,
            tile_size=tile_size,
            confidence_threshold=candidate_floor,
        )
    missing = sorted(target_indices - candidates.keys())
    if missing:
        rendered = ", ".join(str(frame_index) for frame_index in missing)
        raise ValueError(f"video is missing requested frames: {rendered}")
    spatial_candidates = filter_ball_candidates_to_pitch(
        candidates,
        homographies,
        pitch_margin_m=spatial_filter_policy.pitch_margin_m,
        maximum_homography_age_frames=(
            spatial_filter_policy.maximum_homography_age_frames
        ),
    )
    detections = track_ball_candidates(
        spatial_candidates,
        config=temporal_config,
    )
    return replace_ball_detections(
        frames,
        detections_by_frame=detections,
    )
