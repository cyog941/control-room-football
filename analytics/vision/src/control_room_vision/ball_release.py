"""Release gate and track-layer integration for the validated ball detector."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.assets import sha256_file
from control_room_vision.ball_evaluation import BallTestEvidence
from control_room_vision.ball_inference import (
    BallTilePredictor,
    infer_full_frame_ball,
    infer_full_frame_ball_candidates,
)
from control_room_vision.ball_policy import BallPolicyGateEvidence
from control_room_vision.ball_replacement import replace_ball_detections
from control_room_vision.ball_tracking import (
    BallTemporalConfig,
    track_ball_candidates,
)
from control_room_vision.contracts import ImageDetection, TrackFrame
from control_room_vision.video import iter_frames


class BallReleaseContract(BaseModel):
    """Passing evidence required before replacing a product ball layer."""

    model_config = ConfigDict(frozen=True)

    test_run_id: str = Field(min_length=1)
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    frozen_threshold: float = Field(ge=0, le=1)
    tile_size: int = Field(gt=0)
    test_sequences: tuple[str, ...] = Field(min_length=1)
    temporal_config: BallTemporalConfig | None = None


def validate_ball_release_contract(
    *,
    test_evidence_path: Path,
    checkpoint_path: Path,
    policy_tile_size: int = 640,
) -> BallReleaseContract:
    """Reject integration unless the unchanged held-out gate passed."""

    raw_evidence = test_evidence_path.read_text()
    payload = json.loads(raw_evidence)
    if "phase" in payload and "experiment_id" in payload:
        policy_evidence = BallPolicyGateEvidence.model_validate(payload)
        if policy_evidence.phase != "test":
            raise ValueError("ball policy evidence is not a held-out test")
        if policy_evidence.status != "passed" or policy_evidence.reasons:
            raise ValueError("ball detector did not pass the held-out release gate")
        if (
            policy_evidence.full_frame_metrics.threshold
            != policy_evidence.temporal_config.activation_threshold
        ):
            raise ValueError("policy metric threshold differs from temporal policy")
        checkpoint_sha256 = sha256_file(checkpoint_path)
        if checkpoint_sha256 != policy_evidence.checkpoint_sha256:
            raise ValueError("checkpoint hash differs from held-out test evidence")
        return BallReleaseContract(
            test_run_id=policy_evidence.run_id,
            checkpoint_path=str(checkpoint_path),
            checkpoint_sha256=checkpoint_sha256,
            frozen_threshold=(
                policy_evidence.temporal_config.activation_threshold
            ),
            tile_size=policy_tile_size,
            test_sequences=(policy_evidence.sequence,),
            temporal_config=policy_evidence.temporal_config,
        )

    evidence = BallTestEvidence.model_validate_json(raw_evidence)
    if evidence.status != "passed" or evidence.reasons:
        raise ValueError("ball detector did not pass the held-out release gate")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != evidence.checkpoint_sha256:
        raise ValueError("checkpoint hash differs from held-out test evidence")
    return BallReleaseContract(
        test_run_id=evidence.run_id,
        checkpoint_path=str(checkpoint_path),
        checkpoint_sha256=checkpoint_sha256,
        frozen_threshold=evidence.full_frame_metrics.threshold,
        tile_size=evidence.tile_size,
        test_sequences=evidence.test_sequences,
        temporal_config=evidence.temporal_config,
    )


def replace_ball_track_window(
    *,
    frames: list[TrackFrame],
    video_path: Path,
    predictor: BallTilePredictor,
    tile_size: int,
    confidence_threshold: float,
    temporal_config: BallTemporalConfig | None = None,
) -> list[TrackFrame]:
    """Infer requested source frames and replace only their persisted ball layer."""

    if not frames:
        return []
    by_index = {frame.frame_index: frame for frame in frames}
    if len(by_index) != len(frames):
        raise ValueError("track window contains duplicate frame indices")
    target_indices = set(by_index)
    final_index = max(target_indices)
    if (
        temporal_config is not None
        and temporal_config.activation_threshold != confidence_threshold
    ):
        raise ValueError(
            "temporal activation threshold differs from frozen threshold"
        )
    detections: dict[int, ImageDetection | None] = {}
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
        if temporal_config is None:
            detections[video_frame.index] = infer_full_frame_ball(
                video_frame.image,
                predictor=predictor,
                tile_size=tile_size,
                confidence_threshold=confidence_threshold,
            )
        else:
            candidates[video_frame.index] = infer_full_frame_ball_candidates(
                video_frame.image,
                predictor=predictor,
                tile_size=tile_size,
                confidence_threshold=temporal_config.continuation_threshold,
            )
    observed_indices = (
        detections.keys()
        if temporal_config is None
        else candidates.keys()
    )
    missing = sorted(target_indices - observed_indices)
    if missing:
        rendered = ", ".join(str(frame_index) for frame_index in missing)
        raise ValueError(f"video is missing requested frames: {rendered}")
    if temporal_config is not None:
        detections = track_ball_candidates(
            candidates,
            config=temporal_config,
        )
    return replace_ball_detections(
        frames,
        detections_by_frame=detections,
    )
