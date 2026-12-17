"""Hash-bound multi-sequence development evaluation for ball recovery."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Literal, Self, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from control_room_vision.assets import sha256_file
from control_room_vision.ball_occlusion import (
    BallOcclusionConfig,
    recover_ball_occlusions,
)
from control_room_vision.ball_occlusion_evaluation import (
    BallOcclusionEvaluation,
    BallOcclusionGate,
    evaluate_ball_occlusion_recovery,
)
from control_room_vision.ball_occlusion_policy import (
    BallOcclusionSequenceAllocation,
)
from control_room_vision.ball_policy_selection import (
    read_ball_candidate_cache,
)
from control_room_vision.ball_spatial_filter import (
    filter_ball_candidates_to_pitch,
)
from control_room_vision.ball_tracking import (
    BallTemporalConfig,
    track_ball_candidates,
)
from control_room_vision.contracts import (
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.gamestate import (
    build_reference_track_frames,
    parse_soccernet_gamestate,
)
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
    read_ground_homographies,
)
from control_room_vision.persistence import write_track_frames
from control_room_vision.spatial_ball_policy import SpatialBallFilterPolicy
from control_room_vision.spatial_tactics import AttackingDirection


class BallOcclusionDevelopmentModel(BaseModel):
    """Immutable contract and evidence base."""

    model_config = ConfigDict(frozen=True)


class BallOcclusionDevelopmentSource(BallOcclusionDevelopmentModel):
    """One exact professional sequence and its cached v7 inputs."""

    sequence: str = Field(min_length=1)
    candidate_sequence: str = Field(min_length=1)
    labels_path: str = Field(min_length=1)
    labels_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    video_path: str = Field(min_length=1)
    video_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_cache_path: str = Field(min_length=1)
    candidate_cache_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    homographies_path: str = Field(min_length=1)
    homographies_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    fps: float = Field(gt=0)
    team_zero_label: Literal["left", "right"]
    team_zero_direction: AttackingDirection
    camera_cut_frames: tuple[int, ...] = ()


class BallOcclusionDevelopmentContract(BallOcclusionDevelopmentModel):
    """Pre-scoring source allocation and frozen policy settings."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-occlusion-v1-two-frame-causal"] = (
        "ball-occlusion-v1-two-frame-causal"
    )
    allocation: BallOcclusionSequenceAllocation
    config: BallOcclusionConfig = Field(default_factory=BallOcclusionConfig)
    gate: BallOcclusionGate = Field(default_factory=BallOcclusionGate)
    v7_contract_path: str = Field(min_length=1)
    v7_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    v7_checkpoint_path: str = Field(min_length=1)
    v7_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sources: tuple[BallOcclusionDevelopmentSource, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_sources_match_allocation(self) -> Self:
        source_sequences = tuple(source.sequence for source in self.sources)
        if len(set(source_sequences)) != len(source_sequences):
            raise ValueError("development source sequences must be unique")
        if source_sequences != self.allocation.development_sequences:
            raise ValueError(
                "development sources must match the frozen allocation"
            )
        if self.gate != BallOcclusionGate():
            raise ValueError("ball occlusion gate must remain frozen")
        return self


class BallOcclusionDevelopmentReport(BallOcclusionDevelopmentModel):
    """One source-level result with exact derived-track lineage."""

    sequence: str = Field(min_length=1)
    status: Literal["passed", "failed", "insufficient_reference"]
    evaluation: BallOcclusionEvaluation
    observed_ball_count: int = Field(ge=0)
    forecast_ball_count: int = Field(ge=0)
    recovered_tracks_path: str = Field(min_length=1)
    recovered_tracks_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BallOcclusionDevelopmentEvidence(BallOcclusionDevelopmentModel):
    """Aggregate development gate used to authorize policy freeze."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-occlusion-v1-two-frame-causal"] = (
        "ball-occlusion-v1-two-frame-causal"
    )
    status: Literal["passed", "failed"]
    contract_path: str = Field(min_length=1)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reports: tuple[BallOcclusionDevelopmentReport, ...] = Field(min_length=1)
    reasons: tuple[str, ...]
    limitations: tuple[str, ...]


def _resolve(repository_root: Path, declared: str) -> Path:
    path = Path(declared)
    return path if path.is_absolute() else repository_root / path


def _require_hash(path: Path, expected: str, *, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    if sha256_file(path) != expected:
        raise ValueError(f"{label} hash differs")


def _v7_policy(
    path: Path,
) -> tuple[BallTemporalConfig, SpatialBallFilterPolicy, float, int, int]:
    payload = TypeAdapter(dict[str, object]).validate_json(path.read_text())
    temporal_value = payload.get("frozen_temporal_policy")
    temporal_mapping = TypeAdapter(dict[str, object]).validate_python(
        temporal_value
    )
    temporal = BallTemporalConfig.model_validate(temporal_mapping)
    candidate_floor = TypeAdapter(float).validate_python(
        temporal_mapping.get("candidate_floor")
    )
    spatial = SpatialBallFilterPolicy.model_validate(
        payload.get("spatial_filter_policy")
    )
    tile_size = TypeAdapter(int).validate_python(
        payload.get("tile_size", 640)
    )
    maximum_detections = TypeAdapter(int).validate_python(
        payload.get("maximum_detections", 50)
    )
    return (
        temporal,
        spatial,
        candidate_floor,
        tile_size,
        maximum_detections,
    )


def _projection_for_frame(
    frame_index: int,
    homographies: GroundHomographySequence,
    maximum_age_frames: int,
) -> FrameGroundHomography | None:
    return max(
        (
            item
            for item in homographies.projections
            if item.frame_index <= frame_index
            and frame_index - item.frame_index <= maximum_age_frames
        ),
        key=lambda item: item.frame_index,
        default=None,
    )


def _mapped_ball(
    detection: object,
    *,
    frame_index: int,
    homographies: GroundHomographySequence,
    maximum_homography_age_frames: int,
) -> TrackedObject | None:
    from control_room_vision.contracts import ImageDetection

    measured = cast(ImageDetection, detection)
    image_x = (measured.box.x_min + measured.box.x_max) / 2
    image_y = measured.box.y_max
    projection = _projection_for_frame(
        frame_index,
        homographies,
        maximum_homography_age_frames,
    )
    pitch_x: float | None = None
    pitch_y: float | None = None
    if projection is not None:
        matrix = np.asarray(
            projection.ground_homography,
            dtype=np.float64,
        )
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            inverse = None
        if inverse is not None and np.isfinite(inverse).all():
            centered = inverse @ np.asarray(
                [image_x, image_y, 1],
                dtype=np.float64,
            )
            denominator = float(centered[2])
            if abs(denominator) >= 1e-9:
                candidate_x = float(centered[0] / denominator + 52.5)
                candidate_y = float(centered[1] / denominator + 34)
                if 0 <= candidate_x <= 105 and 0 <= candidate_y <= 68:
                    pitch_x = candidate_x
                    pitch_y = candidate_y
    return TrackedObject(
        track_id=900_000,
        object_class=ObjectClass.BALL,
        confidence=measured.confidence,
        image_box=measured.box,
        image_x=image_x,
        image_y=image_y,
        raw_pitch_x=pitch_x,
        raw_pitch_y=pitch_y,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
    )


def _observed_frames(
    *,
    source: BallOcclusionDevelopmentSource,
    sequence_path: Path,
    candidate_cache_path: Path,
    homographies: GroundHomographySequence,
    checkpoint_sha256: str,
    temporal: BallTemporalConfig,
    spatial: SpatialBallFilterPolicy,
    candidate_floor: float,
    tile_size: int,
    maximum_detections: int,
) -> tuple[list[TrackFrame], list[TrackFrame]]:
    sequence = parse_soccernet_gamestate(sequence_path)
    if sequence.name != source.sequence:
        raise ValueError("professional label sequence differs from contract")
    cache = read_ball_candidate_cache(candidate_cache_path)
    if cache.sequence != source.candidate_sequence:
        raise ValueError("candidate sequence differs from contract")
    if cache.checkpoint_sha256 != checkpoint_sha256:
        raise ValueError("candidate checkpoint hash differs")
    if (
        cache.candidate_floor != candidate_floor
        or cache.tile_size != tile_size
        or cache.maximum_detections != maximum_detections
    ):
        raise ValueError("candidate policy differs from frozen v7 contract")
    expected_frames = tuple(index - 1 for index in cache.source_frame_indices)
    if tuple(sorted(cache.candidates_by_frame)) != expected_frames:
        raise ValueError("candidate cache frame indices differ")
    filtered = filter_ball_candidates_to_pitch(
        cache.candidates_by_frame,
        homographies,
        pitch_margin_m=spatial.pitch_margin_m,
        maximum_homography_age_frames=(
            spatial.maximum_homography_age_frames
        ),
    )
    selected = track_ball_candidates(filtered, config=temporal)
    all_references = build_reference_track_frames(
        sequence,
        fps=source.fps,
        source_width=source.source_width,
        source_height=source.source_height,
        team_zero_label=source.team_zero_label,
    )
    references_by_frame = {
        frame.frame_index: frame for frame in all_references
    }
    observed: list[TrackFrame] = []
    references: list[TrackFrame] = []
    for frame_index in expected_frames:
        if frame_index not in references_by_frame:
            raise ValueError(
                f"professional reference is missing frame {frame_index}"
            )
        reference = references_by_frame[frame_index]
        people = tuple(
            item
            for item in reference.objects
            if item.object_class is not ObjectClass.BALL
        )
        detection = selected.get(frame_index)
        ball = (
            _mapped_ball(
                detection,
                frame_index=frame_index,
                homographies=homographies,
                maximum_homography_age_frames=(
                    spatial.maximum_homography_age_frames
                ),
            )
            if detection is not None
            else None
        )
        observed.append(
            reference.model_copy(
                update={
                    "match_id": source.sequence,
                    "objects": people if ball is None else (*people, ball),
                }
            )
        )
        references.append(reference)
    return observed, references


def evaluate_ball_occlusion_development(
    *,
    contract_path: Path,
    repository_root: Path,
    output_tracks_root: Path,
) -> BallOcclusionDevelopmentEvidence:
    """Evaluate every predeclared development source without tuning."""

    if not contract_path.is_file():
        raise FileNotFoundError(
            f"development contract is missing: {contract_path}"
        )
    contract = BallOcclusionDevelopmentContract.model_validate_json(
        contract_path.read_text()
    )
    v7_contract_path = _resolve(
        repository_root,
        contract.v7_contract_path,
    )
    checkpoint_path = _resolve(
        repository_root,
        contract.v7_checkpoint_path,
    )
    _require_hash(
        v7_contract_path,
        contract.v7_contract_sha256,
        label="v7 contract",
    )
    _require_hash(
        checkpoint_path,
        contract.v7_checkpoint_sha256,
        label="v7 checkpoint",
    )
    (
        temporal,
        spatial,
        candidate_floor,
        tile_size,
        maximum_detections,
    ) = _v7_policy(v7_contract_path)
    reports: list[BallOcclusionDevelopmentReport] = []
    for source in contract.sources:
        labels_path = _resolve(repository_root, source.labels_path)
        video_path = _resolve(repository_root, source.video_path)
        cache_path = _resolve(repository_root, source.candidate_cache_path)
        homographies_path = _resolve(
            repository_root,
            source.homographies_path,
        )
        for path, expected, label in (
            (labels_path, source.labels_sha256, "professional labels"),
            (video_path, source.video_sha256, "source video"),
            (
                cache_path,
                source.candidate_cache_sha256,
                "candidate cache",
            ),
            (
                homographies_path,
                source.homographies_sha256,
                "homographies",
            ),
        ):
            _require_hash(path, expected, label=label)
        homographies = read_ground_homographies(homographies_path)
        observed, references = _observed_frames(
            source=source,
            sequence_path=labels_path,
            candidate_cache_path=cache_path,
            homographies=homographies,
            checkpoint_sha256=contract.v7_checkpoint_sha256,
            temporal=temporal,
            spatial=spatial,
            candidate_floor=candidate_floor,
            tile_size=tile_size,
            maximum_detections=maximum_detections,
        )
        started = perf_counter()
        recovered = recover_ball_occlusions(
            frames=observed,
            homographies=homographies,
            camera_cut_frames=set(source.camera_cut_frames),
            config=contract.config,
        )
        runtime_ms_per_frame = (
            (perf_counter() - started) * 1000 / len(observed)
        )
        evaluation = evaluate_ball_occlusion_recovery(
            observed_frames=observed,
            recovered_frames=recovered,
            sequence=parse_soccernet_gamestate(labels_path),
            reference_frames=references,
            model_run_id=(
                f"ball-occlusion-v1-development-{source.sequence}"
            ),
            attacking_directions={
                0: source.team_zero_direction,
                1: -source.team_zero_direction,
            },
            config=contract.config,
            gate=contract.gate,
            runtime_ms_per_frame=runtime_ms_per_frame,
        )
        recovered_path = output_tracks_root / f"{source.sequence}.parquet"
        if recovered_path.exists():
            raise FileExistsError(
                f"recovered development tracks already exist: "
                f"{recovered_path}"
            )
        write_track_frames(recovered, recovered_path)
        observed_count = sum(
            item.object_class is ObjectClass.BALL
            for frame in observed
            for item in frame.objects
        )
        forecast_count = sum(
            item.object_class is ObjectClass.BALL
            and item.evidence_source.value == "forecast"
            for frame in recovered
            for item in frame.objects
        )
        reports.append(
            BallOcclusionDevelopmentReport(
                sequence=source.sequence,
                status=evaluation.status,
                evaluation=evaluation,
                observed_ball_count=observed_count,
                forecast_ball_count=forecast_count,
                recovered_tracks_path=str(recovered_path),
                recovered_tracks_sha256=sha256_file(recovered_path),
            )
        )
    reasons = tuple(
        f"{report.sequence}:{reason}"
        for report in reports
        for reason in report.evaluation.reasons
    )
    return BallOcclusionDevelopmentEvidence(
        status=(
            "passed"
            if all(report.status == "passed" for report in reports)
            else "failed"
        ),
        contract_path=str(contract_path),
        contract_sha256=sha256_file(contract_path),
        reports=tuple(reports),
        reasons=reasons,
        limitations=(
            "Player and team positions use professional annotations so this "
            "gate isolates the frozen v7 ball layer and causal recovery.",
            "Forecasts are evaluated separately from direct observations and "
            "never become temporal history.",
        ),
    )
