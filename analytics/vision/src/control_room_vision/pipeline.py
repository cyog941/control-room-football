"""End-to-end orchestration from historical video to tactical-state artifacts."""

import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from numpy.typing import NDArray

from control_room_vision.backends.base import PerceptionBackend
from control_room_vision.contracts import (
    FrameQuality,
    ObjectClass,
    PerceptionResult,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.cuts import is_camera_cut
from control_room_vision.geometry import CalibrationResult, calibrate_pitch, project_points
from control_room_vision.persistence import write_track_frames
from control_room_vision.pitch_control import (
    clipped_voronoi_cells,
    control_players_from_frame,
    time_to_arrival_control,
)
from control_room_vision.radar import render_radar
from control_room_vision.smoothing import TrackSmoother
from control_room_vision.spatial import TeamShape, compute_team_shape
from control_room_vision.teams import (
    TeamClassifier,
    TrackTeamConsensus,
    classify_player_detections,
)
from control_room_vision.temporal_calibration import TemporalCalibrationTracker
from control_room_vision.video import VideoFrame, iter_frames, read_video_metadata


class RadarWriterError(RuntimeError):
    """Raised when OpenCV cannot create the radar video artifact."""


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Inputs and replaceable dependencies for one historical replay run."""

    match_id: str
    video: Path
    output: Path
    backend: PerceptionBackend
    pitch_targets: Mapping[str, tuple[float, float]]
    keypoint_confidence: float = 0.5
    smoother: TrackSmoother = field(default_factory=TrackSmoother)
    team_classifier: TeamClassifier | None = None
    team_consensus: TrackTeamConsensus = field(default_factory=TrackTeamConsensus)
    start_frame: int = 0
    frame_stride: int = 1
    max_frames: int | None = None

    def __post_init__(self) -> None:
        if self.start_frame < 0:
            raise ValueError("start_frame cannot be negative")
        if self.frame_stride <= 0:
            raise ValueError("frame_stride must be positive")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive")


@dataclass(frozen=True, slots=True)
class PipelineReport:
    """Machine-readable coverage and provenance for one processing run."""

    mode: str
    match_id: str
    backend: str
    source_frames_decoded: int
    frame_stride: int
    frames_seen: int
    frames_usable: int
    camera_cuts: int
    field_detections_removed: int
    usable_frame_coverage: float
    processing_fps: float
    tracks_path: str
    metrics_path: str
    control_path: str
    radar_path: str


def _calibrate(
    result: PerceptionResult,
    targets: Mapping[str, tuple[float, float]],
    confidence_threshold: float,
) -> CalibrationResult:
    matched = [
        keypoint
        for keypoint in result.pitch_keypoints
        if keypoint.confidence >= confidence_threshold and keypoint.label in targets
    ]
    source = np.asarray(
        [(keypoint.image_x, keypoint.image_y) for keypoint in matched],
        dtype=np.float32,
    ).reshape(-1, 2)
    target = np.asarray(
        [targets[keypoint.label] for keypoint in matched],
        dtype=np.float32,
    ).reshape(-1, 2)
    return calibrate_pitch(source, target)


def _bottom_centres(result: PerceptionResult) -> NDArray[np.float32]:
    return np.asarray(
        [
            ((item.box.x_min + item.box.x_max) / 2, item.box.y_max)
            for item in result.detections
            if item.track_id is not None
        ],
        dtype=np.float32,
    ).reshape(-1, 2)


def _projection_coverage(
    result: PerceptionResult,
    calibration: CalibrationResult,
) -> float:
    tracked_detections = [item for item in result.detections if item.track_id is not None]
    if not calibration.usable or not tracked_detections:
        return 0.0
    pitch_points = project_points(_bottom_centres(result), calibration)
    return float(
        np.mean(
            (pitch_points[:, 0] >= 0.0)
            & (pitch_points[:, 0] <= 105.0)
            & (pitch_points[:, 1] >= 0.0)
            & (pitch_points[:, 1] <= 68.0)
        )
    )


def _projection_sufficient(
    result: PerceptionResult,
    calibration: CalibrationResult,
) -> bool:
    return _projection_coverage(result, calibration) >= 0.5


def _retain_field_detections(
    result: PerceptionResult,
    calibration: CalibrationResult,
) -> tuple[PerceptionResult, int]:
    """Remove detections outside the calibrated pitch only after its gate passes."""

    if not result.detections or not _projection_sufficient(result, calibration):
        return result, 0
    bottom_centres = np.asarray(
        [((item.box.x_min + item.box.x_max) / 2, item.box.y_max) for item in result.detections],
        dtype=np.float32,
    ).reshape(-1, 2)
    pitch_points = project_points(bottom_centres, calibration)
    inside = (
        (pitch_points[:, 0] >= 0.0)
        & (pitch_points[:, 0] <= 105.0)
        & (pitch_points[:, 1] >= 0.0)
        & (pitch_points[:, 1] <= 68.0)
    )
    detections = tuple(
        detection
        for detection, on_field in zip(
            result.detections,
            inside,
            strict=True,
        )
        if bool(on_field)
    )
    return (
        result.model_copy(update={"detections": detections}),
        len(result.detections) - len(detections),
    )


def _quality(
    result: PerceptionResult,
    calibration: CalibrationResult,
    has_tracked_objects: bool,
    projection_coverage: float,
) -> FrameQuality:
    perception = (
        float(np.mean([item.confidence for item in result.detections]))
        if result.detections
        else 0.0
    )
    visible_players = sum(
        item.object_class in {ObjectClass.PLAYER, ObjectClass.GOALKEEPER}
        for item in result.detections
    )
    visibility = min(1.0, visible_players / 22)
    projection_sufficient = projection_coverage >= 0.5
    usable = calibration.usable and has_tracked_objects and projection_sufficient
    reasons: list[str] = []
    if not calibration.usable:
        reasons.append(calibration.reason or "calibration_unusable")
    if not has_tracked_objects:
        reasons.append("no_tracked_objects")
    if calibration.usable and has_tracked_objects and not projection_sufficient:
        reasons.append("projection_coverage_below_threshold")
    calibration_score = calibration.inlier_ratio if calibration.usable else 0.0
    return FrameQuality(
        perception=perception,
        calibration=calibration_score,
        calibration_source=calibration.source,
        calibration_age_frames=calibration.age_frames,
        visibility=visibility,
        usable=usable,
        reasons=tuple(reasons),
    )


def _bounded_pitch_coordinates(
    pitch_points: NDArray[np.float32] | None,
    index: int,
) -> tuple[float | None, float | None]:
    if pitch_points is None:
        return None, None
    pitch_x = float(pitch_points[index, 0])
    pitch_y = float(pitch_points[index, 1])
    if not (0.0 <= pitch_x <= 105.0 and 0.0 <= pitch_y <= 68.0):
        return None, None
    return pitch_x, pitch_y


def _build_track_frame(
    match_id: str,
    frame: VideoFrame,
    result: PerceptionResult,
    calibration: CalibrationResult,
) -> TrackFrame:
    tracked_detections = [item for item in result.detections if item.track_id is not None]
    pitch_points: NDArray[np.float32] | None = None
    if calibration.usable and tracked_detections:
        pitch_points = project_points(_bottom_centres(result), calibration)
    projection_coverage = _projection_coverage(result, calibration)
    quality = _quality(
        result,
        calibration,
        bool(tracked_detections),
        projection_coverage,
    )
    if not quality.usable:
        pitch_points = None

    objects: list[TrackedObject] = []
    for index, detection in enumerate(tracked_detections):
        track_id = detection.track_id
        if track_id is None:
            raise AssertionError("tracked detection unexpectedly has no track ID")
        image_x = (detection.box.x_min + detection.box.x_max) / 2
        image_y = detection.box.y_max
        pitch_x, pitch_y = _bounded_pitch_coordinates(pitch_points, index)
        objects.append(
            TrackedObject(
                track_id=track_id,
                object_class=detection.object_class,
                team_id=detection.team_id,
                confidence=detection.confidence,
                image_box=detection.box,
                image_x=image_x,
                image_y=image_y,
                pitch_x=pitch_x,
                pitch_y=pitch_y,
            )
        )
    return TrackFrame(
        match_id=match_id,
        frame_index=frame.index,
        timestamp_s=frame.timestamp_s,
        source_width=frame.image.shape[1],
        source_height=frame.image.shape[0],
        quality=quality,
        objects=tuple(objects),
    )


def _shape_row(frame: TrackFrame, team_id: int, shape: TeamShape) -> dict[str, object]:
    return {
        "match_id": frame.match_id,
        "frame_index": frame.frame_index,
        "timestamp_s": frame.timestamp_s,
        "team_id": team_id,
        "frame_usable": frame.quality.usable,
        "visible_players": shape.visible_players,
        "coverage_sufficient": shape.coverage_sufficient,
        "width_m": shape.width_m,
        "length_m": shape.length_m,
        "compactness_m2": shape.compactness_m2,
        "defensive_line_x": shape.defensive_line_x,
    }


def _write_metrics(frames: list[TrackFrame], path: Path) -> None:
    rows = [
        _shape_row(
            frame,
            team_id,
            compute_team_shape(
                frame,
                team_id=team_id,
                attacking_direction=1 if team_id == 0 else -1,
            ),
        )
        for frame in frames
        for team_id in (0, 1)
    ]
    pl.DataFrame(rows).write_parquet(path)


def _write_pitch_control(frames: list[TrackFrame], path: Path) -> None:
    rows: list[dict[str, object]] = []
    previous: TrackFrame | None = None
    for frame in frames:
        players = control_players_from_frame(frame, previous)
        teams = {player.team_id for player in players}
        available = frame.quality.usable and teams == {0, 1}
        team_zero_control_share: float | None = None
        team_zero_voronoi_share: float | None = None
        if available:
            surface = time_to_arrival_control(players)
            team_zero_control_share = float(np.mean(surface.team_zero_probability))
            cells = clipped_voronoi_cells(players)
            total_area = sum(cell.area_m2 for cell in cells)
            team_zero_area = sum(cell.area_m2 for cell in cells if cell.team_id == 0)
            team_zero_voronoi_share = (
                team_zero_area / total_area if total_area > 0 else None
            )
        rows.append(
            {
                "match_id": frame.match_id,
                "frame_index": frame.frame_index,
                "timestamp_s": frame.timestamp_s,
                "available": available,
                "label": "visible-area estimate",
                "visible_players": len(players),
                "team_zero_control_share": team_zero_control_share,
                "team_one_control_share": (
                    1 - team_zero_control_share
                    if team_zero_control_share is not None
                    else None
                ),
                "team_zero_voronoi_share": team_zero_voronoi_share,
                "team_one_voronoi_share": (
                    1 - team_zero_voronoi_share
                    if team_zero_voronoi_share is not None
                    else None
                ),
            }
        )
        previous = frame
    pl.DataFrame(rows).write_parquet(path)


def write_spatial_artifacts(
    frames: list[TrackFrame],
    output: Path,
) -> tuple[Path, Path]:
    """Regenerate team-shape and visible-area control from calibrated tracks."""

    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.parquet"
    control_path = output / "pitch-control.parquet"
    _write_metrics(frames, metrics_path)
    _write_pitch_control(frames, control_path)
    return metrics_path, control_path


def _open_radar_writer(path: Path, fps: float) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter.fourcc(*"MJPG"),
        fps,
        (1050, 680),
    )
    if not writer.isOpened():
        writer.release()
        raise RadarWriterError(f"Could not create radar video: {path}")
    return writer


def process_video(config: PipelineConfig) -> PipelineReport:
    """Process one historical video through the normalized tactical-state boundary."""

    started = time.perf_counter()
    metadata = read_video_metadata(config.video)
    config.output.mkdir(parents=True, exist_ok=True)
    radar_path = config.output / "radar.avi"
    writer = _open_radar_writer(radar_path, metadata.fps / config.frame_stride)
    frames: list[TrackFrame] = []
    previous_image: NDArray[np.uint8] | None = None
    camera_cuts = 0
    field_detections_removed = 0
    source_frames_decoded = 0
    temporal_calibration = TemporalCalibrationTracker()
    try:
        for video_frame in iter_frames(config.video):
            source_frames_decoded += 1
            if video_frame.index < config.start_frame:
                continue
            if (video_frame.index - config.start_frame) % config.frame_stride != 0:
                continue
            camera_cut = previous_image is not None and is_camera_cut(
                previous_image, video_frame.image
            )
            camera_cuts += int(camera_cut)
            perception = config.backend.infer(video_frame)
            if perception.frame_index != video_frame.index:
                raise ValueError("perception result frame index does not match source frame")
            direct_calibration = _calibrate(
                perception,
                config.pitch_targets,
                config.keypoint_confidence,
            )
            calibration = temporal_calibration.resolve(
                video_frame.image,
                direct_calibration,
                camera_cut=camera_cut,
                candidate_validator=partial(_projection_sufficient, perception),
            )
            perception, removed = _retain_field_detections(
                perception,
                calibration,
            )
            field_detections_removed += removed
            if config.team_classifier is not None:
                perception = perception.model_copy(
                    update={
                        "detections": classify_player_detections(
                            video_frame.image,
                            perception.detections,
                            config.team_classifier,
                            config.team_consensus,
                        )
                    }
                )
            track_frame = _build_track_frame(
                config.match_id,
                video_frame,
                perception,
                calibration,
            )
            smoothed = config.smoother.update(track_frame, camera_cut=camera_cut)
            frames.append(smoothed)
            writer.write(render_radar(smoothed))
            previous_image = video_frame.image
            if config.max_frames is not None and len(frames) >= config.max_frames:
                break
    finally:
        writer.release()

    tracks_path = config.output / "tracks.parquet"
    metrics_path = config.output / "metrics.parquet"
    control_path = config.output / "pitch-control.parquet"
    write_track_frames(frames, tracks_path)
    write_spatial_artifacts(frames, config.output)
    duration = max(time.perf_counter() - started, 1e-9)
    frames_usable = sum(frame.quality.usable for frame in frames)
    report = PipelineReport(
        mode="historical_video_replay",
        match_id=config.match_id,
        backend=type(config.backend).__name__,
        source_frames_decoded=source_frames_decoded,
        frame_stride=config.frame_stride,
        frames_seen=len(frames),
        frames_usable=frames_usable,
        camera_cuts=camera_cuts,
        field_detections_removed=field_detections_removed,
        usable_frame_coverage=frames_usable / len(frames) if frames else 0.0,
        processing_fps=len(frames) / duration,
        tracks_path=str(tracks_path),
        metrics_path=str(metrics_path),
        control_path=str(control_path),
        radar_path=str(radar_path),
    )
    (config.output / "report.json").write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True) + "\n"
    )
    return report
