import json
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from control_room_vision.backends.fake import FakePerceptionBackend
from control_room_vision.contracts import (
    BoundingBox,
    CalibrationSource,
    ImageDetection,
    ObjectClass,
    PerceptionResult,
    PitchKeypoint,
)
from control_room_vision.persistence import read_track_frames
from control_room_vision.pipeline import PipelineConfig, process_video
from numpy.typing import NDArray

PITCH_TARGETS = {
    "top_left": (0.0, 0.0),
    "top_right": (105.0, 0.0),
    "bottom_right": (105.0, 68.0),
    "bottom_left": (0.0, 68.0),
}


def result(frame_index: int, *, calibrated: bool = True) -> PerceptionResult:
    keypoints = (
        (
            PitchKeypoint(label="top_left", image_x=10, image_y=10, confidence=0.95),
            PitchKeypoint(label="top_right", image_x=90, image_y=10, confidence=0.95),
            PitchKeypoint(label="bottom_right", image_x=90, image_y=50, confidence=0.95),
            PitchKeypoint(label="bottom_left", image_x=10, image_y=50, confidence=0.95),
        )
        if calibrated
        else ()
    )
    return PerceptionResult(
        frame_index=frame_index,
        detections=(
            ImageDetection(
                object_class=ObjectClass.PLAYER,
                confidence=0.92,
                box=BoundingBox(x_min=45, y_min=20, x_max=55, y_max=30),
                track_id=7,
                team_id=0,
            ),
        ),
        pitch_keypoints=keypoints,
    )


def invalid_direct_result(frame_index: int) -> PerceptionResult:
    return result(frame_index).model_copy(
        update={
            "pitch_keypoints": (
                PitchKeypoint(label="top_left", image_x=10, image_y=1, confidence=0.95),
                PitchKeypoint(label="top_right", image_x=90, image_y=1, confidence=0.95),
                PitchKeypoint(label="bottom_right", image_x=90, image_y=11, confidence=0.95),
                PitchKeypoint(label="bottom_left", image_x=10, image_y=11, confidence=0.95),
            )
        }
    )


def textured_frame() -> NDArray[np.uint8]:
    image = np.full((160, 240, 3), (45, 125, 45), dtype=np.uint8)
    for y in range(15, 150, 20):
        for x in range(15, 230, 20):
            cv2.circle(image, (x, y), 3, (30, 95, 30), -1)
    return image


def write_video(path: Path, frames: list[NDArray[np.uint8]]) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter.fourcc(*"MJPG"),
        25.0,
        (width, height),
    )
    if not writer.isOpened():
        raise AssertionError("OpenCV MJPG writer is unavailable")
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_pipeline_writes_tracks_metrics_radar_and_report(
    video_fixture: Path,
    tmp_path: Path,
) -> None:
    backend = FakePerceptionBackend(
        results={
            0: result(0),
            1: result(1),
            2: result(2, calibrated=False),
        }
    )

    report = process_video(
        PipelineConfig(
            match_id="fixture",
            video=video_fixture,
            output=tmp_path,
            backend=backend,
            pitch_targets=PITCH_TARGETS,
        )
    )

    assert report.frames_seen == 3
    assert report.frames_usable == 2
    assert report.camera_cuts == 0
    assert (tmp_path / "tracks.parquet").exists()
    assert (tmp_path / "metrics.parquet").exists()
    assert (tmp_path / "pitch-control.parquet").exists()
    assert (tmp_path / "radar.avi").exists()
    assert (tmp_path / "report.json").exists()
    assert [frame.quality.usable for frame in read_track_frames(tmp_path / "tracks.parquet")] == [
        True,
        True,
        False,
    ]
    assert read_track_frames(tmp_path / "tracks.parquet")[0].objects[0].image_box == BoundingBox(
        x_min=45,
        y_min=20,
        x_max=55,
        y_max=30,
    )
    assert pl.read_parquet(tmp_path / "metrics.parquet").height == 6
    assert json.loads((tmp_path / "report.json").read_text())["mode"] == "historical_video_replay"


def test_pipeline_report_exposes_failed_calibration_coverage(
    video_fixture: Path,
    tmp_path: Path,
) -> None:
    backend = FakePerceptionBackend(
        results={index: result(index, calibrated=False) for index in range(3)}
    )

    report = process_video(
        PipelineConfig(
            match_id="fixture",
            video=video_fixture,
            output=tmp_path,
            backend=backend,
            pitch_targets=PITCH_TARGETS,
        )
    )

    assert report.frames_usable == 0
    assert report.usable_frame_coverage == 0.0


def test_pipeline_can_bound_a_reproducible_smoke_run(
    video_fixture: Path,
    tmp_path: Path,
) -> None:
    backend = FakePerceptionBackend(results={index: result(index) for index in range(3)})

    report = process_video(
        PipelineConfig(
            match_id="bounded",
            video=video_fixture,
            output=tmp_path,
            backend=backend,
            pitch_targets=PITCH_TARGETS,
            max_frames=2,
        )
    )

    assert report.frames_seen == 2
    assert len(read_track_frames(tmp_path / "tracks.parquet")) == 2


def test_pipeline_withholds_projected_coordinates_outside_pitch(
    video_fixture: Path,
    tmp_path: Path,
) -> None:
    outside = result(0).model_copy(
        update={
            "detections": (
                ImageDetection(
                    object_class=ObjectClass.PLAYER,
                    confidence=0.92,
                    box=BoundingBox(x_min=45, y_min=55, x_max=55, y_max=63),
                    track_id=7,
                    team_id=0,
                ),
            )
        }
    )
    backend = FakePerceptionBackend(
        results={0: outside, 1: result(1), 2: result(2)}
    )

    process_video(
        PipelineConfig(
            match_id="outside-pitch",
            video=video_fixture,
            output=tmp_path,
            backend=backend,
            pitch_targets=PITCH_TARGETS,
            max_frames=1,
        )
    )

    frame = read_track_frames(tmp_path / "tracks.parquet")[0]
    tracked = frame.objects[0]
    assert frame.quality.usable is False
    assert "projection_coverage_below_threshold" in frame.quality.reasons
    assert tracked.pitch_x is None
    assert tracked.pitch_y is None


def test_pipeline_removes_outside_field_detections_when_mapping_is_usable(
    video_fixture: Path,
    tmp_path: Path,
) -> None:
    mixed = result(0).model_copy(
        update={
            "detections": (
                ImageDetection(
                    object_class=ObjectClass.PLAYER,
                    confidence=0.92,
                    box=BoundingBox(x_min=40, y_min=20, x_max=50, y_max=30),
                    track_id=7,
                ),
                ImageDetection(
                    object_class=ObjectClass.PLAYER,
                    confidence=0.90,
                    box=BoundingBox(x_min=55, y_min=25, x_max=65, y_max=40),
                    track_id=8,
                ),
                ImageDetection(
                    object_class=ObjectClass.PLAYER,
                    confidence=0.88,
                    box=BoundingBox(x_min=45, y_min=55, x_max=55, y_max=63),
                    track_id=9,
                ),
            )
        }
    )
    backend = FakePerceptionBackend(results={0: mixed})

    report = process_video(
        PipelineConfig(
            match_id="field-filter",
            video=video_fixture,
            output=tmp_path,
            backend=backend,
            pitch_targets=PITCH_TARGETS,
            max_frames=1,
        )
    )

    frame = read_track_frames(tmp_path / "tracks.parquet")[0]
    assert frame.quality.usable is True
    assert [tracked.track_id for tracked in frame.objects] == [7, 8]
    assert report.field_detections_removed == 1


def test_pipeline_samples_a_temporal_window_without_reindexing_source_frames(
    video_fixture: Path,
    tmp_path: Path,
) -> None:
    backend = FakePerceptionBackend(results={1: result(1)})

    report = process_video(
        PipelineConfig(
            match_id="sampled",
            video=video_fixture,
            output=tmp_path,
            backend=backend,
            pitch_targets=PITCH_TARGETS,
            start_frame=1,
            frame_stride=2,
            max_frames=1,
        )
    )

    frames = read_track_frames(tmp_path / "tracks.parquet")
    assert [frame.frame_index for frame in frames] == [1]
    assert report.source_frames_decoded == 2
    assert report.frame_stride == 2


def test_pipeline_uses_temporal_calibration_after_direct_seed(tmp_path: Path) -> None:
    previous = textured_frame()
    current = np.asarray(
        cv2.warpAffine(
            previous,
            np.asarray([[1, 0, 4], [0, 1, 2]], dtype=np.float32),
            (previous.shape[1], previous.shape[0]),
        ),
        dtype=np.uint8,
    )
    video = tmp_path / "translated.avi"
    write_video(video, [previous, current])
    backend = FakePerceptionBackend(
        results={0: result(0), 1: result(1, calibrated=False)}
    )

    process_video(
        PipelineConfig(
            match_id="temporal",
            video=video,
            output=tmp_path / "output",
            backend=backend,
            pitch_targets=PITCH_TARGETS,
        )
    )

    frames = read_track_frames(tmp_path / "output" / "tracks.parquet")
    assert [frame.quality.usable for frame in frames] == [True, True]
    assert [frame.quality.calibration_source for frame in frames] == [
        CalibrationSource.PITCH_KEYPOINTS,
        CalibrationSource.TEMPORAL_FLOW,
    ]
    assert frames[1].quality.calibration_age_frames == 1


def test_pipeline_resets_temporal_calibration_on_camera_cut(tmp_path: Path) -> None:
    previous = textured_frame()
    cut = np.full_like(previous, 255)
    video = tmp_path / "camera-cut.avi"
    write_video(video, [previous, cut])
    backend = FakePerceptionBackend(
        results={0: result(0), 1: result(1, calibrated=False)}
    )

    process_video(
        PipelineConfig(
            match_id="cut",
            video=video,
            output=tmp_path / "output",
            backend=backend,
            pitch_targets=PITCH_TARGETS,
        )
    )

    frames = read_track_frames(tmp_path / "output" / "tracks.parquet")
    assert frames[1].quality.usable is False
    assert frames[1].quality.calibration_source is CalibrationSource.NONE


def test_pipeline_prefers_valid_temporal_fit_over_invalid_direct_fit(
    tmp_path: Path,
) -> None:
    previous = textured_frame()
    current = np.asarray(
        cv2.warpAffine(
            previous,
            np.asarray([[1, 0, 2], [0, 1, 1]], dtype=np.float32),
            (previous.shape[1], previous.shape[0]),
        ),
        dtype=np.uint8,
    )
    video = tmp_path / "invalid-direct.avi"
    write_video(video, [previous, current])
    backend = FakePerceptionBackend(
        results={0: result(0), 1: invalid_direct_result(1)}
    )

    process_video(
        PipelineConfig(
            match_id="invalid-direct",
            video=video,
            output=tmp_path / "output",
            backend=backend,
            pitch_targets=PITCH_TARGETS,
        )
    )

    frame = read_track_frames(tmp_path / "output" / "tracks.parquet")[1]
    assert frame.quality.usable is True
    assert frame.quality.calibration_source is CalibrationSource.TEMPORAL_FLOW
