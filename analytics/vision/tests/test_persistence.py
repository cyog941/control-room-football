from pathlib import Path

from control_room_vision.contracts import (
    BallEvidenceSource,
    CalibrationSource,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.persistence import read_track_frames, write_track_frames


def empty_frame(frame_index: int) -> TrackFrame:
    return TrackFrame(
        match_id="demo",
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=0.8,
            calibration=0.0,
            visibility=0.4,
            usable=False,
            reasons=("calibration_below_threshold",),
        ),
    )


def test_track_frames_round_trip_through_parquet(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "tracks.parquet"
    frames = [empty_frame(0), empty_frame(1)]

    write_track_frames(frames, path)

    assert path.exists()
    assert read_track_frames(path) == frames


def test_track_frame_reader_preserves_source_order(tmp_path: Path) -> None:
    path = tmp_path / "tracks.parquet"
    write_track_frames([empty_frame(2), empty_frame(0), empty_frame(1)], path)

    assert [frame.frame_index for frame in read_track_frames(path)] == [0, 1, 2]


def test_track_frame_reader_preserves_temporal_calibration_provenance(
    tmp_path: Path,
) -> None:
    path = tmp_path / "tracks.parquet"
    frame = empty_frame(1).model_copy(
        update={
            "quality": FrameQuality(
                perception=0.8,
                calibration=0.75,
                calibration_source=CalibrationSource.TEMPORAL_FLOW,
                calibration_age_frames=2,
                visibility=0.4,
                usable=True,
            )
        }
    )

    write_track_frames([frame], path)

    restored = read_track_frames(path)[0]
    assert restored.quality.calibration_source is CalibrationSource.TEMPORAL_FLOW
    assert restored.quality.calibration_age_frames == 2


def test_track_frame_reader_preserves_forecast_ball_provenance(
    tmp_path: Path,
) -> None:
    path = tmp_path / "tracks.parquet"
    forecast = TrackedObject(
        track_id=900_000,
        object_class=ObjectClass.BALL,
        confidence=0.2,
        image_x=600,
        image_y=400,
        pitch_x=50,
        pitch_y=30,
        evidence_source=BallEvidenceSource.FORECAST,
        evidence_age_frames=2,
        evidence_reliability=0.65**2,
    )
    frame = empty_frame(1).model_copy(
        update={
            "quality": FrameQuality(
                perception=0.8,
                calibration=0.9,
                calibration_source=CalibrationSource.EXTERNAL_HOMOGRAPHY,
                visibility=0.6,
                usable=True,
            ),
            "objects": (forecast,),
        }
    )

    write_track_frames([frame], path)

    restored = read_track_frames(path)[0].objects[0]
    assert restored.evidence_source is BallEvidenceSource.FORECAST
    assert restored.evidence_age_frames == 2
    assert restored.evidence_reliability == 0.65**2
