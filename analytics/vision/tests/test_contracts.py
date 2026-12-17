from pathlib import Path

import pytest
from control_room_vision.contracts import (
    BallEvidenceSource,
    BoundingBox,
    CalibrationSource,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
    write_track_frame_schema,
)
from pydantic import ValidationError


def quality(*, usable: bool) -> FrameQuality:
    return FrameQuality(
        perception=0.9,
        calibration=0.85 if usable else 0.2,
        calibration_source=(
            CalibrationSource.PITCH_KEYPOINTS if usable else CalibrationSource.NONE
        ),
        calibration_age_frames=0,
        visibility=0.8,
        usable=usable,
        reasons=() if usable else ("calibration_below_threshold",),
    )


def tracked_player(**overrides: object) -> TrackedObject:
    values: dict[str, object] = {
        "track_id": 7,
        "object_class": ObjectClass.PLAYER,
        "team_id": 0,
        "confidence": 0.9,
        "image_x": 640.0,
        "image_y": 510.0,
        "pitch_x": 52.5,
        "pitch_y": 34.0,
    }
    values.update(overrides)
    return TrackedObject.model_validate(values)


def test_valid_track_frame_preserves_source_and_quality() -> None:
    frame = TrackFrame(
        match_id="demo",
        frame_index=12,
        timestamp_s=0.48,
        source_width=1920,
        source_height=1080,
        quality=quality(usable=True),
        objects=[tracked_player()],
    )

    assert frame.schema_version == "1.0"
    assert frame.objects[0].pitch_x == 52.5
    assert frame.quality.usable


def test_unusable_frame_rejects_authoritative_pitch_coordinates() -> None:
    with pytest.raises(
        ValidationError,
        match="unusable frames cannot publish pitch coordinates",
    ):
        TrackFrame(
            match_id="demo",
            frame_index=12,
            timestamp_s=0.48,
            source_width=1920,
            source_height=1080,
            quality=quality(usable=False),
            objects=[tracked_player()],
        )


def test_tracked_object_rejects_partial_pitch_coordinate() -> None:
    with pytest.raises(ValidationError, match="pitch_x and pitch_y must be set together"):
        tracked_player(pitch_y=None)


def test_tracked_object_rejects_out_of_bounds_pitch_coordinate() -> None:
    with pytest.raises(ValidationError):
        tracked_player(pitch_x=105.1)


def test_tracked_object_preserves_optional_source_detection_box() -> None:
    box = BoundingBox(x_min=600, y_min=280, x_max=680, y_max=510)

    tracked = tracked_player(image_box=box)
    legacy = tracked_player()

    assert tracked.image_box == box
    assert tracked.model_dump(mode="json")["image_box"] == {
        "x_min": 600.0,
        "y_min": 280.0,
        "x_max": 680.0,
        "y_max": 510.0,
    }
    assert legacy.image_box is None


def test_legacy_tracked_object_defaults_to_direct_observation() -> None:
    tracked = tracked_player()

    assert tracked.evidence_source is BallEvidenceSource.OBSERVED
    assert tracked.evidence_age_frames == 0
    assert tracked.evidence_reliability == 1


def test_forecast_ball_preserves_bounded_evidence_provenance() -> None:
    forecast = tracked_player(
        object_class=ObjectClass.BALL,
        team_id=None,
        evidence_source=BallEvidenceSource.FORECAST,
        evidence_age_frames=2,
        evidence_reliability=0.65**2,
    )

    assert forecast.evidence_source is BallEvidenceSource.FORECAST
    assert forecast.evidence_age_frames == 2
    assert forecast.evidence_reliability == 0.65**2


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "evidence_source": BallEvidenceSource.OBSERVED,
                "evidence_age_frames": 1,
            },
            "observed evidence must have age zero",
        ),
        (
            {
                "evidence_source": BallEvidenceSource.OBSERVED,
                "evidence_reliability": 0.65,
            },
            "observed evidence must have reliability one",
        ),
        (
            {
                "object_class": ObjectClass.PLAYER,
                "evidence_source": BallEvidenceSource.FORECAST,
                "evidence_age_frames": 1,
                "evidence_reliability": 0.65,
            },
            "only the ball may be forecast",
        ),
        (
            {
                "object_class": ObjectClass.BALL,
                "evidence_source": BallEvidenceSource.FORECAST,
                "evidence_age_frames": 3,
                "evidence_reliability": 0.65**3,
            },
            "forecast evidence age must be one or two",
        ),
        (
            {
                "object_class": ObjectClass.BALL,
                "evidence_source": BallEvidenceSource.FORECAST,
                "evidence_age_frames": 1,
                "evidence_reliability": 1.0,
            },
            "forecast evidence must have reduced reliability",
        ),
    ],
)
def test_tracked_object_rejects_invalid_evidence_provenance(
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        tracked_player(**overrides)


def test_frame_quality_requires_temporal_calibration_age() -> None:
    with pytest.raises(ValidationError, match="temporal calibration age"):
        FrameQuality(
            perception=0.9,
            calibration=0.8,
            calibration_source=CalibrationSource.TEMPORAL_FLOW,
            calibration_age_frames=0,
            visibility=0.8,
            usable=True,
        )


def test_frame_quality_rejects_age_for_non_temporal_calibration() -> None:
    with pytest.raises(ValidationError, match="only temporal calibration"):
        FrameQuality(
            perception=0.9,
            calibration=0.8,
            calibration_source=CalibrationSource.PITCH_KEYPOINTS,
            calibration_age_frames=1,
            visibility=0.8,
            usable=True,
        )


def test_schema_is_versioned_and_written_to_requested_path(tmp_path: Path) -> None:
    path = tmp_path / "schemas" / "track-frame.v1.json"

    write_track_frame_schema(path)

    content = path.read_text()
    assert '"const": "1.0"' in content
    assert '"TrackFrame"' in content
