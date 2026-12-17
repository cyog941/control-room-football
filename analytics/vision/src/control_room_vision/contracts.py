"""Versioned contracts shared by perception and tactical analytics."""

import argparse
import json
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContractModel(BaseModel):
    """Immutable base for data that crosses pipeline boundaries."""

    model_config = ConfigDict(frozen=True)


class ObjectClass(StrEnum):
    """Objects the football perception layer may publish."""

    BALL = "ball"
    GOALKEEPER = "goalkeeper"
    PLAYER = "player"
    REFEREE = "referee"


class BallEvidenceSource(StrEnum):
    """Whether a published ball position was measured or causally forecast."""

    OBSERVED = "observed"
    FORECAST = "forecast"


class CalibrationSource(StrEnum):
    """Evidence used to establish an image-to-pitch calibration."""

    NONE = "none"
    PITCH_KEYPOINTS = "pitch_keypoints"
    TEMPORAL_FLOW = "temporal_flow"
    EXTERNAL_HOMOGRAPHY = "external_homography"
    PROFESSIONAL_ANNOTATION = "professional_annotation"


class BoundingBox(ContractModel):
    """Image-space detection bounds in pixels."""

    x_min: float = Field(ge=0)
    y_min: float = Field(ge=0)
    x_max: float = Field(ge=0)
    y_max: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_extent(self) -> Self:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("bounding box maximums must exceed minimums")
        return self


class ImageDetection(ContractModel):
    """One untracked image-space model output."""

    object_class: ObjectClass
    confidence: float = Field(ge=0, le=1)
    box: BoundingBox
    track_id: int | None = Field(default=None, ge=0)
    team_id: int | None = Field(default=None, ge=0, le=1)


class PitchKeypoint(ContractModel):
    """One labelled pitch landmark in image coordinates."""

    label: str
    image_x: float = Field(ge=0)
    image_y: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)


class PerceptionResult(ContractModel):
    """All untracked model outputs for one source frame."""

    frame_index: int = Field(ge=0)
    detections: tuple[ImageDetection, ...] = ()
    pitch_keypoints: tuple[PitchKeypoint, ...] = ()


class TrackedObject(ContractModel):
    """A visible tracked object with optional authoritative pitch coordinates."""

    track_id: int = Field(ge=0)
    object_class: ObjectClass
    team_id: int | None = Field(default=None, ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    evidence_source: BallEvidenceSource = BallEvidenceSource.OBSERVED
    evidence_age_frames: int = Field(default=0, ge=0)
    evidence_reliability: float = Field(default=1.0, ge=0, le=1)
    image_box: BoundingBox | None = None
    image_x: float = Field(ge=0)
    image_y: float = Field(ge=0)
    raw_pitch_x: float | None = Field(default=None, ge=0, le=105)
    raw_pitch_y: float | None = Field(default=None, ge=0, le=68)
    pitch_x: float | None = Field(default=None, ge=0, le=105)
    pitch_y: float | None = Field(default=None, ge=0, le=68)

    @model_validator(mode="after")
    def validate_pitch_coordinate_pair(self) -> Self:
        if (self.pitch_x is None) != (self.pitch_y is None):
            raise ValueError("pitch_x and pitch_y must be set together")
        if (self.raw_pitch_x is None) != (self.raw_pitch_y is None):
            raise ValueError("raw_pitch_x and raw_pitch_y must be set together")
        if self.evidence_source is BallEvidenceSource.OBSERVED:
            if self.evidence_age_frames != 0:
                raise ValueError("observed evidence must have age zero")
            if self.evidence_reliability != 1:
                raise ValueError("observed evidence must have reliability one")
        else:
            if self.object_class is not ObjectClass.BALL:
                raise ValueError("only the ball may be forecast")
            if self.evidence_age_frames not in {1, 2}:
                raise ValueError("forecast evidence age must be one or two")
            if self.evidence_reliability >= 1:
                raise ValueError("forecast evidence must have reduced reliability")
        return self


class FrameQuality(ContractModel):
    """Inspectable confidence and usability decision for one source frame."""

    perception: float = Field(ge=0, le=1)
    calibration: float = Field(ge=0, le=1)
    calibration_source: CalibrationSource = CalibrationSource.NONE
    calibration_age_frames: int = Field(default=0, ge=0, le=5)
    visibility: float = Field(ge=0, le=1)
    usable: bool
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_calibration_provenance(self) -> Self:
        if (
            self.calibration_source is CalibrationSource.TEMPORAL_FLOW
            and self.calibration_age_frames == 0
        ):
            raise ValueError("temporal calibration age must be between one and five frames")
        if (
            self.calibration_source is not CalibrationSource.TEMPORAL_FLOW
            and self.calibration_age_frames != 0
        ):
            raise ValueError("only temporal calibration may have a non-zero age")
        return self


class TrackFrame(ContractModel):
    """Normalized tactical state derived from one source-video frame."""

    schema_version: Literal["1.0"] = "1.0"
    match_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    quality: FrameQuality
    objects: tuple[TrackedObject, ...] = ()

    @model_validator(mode="after")
    def reject_unreliable_coordinates(self) -> Self:
        if not self.quality.usable and any(
            item.pitch_x is not None or item.pitch_y is not None for item in self.objects
        ):
            raise ValueError("unusable frames cannot publish pitch coordinates")
        return self


def write_track_frame_schema(path: Path) -> None:
    """Write the canonical TrackFrame JSON Schema deterministically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    schema = TrackFrame.model_json_schema()
    path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Export contracts for non-Python consumers."""

    parser = argparse.ArgumentParser(description="Export Control Room JSON schemas")
    parser.add_argument("--schema", type=Path, required=True)
    arguments = parser.parse_args()
    write_track_frame_schema(arguments.schema)


if __name__ == "__main__":
    main()
