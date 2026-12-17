"""Versioned ground-truth adapters for real football video."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.contracts import BoundingBox, ImageDetection, ObjectClass


class GroundTruthDetection(BaseModel):
    """One human-provided object box on a source frame."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    frame_index: int = Field(ge=0)
    detection_id: str = Field(min_length=1)
    object_class: ObjectClass
    box: BoundingBox


_MUVY_CLASS_MAP = {
    "person playing": ObjectClass.PLAYER,
    "sports ball": ObjectClass.BALL,
}


def parse_muvy_detections(path: Path) -> list[GroundTruthDetection]:
    """Parse MUVY's space-delimited annotations with multi-word class names."""

    lines = path.read_text().splitlines()
    annotations: list[GroundTruthDetection] = []
    for line_number, line in enumerate(lines[1:], start=2):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 8:
            raise ValueError(f"invalid MUVY annotation at line {line_number}")
        frame_index = int(parts[0])
        detection_id = parts[1]
        class_name = " ".join(parts[2:-4])
        object_class = _MUVY_CLASS_MAP.get(class_name)
        if object_class is None:
            continue
        x_min, y_min, x_max, y_max = (float(value) for value in parts[-4:])
        annotations.append(
            GroundTruthDetection(
                frame_index=frame_index,
                detection_id=detection_id,
                object_class=object_class,
                box=BoundingBox(
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                ),
            )
        )
    return annotations


def normalize_predictions_for_muvy(
    detections: tuple[ImageDetection, ...],
) -> tuple[ImageDetection, ...]:
    """Map specific football roles to MUVY's generic `person playing` class."""

    person_roles = {
        ObjectClass.PLAYER,
        ObjectClass.GOALKEEPER,
        ObjectClass.REFEREE,
    }
    return tuple(
        detection.model_copy(update={"object_class": ObjectClass.PLAYER})
        if detection.object_class in person_roles
        else detection
        for detection in detections
    )
