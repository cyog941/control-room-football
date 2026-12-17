from pathlib import Path

from control_room_vision.annotations import (
    normalize_predictions_for_muvy,
    parse_muvy_detections,
)
from control_room_vision.contracts import BoundingBox, ImageDetection, ObjectClass


def test_parse_muvy_detection_annotations(tmp_path: Path) -> None:
    path = tmp_path / "detections.txt"
    path.write_text(
        "frame_id detec_id object_class_name x1 y1 x2 y2\n"
        "26 d1 sports ball 113 350 132 367\n"
        "27 d2 person playing 31 307 63 371\n"
    )

    annotations = parse_muvy_detections(path)

    assert annotations[0].frame_index == 26
    assert annotations[0].object_class is ObjectClass.BALL
    assert annotations[0].box.x_min == 113
    assert annotations[1].object_class is ObjectClass.PLAYER


def test_muvy_evaluation_collapses_person_roles_to_generic_player() -> None:
    detection = ImageDetection(
        object_class=ObjectClass.GOALKEEPER,
        confidence=0.9,
        box=BoundingBox(x_min=1, y_min=2, x_max=3, y_max=4),
    )

    normalized = normalize_predictions_for_muvy((detection,))

    assert normalized[0].object_class is ObjectClass.PLAYER
