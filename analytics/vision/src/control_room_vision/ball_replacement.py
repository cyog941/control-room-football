"""Replace only the ball layer in persisted uncalibrated model tracks."""

from collections.abc import Mapping

from control_room_vision.contracts import (
    ImageDetection,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)

BALL_TRACK_ID = 900_000


def replace_ball_detections(
    frames: list[TrackFrame],
    *,
    detections_by_frame: Mapping[int, ImageDetection | None],
) -> list[TrackFrame]:
    """Preserve every non-ball object while replacing frame-level ball evidence."""

    missing_frames = sorted(
        {frame.frame_index for frame in frames} - detections_by_frame.keys()
    )
    if missing_frames:
        rendered = ", ".join(str(frame_index) for frame_index in missing_frames)
        raise ValueError(f"missing frame results: {rendered}")

    replaced: list[TrackFrame] = []
    for frame in frames:
        detection = detections_by_frame.get(frame.frame_index)
        if detection is not None and detection.object_class is not ObjectClass.BALL:
            raise ValueError("replacement inputs must contain only ball detections")
        objects = [
            item
            for item in frame.objects
            if item.object_class is not ObjectClass.BALL
        ]
        if detection is not None:
            objects.append(
                TrackedObject(
                    track_id=BALL_TRACK_ID,
                    object_class=ObjectClass.BALL,
                    confidence=detection.confidence,
                    image_box=detection.box,
                    image_x=(detection.box.x_min + detection.box.x_max) / 2,
                    image_y=detection.box.y_max,
                )
            )
        replaced.append(frame.model_copy(update={"objects": tuple(objects)}))
    return replaced
