# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
"""Ultralytics adapter for the compact single-class ball detector."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


def _to_numpy(value: Any) -> NDArray[np.float32]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class UltralyticsBallTilePredictor:
    """Convert one loaded single-class Ultralytics model into tile detections."""

    model: Any
    device: str
    image_size: int = 640
    confidence_floor: float = 0.005
    maximum_detections: int = 20

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError("image size must be positive")
        if not 0 <= self.confidence_floor <= 1:
            raise ValueError("confidence floor must be between zero and one")
        if self.maximum_detections <= 0:
            raise ValueError("maximum detections must be positive")

    def __call__(
        self,
        image: NDArray[np.uint8],
    ) -> tuple[ImageDetection, ...]:
        return self._detections_from_result(
            self.model.predict(
                image,
                conf=self.confidence_floor,
                device=self.device,
                imgsz=self.image_size,
                max_det=self.maximum_detections,
                verbose=False,
            )[0]
        )

    def predict_batch(
        self,
        images: tuple[NDArray[np.uint8], ...],
    ) -> tuple[tuple[ImageDetection, ...], ...]:
        """Run all frame tiles through one model call."""

        results = self.model.predict(
            list(images),
            conf=self.confidence_floor,
            device=self.device,
            imgsz=self.image_size,
            max_det=self.maximum_detections,
            verbose=False,
        )
        if len(results) != len(images):
            raise ValueError("model output count must match input tiles")
        return tuple(
            self._detections_from_result(result)
            for result in results
        )

    def _detections_from_result(
        self,
        result: Any,
    ) -> tuple[ImageDetection, ...]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return ()
        coordinates = _to_numpy(boxes.xyxy)
        confidences = _to_numpy(boxes.conf)
        class_ids = _to_numpy(boxes.cls).astype(int)
        detections: list[ImageDetection] = []
        for coordinates_row, confidence, class_id in zip(
            coordinates,
            confidences,
            class_ids,
            strict=True,
        ):
            if int(class_id) != 0:
                continue
            x_min, y_min, x_max, y_max = (
                max(0.0, float(value)) for value in coordinates_row
            )
            if x_max <= x_min or y_max <= y_min:
                continue
            detections.append(
                ImageDetection(
                    object_class=ObjectClass.BALL,
                    confidence=float(confidence),
                    box=BoundingBox(
                        x_min=x_min,
                        y_min=y_min,
                        x_max=x_max,
                        y_max=y_max,
                    ),
                )
            )
        return tuple(detections)
