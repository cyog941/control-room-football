# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Lazy research adapter for the Roboflow Sports soccer model pipeline."""

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
    PerceptionResult,
    PitchKeypoint,
)
from control_room_vision.pitch import ROBOFLOW_PITCH_LABELS
from control_room_vision.video import VideoFrame


class ResearchDependencyError(RuntimeError):
    """Raised when optional research models or dependencies are unavailable."""


_CLASS_MAP = {
    0: ObjectClass.BALL,
    1: ObjectClass.GOALKEEPER,
    2: ObjectClass.PLAYER,
    3: ObjectClass.REFEREE,
}


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


@dataclass(slots=True)
class RoboflowSportsBackend:
    """Run Roboflow-compatible YOLO player tracking and pitch keypoints."""

    player_model_path: Path
    pitch_model_path: Path
    device: str = "cpu"
    ball_model_path: Path | None = None
    _player_model: Any = field(default=None, init=False, repr=False)
    _pitch_model: Any = field(default=None, init=False, repr=False)
    _ball_model: Any = field(default=None, init=False, repr=False)
    _ball_slicer: Any = field(default=None, init=False, repr=False)

    @property
    def name(self) -> str:
        return "roboflow_sports_research"

    def _ensure_models(self) -> None:
        if not self.player_model_path.exists():
            raise ResearchDependencyError(f"Player model not found: {self.player_model_path}")
        if not self.pitch_model_path.exists():
            raise ResearchDependencyError(f"Pitch model not found: {self.pitch_model_path}")
        if self.ball_model_path is not None and not self.ball_model_path.exists():
            raise ResearchDependencyError(f"Ball model not found: {self.ball_model_path}")
        models_ready = self._player_model is not None and self._pitch_model is not None
        ball_ready = self.ball_model_path is None or self._ball_model is not None
        if models_ready and ball_ready:
            return
        try:
            ultralytics = importlib.import_module("ultralytics")
        except ModuleNotFoundError as error:
            raise ResearchDependencyError(
                "Install the AGPL research extra with: "
                "uv sync --project analytics/vision --extra research"
            ) from error
        yolo = ultralytics.YOLO
        self._player_model = yolo(str(self.player_model_path)).to(device=self.device)
        self._pitch_model = yolo(str(self.pitch_model_path)).to(device=self.device)
        if self.ball_model_path is not None:
            supervision = importlib.import_module("supervision")
            self._ball_model = yolo(str(self.ball_model_path)).to(device=self.device)
            self._ball_slicer = supervision.InferenceSlicer(
                callback=self._infer_ball_slice,
                slice_wh=(640, 640),
                overlap_wh=(128, 128),
                thread_workers=1,
            )

    def infer(self, frame: VideoFrame) -> PerceptionResult:
        self._ensure_models()
        player_result = self._player_model.track(
            frame.image,
            persist=True,
            verbose=False,
        )[0]
        pitch_result = self._pitch_model(frame.image, verbose=False)[0]
        detections = self._detections(player_result)
        if self._ball_slicer is not None:
            detections = tuple(
                detection
                for detection in detections
                if detection.object_class is not ObjectClass.BALL
            ) + self._ball_detections(self._ball_slicer(frame.image))
        return PerceptionResult(
            frame_index=frame.index,
            detections=detections,
            pitch_keypoints=self._keypoints(pitch_result),
        )

    def _infer_ball_slice(self, image: np.ndarray) -> Any:
        supervision = importlib.import_module("supervision")
        result = self._ball_model(image, verbose=False, conf=0.1)[0]
        return supervision.Detections.from_ultralytics(result)

    def _ball_detections(self, detections: Any) -> tuple[ImageDetection, ...]:
        coordinates = _to_numpy(detections.xyxy)
        confidence_values = detections.confidence
        if len(coordinates) == 0 or confidence_values is None:
            return ()
        confidences = _to_numpy(confidence_values)
        best_index = int(np.argmax(confidences))
        x_min, y_min, x_max, y_max = (
            max(0.0, float(value)) for value in coordinates[best_index]
        )
        return (
            ImageDetection(
                object_class=ObjectClass.BALL,
                confidence=float(confidences[best_index]),
                box=BoundingBox(
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                ),
                track_id=900_000,
            ),
        )

    def _detections(self, result: Any) -> tuple[ImageDetection, ...]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return ()
        coordinates = _to_numpy(boxes.xyxy)
        confidences = _to_numpy(boxes.conf)
        class_ids = _to_numpy(boxes.cls).astype(int)
        track_ids = (
            _to_numpy(boxes.id).astype(int)
            if boxes.id is not None
            else np.full(len(coordinates), -1)
        )
        detections: list[ImageDetection] = []
        for coordinates_row, confidence, class_id, track_id in zip(
            coordinates,
            confidences,
            class_ids,
            track_ids,
            strict=True,
        ):
            object_class = _CLASS_MAP.get(int(class_id))
            if object_class is None:
                continue
            x_min, y_min, x_max, y_max = (max(0.0, float(value)) for value in coordinates_row)
            detections.append(
                ImageDetection(
                    object_class=object_class,
                    confidence=float(confidence),
                    box=BoundingBox(
                        x_min=x_min,
                        y_min=y_min,
                        x_max=x_max,
                        y_max=y_max,
                    ),
                    track_id=int(track_id) if track_id >= 0 else None,
                )
            )
        return tuple(detections)

    def _keypoints(self, result: Any) -> tuple[PitchKeypoint, ...]:
        if result.keypoints is None:
            return ()
        keypoint_batches = _to_numpy(result.keypoints.xy)
        if len(keypoint_batches) == 0:
            return ()
        coordinates = keypoint_batches[0]
        confidence_values = result.keypoints.conf
        confidences = (
            _to_numpy(confidence_values)[0]
            if confidence_values is not None
            else np.ones(len(coordinates))
        )
        return tuple(
            PitchKeypoint(
                label=label,
                image_x=max(0.0, float(point[0])),
                image_y=max(0.0, float(point[1])),
                confidence=float(confidence),
            )
            for label, point, confidence in zip(
                ROBOFLOW_PITCH_LABELS,
                coordinates,
                confidences,
                strict=True,
            )
        )
