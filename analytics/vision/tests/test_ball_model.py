from typing import Any

import numpy as np
from control_room_vision.ball_model import UltralyticsBallTilePredictor
from control_room_vision.contracts import BoundingBox, ObjectClass


class _Boxes:
    def __init__(self) -> None:
        self.xyxy = np.asarray(
            (
                (10.0, 20.0, 30.0, 40.0),
                (50.0, 60.0, 70.0, 80.0),
            ),
            dtype=np.float32,
        )
        self.conf = np.asarray((0.82, 0.41), dtype=np.float32)
        self.cls = np.asarray((0, 1), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.xyxy)


class _Result:
    def __init__(self) -> None:
        self.boxes = _Boxes()


class _Model:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict(self, image: np.ndarray, **arguments: Any) -> list[_Result]:
        assert image.shape == (640, 640, 3)
        self.calls.append(arguments)
        return [_Result()]


def test_ultralytics_ball_predictor_publishes_only_class_zero_boxes() -> None:
    model = _Model()
    predictor = UltralyticsBallTilePredictor(
        model=model,
        device="cpu",
        image_size=640,
        confidence_floor=0.005,
    )

    detections = predictor(np.zeros((640, 640, 3), dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].object_class is ObjectClass.BALL
    assert detections[0].box == BoundingBox(
        x_min=10,
        y_min=20,
        x_max=30,
        y_max=40,
    )
    assert detections[0].confidence == np.float32(0.82)
    assert model.calls == [
        {
            "conf": 0.005,
            "device": "cpu",
            "imgsz": 640,
            "max_det": 20,
            "verbose": False,
        }
    ]


class _BatchModel:
    def __init__(self) -> None:
        self.batch_size = 0

    def predict(
        self,
        images: list[np.ndarray],
        **arguments: Any,
    ) -> list[_Result]:
        self.batch_size = len(images)
        assert arguments["conf"] == 0.005
        return [_Result() for _ in images]


def test_ultralytics_ball_predictor_runs_one_model_call_for_a_tile_batch() -> None:
    model = _BatchModel()
    predictor = UltralyticsBallTilePredictor(
        model=model,
        device="cpu",
        image_size=640,
        confidence_floor=0.005,
    )
    images = tuple(
        np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(6)
    )

    detections = predictor.predict_batch(images)

    assert model.batch_size == 6
    assert len(detections) == 6
    assert all(len(tile_detections) == 1 for tile_detections in detections)
