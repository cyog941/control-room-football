import numpy as np
import pytest
from control_room_vision.ball_inference import (
    infer_full_frame_ball,
    infer_full_frame_ball_candidates,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


class _GridPredictor:
    def __init__(
        self,
        outputs: tuple[tuple[ImageDetection, ...], ...],
    ) -> None:
        self.outputs = outputs
        self.index = 0

    def __call__(self, image: np.ndarray) -> tuple[ImageDetection, ...]:
        assert image.shape == (64, 64, 3)
        result = self.outputs[self.index]
        self.index += 1
        return result


class _BatchGridPredictor:
    def __init__(
        self,
        outputs: tuple[tuple[ImageDetection, ...], ...],
    ) -> None:
        self.outputs = outputs
        self.batch_calls = 0

    def __call__(self, image: np.ndarray) -> tuple[ImageDetection, ...]:
        pytest.fail("batched predictor should not be called tile by tile")

    def predict_batch(
        self,
        images: tuple[np.ndarray, ...],
    ) -> tuple[tuple[ImageDetection, ...], ...]:
        self.batch_calls += 1
        assert len(images) == 4
        assert all(image.shape == (64, 64, 3) for image in images)
        return self.outputs


def _detection(
    confidence: float,
    *,
    object_class: ObjectClass = ObjectClass.BALL,
) -> ImageDetection:
    return ImageDetection(
        object_class=object_class,
        confidence=confidence,
        box=BoundingBox(
            x_min=10,
            y_min=20,
            x_max=20,
            y_max=30,
        ),
    )


def test_full_frame_ball_inference_translates_the_best_grid_detection() -> None:
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    predictor = _GridPredictor(
        (
            (_detection(0.20),),
            (),
            (_detection(0.40),),
            (_detection(0.90),),
        )
    )

    result = infer_full_frame_ball(
        image,
        predictor=predictor,
        tile_size=64,
        confidence_threshold=0.30,
    )

    assert result is not None
    assert result.confidence == 0.90
    assert result.box == BoundingBox(
        x_min=74,
        y_min=84,
        x_max=84,
        y_max=94,
    )


def test_full_frame_ball_inference_returns_none_below_frozen_threshold() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    result = infer_full_frame_ball(
        image,
        predictor=_GridPredictor(((_detection(0.29),),)),
        tile_size=64,
        confidence_threshold=0.30,
    )

    assert result is None


def test_full_frame_ball_inference_rejects_non_ball_outputs() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="ball candidates"):
        infer_full_frame_ball(
            image,
            predictor=_GridPredictor(
                ((_detection(0.90, object_class=ObjectClass.PLAYER),),)
            ),
            tile_size=64,
            confidence_threshold=0.30,
        )


def test_full_frame_ball_inference_batches_grid_tiles_when_supported() -> None:
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    predictor = _BatchGridPredictor(
        (
            (),
            (_detection(0.40),),
            (),
            (_detection(0.90),),
        )
    )

    result = infer_full_frame_ball(
        image,
        predictor=predictor,
        tile_size=64,
        confidence_threshold=0.30,
    )

    assert predictor.batch_calls == 1
    assert result is not None
    assert result.confidence == 0.90
    assert result.box == BoundingBox(
        x_min=74,
        y_min=84,
        x_max=84,
        y_max=94,
    )


def test_full_frame_ball_candidates_preserve_ranked_alternatives() -> None:
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    predictor = _BatchGridPredictor(
        (
            (_detection(0.20),),
            (_detection(0.40),),
            (),
            (_detection(0.90),),
        )
    )

    results = infer_full_frame_ball_candidates(
        image,
        predictor=predictor,
        tile_size=64,
        confidence_threshold=0.30,
    )

    assert predictor.batch_calls == 1
    assert [result.confidence for result in results] == [0.90, 0.40]
    assert [result.box for result in results] == [
        BoundingBox(x_min=74, y_min=84, x_max=84, y_max=94),
        BoundingBox(x_min=74, y_min=20, x_max=84, y_max=30),
    ]
