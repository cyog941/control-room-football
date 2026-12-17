"""Framework-neutral full-frame tiled inference for one visible match ball."""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from control_room_vision.ball_dataset import full_frame_tiles
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)

BallTilePredictor = Callable[
    [NDArray[np.uint8]],
    tuple[ImageDetection, ...],
]


@runtime_checkable
class BallTileBatchPredictor(Protocol):
    """Optional capability for one model call across every frame tile."""

    def predict_batch(
        self,
        images: tuple[NDArray[np.uint8], ...],
    ) -> tuple[tuple[ImageDetection, ...], ...]:
        """Return one detection tuple for each input tile."""

        ...


def infer_full_frame_ball(
    image: NDArray[np.uint8],
    *,
    predictor: BallTilePredictor,
    tile_size: int,
    confidence_threshold: float,
) -> ImageDetection | None:
    """Run the training-aligned grid and publish only its strongest candidate."""

    candidates = infer_full_frame_ball_candidates(
        image,
        predictor=predictor,
        tile_size=tile_size,
        confidence_threshold=confidence_threshold,
    )
    return candidates[0] if candidates else None


def infer_full_frame_ball_candidates(
    image: NDArray[np.uint8],
    *,
    predictor: BallTilePredictor,
    tile_size: int,
    confidence_threshold: float,
) -> tuple[ImageDetection, ...]:
    """Return every translated full-frame candidate in confidence order."""

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence threshold must be between zero and one")
    image_height, image_width = image.shape[:2]
    tiles = full_frame_tiles(
        image_width,
        image_height,
        tile_size,
    )
    tile_images = tuple(
        image[
            tile_y : tile_y + tile_height,
            tile_x : tile_x + tile_width,
        ]
        for tile_x, tile_y, tile_width, tile_height in tiles
    )
    if isinstance(predictor, BallTileBatchPredictor):
        tile_outputs = predictor.predict_batch(tile_images)
    else:
        tile_outputs = tuple(predictor(tile) for tile in tile_images)
    if len(tile_outputs) != len(tiles):
        raise ValueError("tile predictor output count must match input tiles")

    candidates: list[ImageDetection] = []
    for (
        (tile_x, tile_y, _tile_width, _tile_height),
        detections,
    ) in zip(
        tiles,
        tile_outputs,
        strict=True,
    ):
        for detection in detections:
            if detection.object_class is not ObjectClass.BALL:
                raise ValueError("tile predictor must return only ball candidates")
            if detection.confidence < confidence_threshold:
                continue
            x_min = min(
                float(image_width),
                tile_x + detection.box.x_min,
            )
            y_min = min(
                float(image_height),
                tile_y + detection.box.y_min,
            )
            x_max = min(
                float(image_width),
                tile_x + detection.box.x_max,
            )
            y_max = min(
                float(image_height),
                tile_y + detection.box.y_max,
            )
            if x_max <= x_min or y_max <= y_min:
                continue
            candidates.append(
                ImageDetection(
                    object_class=ObjectClass.BALL,
                    confidence=detection.confidence,
                    box=BoundingBox(
                        x_min=x_min,
                        y_min=y_min,
                        x_max=x_max,
                        y_max=y_max,
                    ),
                )
            )
    return tuple(
        sorted(
            candidates,
            key=lambda candidate: candidate.confidence,
            reverse=True,
        )
    )
