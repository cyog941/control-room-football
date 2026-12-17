from pathlib import Path

import cv2
import numpy as np
import pytest
from control_room_vision.ball_candidate_materialization import (
    materialize_ball_candidate_cache,
)
from control_room_vision.ball_policy_selection import (
    read_ball_candidate_cache,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


class FixedPredictor:
    def __call__(self, _image: np.ndarray) -> tuple[ImageDetection, ...]:
        return (
            ImageDetection(
                object_class=ObjectClass.BALL,
                confidence=0.7,
                box=BoundingBox(
                    x_min=10,
                    y_min=10,
                    x_max=20,
                    y_max=20,
                ),
            ),
        )


def test_materialization_writes_hash_bound_candidates_once(
    tmp_path: Path,
) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    for index in (1, 2):
        assert cv2.imwrite(
            str(frames / f"{index:06d}.jpg"),
            np.zeros((640, 640, 3), dtype=np.uint8),
        )
    output = tmp_path / "candidates.json.gz"

    cache = materialize_ball_candidate_cache(
        sequence="SNGS-092",
        frames_root=frames,
        source_frame_indices=(1, 2),
        checkpoint_sha256="a" * 64,
        candidate_floor=0.001,
        tile_size=640,
        maximum_detections=50,
        predictor=FixedPredictor(),
        output=output,
    )

    assert cache.source_frame_indices == (1, 2)
    assert set(cache.candidates_by_frame) == {0, 1}
    assert read_ball_candidate_cache(output) == cache
    with pytest.raises(FileExistsError, match="already exists"):
        materialize_ball_candidate_cache(
            sequence="SNGS-092",
            frames_root=frames,
            source_frame_indices=(1, 2),
            checkpoint_sha256="a" * 64,
            candidate_floor=0.001,
            tile_size=640,
            maximum_detections=50,
            predictor=FixedPredictor(),
            output=output,
        )
