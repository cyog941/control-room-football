from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from control_room_vision.backends.roboflow_sports import (
    ResearchDependencyError,
    RoboflowSportsBackend,
)
from control_room_vision.video import VideoFrame


def test_backend_construction_does_not_import_optional_models(tmp_path: Path) -> None:
    backend = RoboflowSportsBackend(
        player_model_path=tmp_path / "players.pt",
        pitch_model_path=tmp_path / "pitch.pt",
        device="cpu",
    )

    assert backend.name == "roboflow_sports_research"


def test_backend_reports_missing_weights_before_inference(tmp_path: Path) -> None:
    backend = RoboflowSportsBackend(
        player_model_path=tmp_path / "players.pt",
        pitch_model_path=tmp_path / "pitch.pt",
        device="cpu",
    )
    frame = VideoFrame(
        index=0,
        timestamp_s=0,
        image=np.zeros((64, 96, 3), dtype=np.uint8),
    )

    with pytest.raises(ResearchDependencyError, match="Player model not found"):
        backend.infer(frame)


def test_backend_treats_empty_pitch_prediction_as_no_keypoints(tmp_path: Path) -> None:
    backend = RoboflowSportsBackend(
        player_model_path=tmp_path / "players.pt",
        pitch_model_path=tmp_path / "pitch.pt",
        device="cpu",
    )
    result = SimpleNamespace(
        keypoints=SimpleNamespace(
            xy=np.empty((0, 32, 2), dtype=np.float32),
            conf=np.empty((0, 32), dtype=np.float32),
        )
    )

    assert backend._keypoints(result) == ()


def test_backend_requires_configured_dedicated_ball_weights(tmp_path: Path) -> None:
    player = tmp_path / "players.pt"
    pitch = tmp_path / "pitch.pt"
    player.touch()
    pitch.touch()
    backend = RoboflowSportsBackend(
        player_model_path=player,
        pitch_model_path=pitch,
        ball_model_path=tmp_path / "ball.pt",
        device="cpu",
    )

    with pytest.raises(ResearchDependencyError, match="Ball model not found"):
        backend._ensure_models()


def test_backend_selects_highest_confidence_dedicated_ball(tmp_path: Path) -> None:
    backend = RoboflowSportsBackend(
        player_model_path=tmp_path / "players.pt",
        pitch_model_path=tmp_path / "pitch.pt",
        device="cpu",
    )
    detections = SimpleNamespace(
        xyxy=np.asarray([[10, 20, 14, 24], [30, 40, 36, 46]], dtype=np.float32),
        confidence=np.asarray([0.4, 0.9], dtype=np.float32),
    )

    result = backend._ball_detections(detections)

    assert len(result) == 1
    assert result[0].object_class.value == "ball"
    assert result[0].track_id == 900_000
    assert result[0].box.x_min == 30
