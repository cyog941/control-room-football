from pathlib import Path

import pytest
from control_room_vision.video import (
    InvalidVideoMetadataError,
    VideoOpenError,
    iter_frames,
    read_video_metadata,
)


def test_iter_frames_preserves_index_and_timestamp(video_fixture: Path) -> None:
    frames = list(iter_frames(video_fixture))

    assert [frame.index for frame in frames] == [0, 1, 2]
    assert [round(frame.timestamp_s, 2) for frame in frames] == [0.0, 0.04, 0.08]
    assert frames[0].image.shape == (64, 96, 3)


def test_read_video_metadata(video_fixture: Path) -> None:
    metadata = read_video_metadata(video_fixture)

    assert metadata.width == 96
    assert metadata.height == 64
    assert metadata.fps == pytest.approx(25.0)
    assert metadata.frame_count == 3


def test_missing_video_raises_actionable_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing.mp4"

    with pytest.raises(VideoOpenError, match="Could not open video"):
        list(iter_frames(missing))


def test_zero_fps_is_rejected(monkeypatch: pytest.MonkeyPatch, video_fixture: Path) -> None:
    import control_room_vision.video as video_module

    class ZeroFpsCapture:
        def isOpened(self) -> bool:
            return True

        def get(self, property_id: int) -> float:
            return 0.0

        def release(self) -> None:
            return None

    monkeypatch.setattr(video_module.cv2, "VideoCapture", lambda _: ZeroFpsCapture())

    with pytest.raises(InvalidVideoMetadataError, match="fps must be positive"):
        list(iter_frames(video_fixture))

