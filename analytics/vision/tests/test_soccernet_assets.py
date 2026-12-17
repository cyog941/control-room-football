import pytest
from control_room_vision.soccernet_assets import sequence_member_names


def test_sequence_member_names_selects_labels_and_contiguous_professional_frames() -> None:
    members = sequence_member_names("SNGS-033", start_frame=1, frame_count=3)

    assert members == (
        "SNGS-033/Labels-GameState.json",
        "SNGS-033/img1/000001.jpg",
        "SNGS-033/img1/000002.jpg",
        "SNGS-033/img1/000003.jpg",
    )


@pytest.mark.parametrize(
    ("sequence", "start_frame", "frame_count"),
    [
        ("../outside", 1, 3),
        ("SNGS-033", 0, 3),
        ("SNGS-033", 1, 0),
        ("SNGS/033", 1, 3),
    ],
)
def test_sequence_member_names_rejects_unsafe_or_empty_requests(
    sequence: str,
    start_frame: int,
    frame_count: int,
) -> None:
    with pytest.raises(ValueError):
        sequence_member_names(
            sequence,
            start_frame=start_frame,
            frame_count=frame_count,
        )
