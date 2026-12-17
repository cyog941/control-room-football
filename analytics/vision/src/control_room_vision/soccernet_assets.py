"""Safe selection helpers for the public SoccerNet Game State archive."""

import re

_SEQUENCE_PATTERN = re.compile(r"^SNGS-\d{3}$")


def sequence_member_names(
    sequence: str,
    *,
    start_frame: int,
    frame_count: int,
) -> tuple[str, ...]:
    """Return the exact archive members needed for one bounded sequence window."""

    if not _SEQUENCE_PATTERN.fullmatch(sequence):
        raise ValueError("sequence must match SNGS-NNN")
    if start_frame <= 0:
        raise ValueError("start_frame must be positive")
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    stop_frame = start_frame + frame_count
    return (
        f"{sequence}/Labels-GameState.json",
        *(
            f"{sequence}/img1/{frame_index:06d}.jpg"
            for frame_index in range(start_frame, stop_frame)
        ),
    )
