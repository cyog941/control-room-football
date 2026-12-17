"""Deterministic Parquet persistence for normalized tactical-state frames."""

from collections.abc import Iterable
from pathlib import Path

import polars as pl

from control_room_vision.contracts import TrackFrame

_FRAME_SCHEMA = {
    "match_id": pl.String,
    "frame_index": pl.UInt64,
    "timestamp_s": pl.Float64,
    "usable": pl.Boolean,
    "payload_json": pl.String,
}


def write_track_frames(frames: Iterable[TrackFrame], path: Path) -> None:
    """Write one self-describing row per frame while preserving empty observations."""

    rows = [
        {
            "match_id": frame.match_id,
            "frame_index": frame.frame_index,
            "timestamp_s": frame.timestamp_s,
            "usable": frame.quality.usable,
            "payload_json": frame.model_dump_json(),
        }
        for frame in frames
    ]
    table = pl.DataFrame(rows, schema=_FRAME_SCHEMA).sort("frame_index")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path)


def read_track_frames(path: Path) -> list[TrackFrame]:
    """Read, validate, and source-order persisted TrackFrames."""

    table = pl.read_parquet(path).sort("frame_index")
    payloads: list[str] = table.get_column("payload_json").to_list()
    return [TrackFrame.model_validate_json(payload) for payload in payloads]

