"""One-time materialization of detector candidates for frozen policy evidence."""

from pathlib import Path

from control_room_vision.ball_calibration import (
    infer_ball_source_frame_candidates,
)
from control_room_vision.ball_inference import BallTilePredictor
from control_room_vision.ball_policy_selection import (
    BallCandidateCache,
    write_ball_candidate_cache,
)


def materialize_ball_candidate_cache(
    *,
    sequence: str,
    frames_root: Path,
    source_frame_indices: tuple[int, ...],
    checkpoint_sha256: str,
    candidate_floor: float,
    tile_size: int,
    maximum_detections: int,
    predictor: BallTilePredictor,
    output: Path,
) -> BallCandidateCache:
    """Infer declared frames and persist an immutable candidate cache."""

    if output.exists():
        raise FileExistsError(f"ball candidate cache already exists: {output}")
    candidates = infer_ball_source_frame_candidates(
        frames_root=frames_root,
        source_frame_indices=source_frame_indices,
        predictor=predictor,
        tile_size=tile_size,
        confidence_threshold=candidate_floor,
    )
    cache = BallCandidateCache(
        sequence=sequence,
        checkpoint_sha256=checkpoint_sha256,
        candidate_floor=candidate_floor,
        tile_size=tile_size,
        maximum_detections=maximum_detections,
        source_frame_indices=source_frame_indices,
        candidates_by_frame=candidates,
    )
    write_ball_candidate_cache(cache, output)
    return cache
