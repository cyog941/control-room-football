#!/usr/bin/env python3
"""Materialize one hash-bound full-rate ball candidate cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_candidate_materialization import (  # noqa: E402
    materialize_ball_candidate_cache,
)
from control_room_vision.ball_model import (  # noqa: E402
    UltralyticsBallTilePredictor,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-source-frame", type=int, default=1)
    parser.add_argument("--frame-count", type=int, default=750)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--candidate-floor", type=float, default=0.001)
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--maximum-detections", type=int, default=50)
    parser.add_argument(
        "--device",
        choices=("mps", "cuda", "cpu"),
        default="mps",
    )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if not arguments.frames_root.is_dir():
        raise FileNotFoundError(
            f"source frames are missing: {arguments.frames_root}"
        )
    if not arguments.checkpoint.is_file():
        raise FileNotFoundError(
            f"checkpoint is missing: {arguments.checkpoint}"
        )
    if arguments.first_source_frame < 1:
        raise ValueError("first source frame must be positive")
    if arguments.frame_count < 1 or arguments.frame_stride < 1:
        raise ValueError("frame count and stride must be positive")
    source_indices = tuple(
        range(
            arguments.first_source_frame,
            arguments.first_source_frame + arguments.frame_count,
            arguments.frame_stride,
        )
    )
    from ultralytics import YOLO

    predictor = UltralyticsBallTilePredictor(
        model=YOLO(str(arguments.checkpoint)),
        device=arguments.device,
        image_size=arguments.tile_size,
        confidence_floor=arguments.candidate_floor,
        maximum_detections=arguments.maximum_detections,
    )
    cache = materialize_ball_candidate_cache(
        sequence=arguments.sequence,
        frames_root=arguments.frames_root,
        source_frame_indices=source_indices,
        checkpoint_sha256=sha256_file(arguments.checkpoint),
        candidate_floor=arguments.candidate_floor,
        tile_size=arguments.tile_size,
        maximum_detections=arguments.maximum_detections,
        predictor=predictor,
        output=arguments.output,
    )
    print(
        json.dumps(
            {
                "status": "written",
                "sequence": cache.sequence,
                "frame_count": len(cache.source_frame_indices),
                "candidate_frame_count": sum(
                    bool(items)
                    for items in cache.candidates_by_frame.values()
                ),
                "output": str(arguments.output),
                "output_sha256": sha256_file(arguments.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
