#!/usr/bin/env python3
# pyright: reportUnknownMemberType=false
"""Replace a persisted ball layer only after the held-out release gate passes."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.ball_model import (  # noqa: E402
    UltralyticsBallTilePredictor,
)
from control_room_vision.ball_release import (  # noqa: E402
    replace_ball_track_window,
    validate_ball_release_contract,
)
from control_room_vision.persistence import (  # noqa: E402
    read_track_frames,
    write_track_frames,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-evidence", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--input-tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    required_files = (
        arguments.test_evidence,
        arguments.checkpoint,
        arguments.video,
        arguments.input_tracks,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"ball release inputs are missing: {', '.join(missing)}"
        )
    if arguments.output.exists():
        raise FileExistsError(
            f"released track output already exists: {arguments.output}"
        )

    contract = validate_ball_release_contract(
        test_evidence_path=arguments.test_evidence,
        checkpoint_path=arguments.checkpoint,
        policy_tile_size=arguments.tile_size,
    )
    frames = read_track_frames(arguments.input_tracks)

    from ultralytics import YOLO

    released = replace_ball_track_window(
        frames=frames,
        video_path=arguments.video,
        predictor=UltralyticsBallTilePredictor(
            model=YOLO(str(arguments.checkpoint)),
            device=arguments.device,
            image_size=contract.tile_size,
            confidence_floor=(
                contract.temporal_config.continuation_threshold
                if contract.temporal_config is not None
                else contract.frozen_threshold
            ),
        ),
        tile_size=contract.tile_size,
        confidence_threshold=contract.frozen_threshold,
        temporal_config=contract.temporal_config,
    )
    write_track_frames(released, arguments.output)
    print(
        json.dumps(
            {
                "test_run_id": contract.test_run_id,
                "checkpoint_sha256": contract.checkpoint_sha256,
                "frozen_threshold": contract.frozen_threshold,
                "frames": len(released),
                "ball_frames": sum(
                    any(item.object_class.value == "ball" for item in frame.objects)
                    for frame in released
                ),
                "output": str(arguments.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
