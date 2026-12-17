#!/usr/bin/env python3
# pyright: reportUnknownMemberType=false
"""Publish a product ball layer only from sealed spatial release evidence."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_model import (  # noqa: E402
    UltralyticsBallTilePredictor,
)
from control_room_vision.homography_import import (  # noqa: E402
    read_ground_homographies,
)
from control_room_vision.persistence import (  # noqa: E402
    read_track_frames,
    write_track_frames,
)
from control_room_vision.spatial_ball_policy import (  # noqa: E402
    validate_spatial_calibration_evidence,
)
from control_room_vision.spatial_ball_release import (  # noqa: E402
    replace_spatial_ball_track_window,
    validate_spatial_ball_release_lineage,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--training-evidence", type=Path, required=True)
    parser.add_argument("--development-evidence", type=Path, required=True)
    parser.add_argument("--qualification-evidence", type=Path, required=True)
    parser.add_argument("--qualification-evidence-sha256", required=True)
    parser.add_argument("--test-evidence", type=Path, required=True)
    parser.add_argument("--test-evidence-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--homographies", type=Path, required=True)
    parser.add_argument("--input-tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-evidence-output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    required_files = (
        arguments.contract,
        arguments.training_evidence,
        arguments.development_evidence,
        arguments.qualification_evidence,
        arguments.test_evidence,
        arguments.checkpoint,
        arguments.video,
        arguments.homographies,
        arguments.input_tracks,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"spatial ball release inputs are missing: {', '.join(missing)}"
        )
    for output in (arguments.output, arguments.release_evidence_output):
        if output.exists():
            raise FileExistsError(f"spatial ball release output exists: {output}")

    lineage = validate_spatial_ball_release_lineage(
        contract_path=arguments.contract,
        training_evidence_path=arguments.training_evidence,
        development_evidence_path=arguments.development_evidence,
        checkpoint_path=arguments.checkpoint,
        qualification_evidence_path=arguments.qualification_evidence,
        qualification_evidence_sha256=(
            arguments.qualification_evidence_sha256
        ),
        test_evidence_path=arguments.test_evidence,
        test_evidence_sha256=arguments.test_evidence_sha256,
    )
    homographies = read_ground_homographies(arguments.homographies)
    calibration_coverage = validate_spatial_calibration_evidence(
        lineage=lineage.policy,
        homographies=homographies,
        source_video_path=arguments.video,
    )
    source_frames = read_track_frames(arguments.input_tracks)

    from ultralytics import YOLO

    contract = lineage.policy.contract
    released = replace_spatial_ball_track_window(
        frames=source_frames,
        video_path=arguments.video,
        predictor=UltralyticsBallTilePredictor(
            model=YOLO(str(arguments.checkpoint)),
            device=arguments.device,
            image_size=contract.tile_size,
            confidence_floor=lineage.policy.ball_policy.candidate_floor,
            maximum_detections=contract.maximum_detections,
        ),
        tile_size=contract.tile_size,
        candidate_floor=lineage.policy.ball_policy.candidate_floor,
        temporal_config=lineage.policy.ball_policy.temporal_config,
        homographies=homographies,
        spatial_filter_policy=contract.spatial_filter_policy,
    )
    write_track_frames(released, arguments.output)
    payload = {
        "schema_version": "1.0",
        "status": "released",
        "experiment_id": lineage.policy.ball_policy.experiment_id,
        "test_run_id": lineage.test_evidence.run_id,
        "contract_path": str(arguments.contract),
        "contract_sha256": lineage.policy.ball_policy.contract_sha256,
        "training_evidence_sha256": (
            lineage.policy.ball_policy.training_evidence_sha256
        ),
        "development_evidence_sha256": (
            contract.development_selection_evidence.sha256
            if contract.development_selection_evidence is not None
            else None
        ),
        "qualification_evidence_sha256": (
            lineage.qualification_evidence_sha256
        ),
        "test_evidence_sha256": lineage.test_evidence_sha256,
        "checkpoint_sha256": lineage.policy.ball_policy.checkpoint_sha256,
        "source_video_sha256": sha256_file(arguments.video),
        "homography_sha256": sha256_file(arguments.homographies),
        "calibration_sample_coverage": calibration_coverage,
        "input_tracks_sha256": sha256_file(arguments.input_tracks),
        "output_tracks_sha256": sha256_file(arguments.output),
        "tile_size": contract.tile_size,
        "maximum_detections": contract.maximum_detections,
        "candidate_floor": lineage.policy.ball_policy.candidate_floor,
        "temporal_config": (
            lineage.policy.ball_policy.temporal_config.model_dump(mode="json")
        ),
        "spatial_filter_policy": contract.spatial_filter_policy.model_dump(
            mode="json"
        ),
        "frames": len(released),
        "ball_frames": sum(
            any(item.object_class.value == "ball" for item in frame.objects)
            for frame in released
        ),
        "output": str(arguments.output),
    }
    arguments.release_evidence_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    arguments.release_evidence_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
