#!/usr/bin/env python3
# pyright: reportUnknownMemberType=false
"""Freeze a full-frame ball confidence threshold on validation footage only."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.ball_calibration import (  # noqa: E402
    build_ball_threshold_evidence,
    calibrate_ball_threshold,
    calibrate_temporal_ball_threshold,
    validate_ball_validation_contract,
    validation_source_frame_indices,
    write_ball_threshold_evidence,
)
from control_room_vision.ball_dataset import (  # noqa: E402
    MatchSeparatedBallDatasetManifest,
)
from control_room_vision.ball_model import (  # noqa: E402
    UltralyticsBallTilePredictor,
)
from control_room_vision.ball_tracking import BallTemporalConfig  # noqa: E402
from control_room_vision.gamestate import (  # noqa: E402
    parse_soccernet_gamestate,
)
from control_room_vision.validation import (  # noqa: E402
    dependency_versions,
    hardware_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training-evidence", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--candidate-floor", type=float, default=0.001)
    parser.add_argument("--maximum-center-error-px", type=float, default=25)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--continuation-threshold", type=float, default=0.03)
    parser.add_argument(
        "--maximum-displacement-px-per-sample",
        type=float,
        default=120,
    )
    parser.add_argument("--maximum-gap-samples", type=int, default=0)
    parser.add_argument("--continuity-weight", type=float, default=1)
    parser.add_argument("--disable-velocity", action="store_true")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    required_files = (
        arguments.manifest,
        arguments.training_evidence,
        arguments.checkpoint,
        arguments.labels,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"calibration inputs are missing: {', '.join(missing)}"
        )
    if not arguments.frames_root.is_dir():
        raise FileNotFoundError(
            f"validation frames directory is missing: {arguments.frames_root}"
        )
    if arguments.output.exists():
        raise FileExistsError(
            f"threshold evidence already exists: {arguments.output}"
        )

    contract = validate_ball_validation_contract(
        training_evidence_path=arguments.training_evidence,
        dataset_manifest_path=arguments.manifest,
        checkpoint_path=arguments.checkpoint,
    )
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        arguments.manifest.read_text()
    )
    sequence = parse_soccernet_gamestate(arguments.labels)
    source_frame_indices = validation_source_frame_indices(
        manifest,
        sequence=sequence.name,
    )

    from ultralytics import YOLO

    predictor = UltralyticsBallTilePredictor(
        model=YOLO(str(arguments.checkpoint)),
        device=arguments.device,
        image_size=manifest.tile_size,
        confidence_floor=arguments.candidate_floor,
    )
    temporal_config: BallTemporalConfig | None = None
    if arguments.temporal:
        selected, temporal_config = calibrate_temporal_ball_threshold(
            manifest=manifest,
            sequence=sequence,
            frames_root=arguments.frames_root,
            predictor=predictor,
            candidate_floor=arguments.candidate_floor,
            maximum_center_error_px=arguments.maximum_center_error_px,
            temporal_template=BallTemporalConfig(
                activation_threshold=0,
                continuation_threshold=arguments.continuation_threshold,
                maximum_displacement_px_per_sample=(
                    arguments.maximum_displacement_px_per_sample
                ),
                nominal_frame_step=manifest.frame_stride,
                maximum_gap_samples=arguments.maximum_gap_samples,
                continuity_weight=arguments.continuity_weight,
                use_velocity=not arguments.disable_velocity,
            ),
        )
    else:
        selected = calibrate_ball_threshold(
            manifest=manifest,
            sequence=sequence,
            frames_root=arguments.frames_root,
            predictor=predictor,
            candidate_floor=arguments.candidate_floor,
            maximum_center_error_px=arguments.maximum_center_error_px,
        )
    evidence = build_ball_threshold_evidence(
        run_id=arguments.run_id,
        contract=contract,
        frame_count=len(source_frame_indices),
        candidate_floor=arguments.candidate_floor,
        maximum_center_error_px=arguments.maximum_center_error_px,
        selected=selected,
        temporal_config=temporal_config,
        dependency_versions=dependency_versions(),
        hardware=hardware_summary(),
    )
    write_ball_threshold_evidence(evidence, arguments.output)
    print(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
