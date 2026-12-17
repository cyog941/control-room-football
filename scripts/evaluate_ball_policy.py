#!/usr/bin/env python3
# pyright: reportUnknownMemberType=false
"""Evaluate a preregistered temporal ball policy without selecting parameters."""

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
from control_room_vision.ball_policy import (  # noqa: E402
    authorize_ball_policy_test,
    build_ball_policy_gate_evidence,
    evaluate_ball_policy_sequence,
    validate_ball_policy_lineage,
    write_ball_policy_gate_evidence,
)
from control_room_vision.gamestate import (  # noqa: E402
    parse_soccernet_gamestate,
)
from control_room_vision.validation import (  # noqa: E402
    dependency_versions,
    hardware_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("validation", "test"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--training-evidence", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification-evidence", type=Path)
    parser.add_argument("--qualification-evidence-sha256")
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    required_files = (
        arguments.contract,
        arguments.training_evidence,
        arguments.checkpoint,
        arguments.labels,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"policy inputs are missing: {', '.join(missing)}")
    if not arguments.frames_root.is_dir():
        raise FileNotFoundError(
            f"policy frames directory is missing: {arguments.frames_root}"
        )
    if arguments.output.exists():
        raise FileExistsError(f"policy evidence already exists: {arguments.output}")
    if arguments.tile_size <= 0:
        raise ValueError("tile size must be positive")

    if arguments.phase == "test":
        if (
            arguments.qualification_evidence is None
            or arguments.qualification_evidence_sha256 is None
        ):
            raise ValueError(
                "test phase requires frozen qualification evidence and hash"
            )
        lineage = authorize_ball_policy_test(
            contract_path=arguments.contract,
            training_evidence_path=arguments.training_evidence,
            checkpoint_path=arguments.checkpoint,
            qualification_evidence_path=arguments.qualification_evidence,
            qualification_evidence_sha256=(
                arguments.qualification_evidence_sha256
            ),
        )
    else:
        if (
            arguments.qualification_evidence is not None
            or arguments.qualification_evidence_sha256 is not None
        ):
            raise ValueError(
                "validation phase must not receive qualification evidence"
            )
        lineage = validate_ball_policy_lineage(
            contract_path=arguments.contract,
            training_evidence_path=arguments.training_evidence,
            checkpoint_path=arguments.checkpoint,
        )

    sequence = parse_soccernet_gamestate(arguments.labels)
    from ultralytics import YOLO

    predictor = UltralyticsBallTilePredictor(
        model=YOLO(str(arguments.checkpoint)),
        device=arguments.device,
        image_size=arguments.tile_size,
        confidence_floor=lineage.temporal_config.continuation_threshold,
    )
    metrics = evaluate_ball_policy_sequence(
        lineage=lineage,
        phase=arguments.phase,
        sequence=sequence,
        frames_root=arguments.frames_root,
        predictor=predictor,
        tile_size=arguments.tile_size,
    )
    evidence = build_ball_policy_gate_evidence(
        run_id=arguments.run_id,
        phase=arguments.phase,
        lineage=lineage,
        sequence=sequence.name,
        metrics=metrics,
        dependency_versions=dependency_versions(),
        hardware=hardware_summary(),
    )
    write_ball_policy_gate_evidence(evidence, arguments.output)
    print(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
