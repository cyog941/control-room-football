#!/usr/bin/env python3
# pyright: reportUnknownMemberType=false
"""Train the compact ball detector without opening the held-out test split."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.ball_training import (  # noqa: E402
    BallTrainingConfig,
    build_ball_training_evidence,
    write_ball_training_evidence,
)
from control_room_vision.validation import (  # noqa: E402
    dependency_versions,
    hardware_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--pretrained",
        type=Path,
        default=REPOSITORY_ROOT / "models" / "yolo26n.pt",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "ball-training",
    )
    parser.add_argument("--architecture", default="yolo26n-p2.yaml")
    parser.add_argument(
        "--initialization-mode",
        choices=("architecture_transfer", "checkpoint_continue"),
        default="architecture_transfer",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=41)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    config = BallTrainingConfig(
        run_id=arguments.run_id,
        dataset_yaml=arguments.dataset,
        dataset_manifest=arguments.manifest,
        pretrained_weights=arguments.pretrained,
        output_root=arguments.output_root,
        architecture=arguments.architecture,
        initialization_mode=arguments.initialization_mode,
        epochs=arguments.epochs,
        patience=arguments.patience,
        batch_size=arguments.batch_size,
        image_size=arguments.image_size,
        device=arguments.device,
        workers=arguments.workers,
        seed=arguments.seed,
    )
    required_paths = (
        config.dataset_yaml,
        config.dataset_manifest,
        config.pretrained_weights,
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"training inputs are missing: {', '.join(missing)}")
    run_root = config.output_root / config.run_id
    if run_root.exists():
        raise FileExistsError(f"training run already exists: {run_root}")

    from ultralytics import YOLO

    model = YOLO(str(config.model_source()))
    if config.requires_architecture_transfer:
        model.load(str(config.pretrained_weights))
    model.train(**config.ultralytics_arguments())

    results_csv = run_root / "results.csv"
    best_checkpoint = run_root / "weights" / "best.pt"
    evidence = build_ball_training_evidence(
        config=config,
        results_csv=results_csv,
        best_checkpoint=best_checkpoint,
        dependency_versions=dependency_versions(),
        hardware=hardware_summary(),
    )
    evidence_path = run_root / "training-evidence.json"
    write_ball_training_evidence(evidence, evidence_path)
    print(
        json.dumps(
            {
                "run_id": evidence.run_id,
                "best_checkpoint": evidence.best_checkpoint_path,
                "selected_validation": evidence.selected_validation.model_dump(),
                "test_status": evidence.test_status,
                "evidence": str(evidence_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
