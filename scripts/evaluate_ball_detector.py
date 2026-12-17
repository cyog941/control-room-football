#!/usr/bin/env python3
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
"""Evaluate one recorded checkpoint once on its reserved sequence split."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.ball_dataset import (  # noqa: E402
    MatchSeparatedBallDatasetManifest,
)
from control_room_vision.ball_evaluation import (  # noqa: E402
    BallTileTestMetrics,
    build_ball_test_evidence,
    evaluate_ball_test_sequence,
    validate_ball_test_contract,
    write_ball_test_evidence,
)
from control_room_vision.ball_model import (  # noqa: E402
    UltralyticsBallTilePredictor,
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
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training-evidence", type=Path, required=True)
    parser.add_argument("--threshold-evidence", type=Path, required=True)
    parser.add_argument("--threshold-evidence-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--workers", type=int, default=0)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    required_paths = (
        arguments.dataset,
        arguments.manifest,
        arguments.training_evidence,
        arguments.threshold_evidence,
        arguments.checkpoint,
        arguments.labels,
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"test inputs are missing: {', '.join(missing)}")
    if arguments.output.exists():
        raise FileExistsError(
            f"held-out evaluation evidence already exists: {arguments.output}"
        )
    if not arguments.frames_root.is_dir():
        raise FileNotFoundError(
            f"test frames directory is missing: {arguments.frames_root}"
        )

    contract = validate_ball_test_contract(
        training_evidence_path=arguments.training_evidence,
        threshold_evidence_path=arguments.threshold_evidence,
        threshold_evidence_sha256=arguments.threshold_evidence_sha256,
        dataset_manifest_path=arguments.manifest,
        checkpoint_path=arguments.checkpoint,
    )
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        arguments.manifest.read_text()
    )
    image_count = manifest.split_sample_counts["test"]
    instance_count = sum(
        entry.ball_count for entry in manifest.entries if entry.split == "test"
    )

    from ultralytics import YOLO

    model = YOLO(str(arguments.checkpoint))
    sequence = parse_soccernet_gamestate(arguments.labels)
    result = model.val(
        data=arguments.dataset,
        split="test",
        imgsz=arguments.image_size,
        batch=arguments.batch_size,
        device=arguments.device,
        workers=arguments.workers,
        plots=False,
        save_json=False,
        project=arguments.output.parent / "ultralytics",
        name=arguments.run_id,
        exist_ok=False,
        verbose=False,
    )
    tile_metrics = BallTileTestMetrics(
        image_count=image_count,
        instance_count=instance_count,
        precision_at_best_f1=float(result.box.mp),
        recall_at_best_f1=float(result.box.mr),
        map50=float(result.box.map50),
        map50_95=float(result.box.map),
        inference_ms_per_image=float(result.speed["inference"]),
    )
    full_frame_metrics = evaluate_ball_test_sequence(
        manifest=manifest,
        sequence=sequence,
        frames_root=arguments.frames_root,
        predictor=UltralyticsBallTilePredictor(
            model=model,
            device=arguments.device,
            image_size=manifest.tile_size,
            confidence_floor=(
                contract.temporal_config.continuation_threshold
                if contract.temporal_config is not None
                else contract.frozen_threshold
            ),
        ),
        frozen_threshold=contract.frozen_threshold,
        maximum_center_error_px=contract.maximum_center_error_px,
        temporal_config=contract.temporal_config,
    )
    evidence = build_ball_test_evidence(
        run_id=arguments.run_id,
        contract=contract,
        tile_metrics=tile_metrics,
        full_frame_metrics=full_frame_metrics,
        dependency_versions=dependency_versions(),
        hardware=hardware_summary(),
    )
    write_ball_test_evidence(evidence, arguments.output)
    print(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
