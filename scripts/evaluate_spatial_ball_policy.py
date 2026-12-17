#!/usr/bin/env python3
# pyright: reportUnknownMemberType=false
"""Evaluate a frozen pitch-aware causal ball policy on one declared gate."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_calibration import (  # noqa: E402
    ball_truth_by_frame,
    infer_ball_source_frame_candidates,
)
from control_room_vision.ball_evaluation import (  # noqa: E402
    BallFullFrameTestMetrics,
)
from control_room_vision.ball_model import (  # noqa: E402
    UltralyticsBallTilePredictor,
)
from control_room_vision.ball_policy import (  # noqa: E402
    authorize_ball_policy_test,
    build_ball_policy_gate_evidence,
    policy_source_frame_indices,
)
from control_room_vision.gamestate import (  # noqa: E402
    parse_soccernet_gamestate,
)
from control_room_vision.homography_import import (  # noqa: E402
    read_ground_homographies,
)
from control_room_vision.spatial_ball_policy import (  # noqa: E402
    evaluate_spatial_ball_policy_candidates,
    validate_spatial_ball_policy_lineage,
    validate_spatial_calibration_evidence,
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
    parser.add_argument("--development-evidence", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--homographies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification-evidence", type=Path)
    parser.add_argument("--qualification-evidence-sha256")
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.output.exists():
        raise FileExistsError(
            f"spatial policy evidence already exists: {arguments.output}"
        )
    required_files = (
        arguments.contract,
        arguments.training_evidence,
        arguments.checkpoint,
        arguments.labels,
        arguments.video,
        arguments.homographies,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"spatial policy inputs are missing: {', '.join(missing)}"
        )
    if not arguments.frames_root.is_dir():
        raise FileNotFoundError(
            f"policy frames directory is missing: {arguments.frames_root}"
        )

    lineage = validate_spatial_ball_policy_lineage(
        contract_path=arguments.contract,
        training_evidence_path=arguments.training_evidence,
        checkpoint_path=arguments.checkpoint,
        development_evidence_path=arguments.development_evidence,
    )
    if arguments.tile_size != lineage.contract.tile_size:
        raise ValueError("tile size differs from frozen spatial policy")
    if arguments.phase == "test":
        if (
            arguments.qualification_evidence is None
            or arguments.qualification_evidence_sha256 is None
        ):
            raise ValueError(
                "test phase requires frozen qualification evidence and hash"
            )
        authorize_ball_policy_test(
            contract_path=arguments.contract,
            training_evidence_path=arguments.training_evidence,
            checkpoint_path=arguments.checkpoint,
            qualification_evidence_path=arguments.qualification_evidence,
            qualification_evidence_sha256=(
                arguments.qualification_evidence_sha256
            ),
        )
    elif (
        arguments.qualification_evidence is not None
        or arguments.qualification_evidence_sha256 is not None
    ):
        raise ValueError(
            "validation phase must not receive qualification evidence"
        )

    homographies = read_ground_homographies(arguments.homographies)
    calibration_coverage = validate_spatial_calibration_evidence(
        lineage=lineage,
        homographies=homographies,
        source_video_path=arguments.video,
    )
    sequence = parse_soccernet_gamestate(arguments.labels)
    gate = (
        lineage.ball_policy.validation_gate
        if arguments.phase == "validation"
        else lineage.ball_policy.release_gate
    )
    if sequence.name != gate.sequence:
        raise ValueError("sequence differs from frozen spatial policy gate")
    source_frame_indices = policy_source_frame_indices(
        arguments.frames_root,
        frame_stride=gate.frame_stride,
    )

    from ultralytics import YOLO

    predictor = UltralyticsBallTilePredictor(
        model=YOLO(str(arguments.checkpoint)),
        device=arguments.device,
        image_size=arguments.tile_size,
        confidence_floor=lineage.ball_policy.candidate_floor,
        maximum_detections=lineage.contract.maximum_detections,
    )
    started = perf_counter()
    candidates = infer_ball_source_frame_candidates(
        frames_root=arguments.frames_root,
        source_frame_indices=source_frame_indices,
        predictor=predictor,
        tile_size=arguments.tile_size,
        confidence_threshold=lineage.ball_policy.candidate_floor,
    )
    truth = ball_truth_by_frame(
        sequence,
        frame_indices=tuple(index - 1 for index in source_frame_indices),
    )
    measured = evaluate_spatial_ball_policy_candidates(
        lineage=lineage,
        phase=arguments.phase,
        sequence=sequence.name,
        candidates_by_frame=candidates,
        truth_by_frame=truth,
        homographies=homographies,
    )
    elapsed_ms_per_frame = (
        (perf_counter() - started) * 1000 / len(source_frame_indices)
    )
    metrics = BallFullFrameTestMetrics(
        frame_count=len(source_frame_indices),
        ground_truth_ball_frames=sum(bool(boxes) for boxes in truth.values()),
        threshold=lineage.ball_policy.temporal_config.activation_threshold,
        true_positives=measured.true_positives,
        false_positives=measured.false_positives,
        false_negatives=measured.false_negatives,
        precision=measured.precision,
        recall=measured.recall,
        f1=measured.f1,
        end_to_end_ms_per_frame=elapsed_ms_per_frame,
    )
    evidence = build_ball_policy_gate_evidence(
        run_id=arguments.run_id,
        phase=arguments.phase,
        lineage=lineage.ball_policy,
        sequence=sequence.name,
        metrics=metrics,
        dependency_versions=dependency_versions(),
        hardware=hardware_summary(),
    )
    generation = homographies.generation
    assert generation is not None
    policy_mode = "pitch_aware_causal_constant_velocity"
    if lineage.ball_policy.temporal_config.reacquisition_threshold is not None:
        policy_mode += "_with_confident_reacquisition"
    payload = evidence.model_dump(mode="json") | {
        "policy_mode": policy_mode,
        "spatial_filter_policy": (
            lineage.contract.spatial_filter_policy.model_dump(mode="json")
        ),
        "homography_path": str(arguments.homographies),
        "homography_sha256": sha256_file(arguments.homographies),
        "calibration_sample_coverage": calibration_coverage,
        "calibration_projection_count": len(homographies.projections),
        "calibration_generation": generation.model_dump(mode="json"),
        "source_video_sha256": sha256_file(arguments.video),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
