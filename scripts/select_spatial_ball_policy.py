#!/usr/bin/env python3
# pyright: reportUnknownMemberType=false
"""Select one pitch-aware causal ball policy across declared sources."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_calibration import (  # noqa: E402
    ball_truth_by_frame,
    infer_ball_source_frame_candidates,
)
from control_room_vision.ball_model import (  # noqa: E402
    UltralyticsBallTilePredictor,
)
from control_room_vision.ball_policy_selection import (  # noqa: E402
    BallCandidateCache,
    BallPolicySequenceScore,
    development_source_frame_indices,
    read_ball_candidate_cache,
    score_ball_policy_development_sequence,
    write_ball_candidate_cache,
)
from control_room_vision.ball_spatial_filter import (  # noqa: E402
    filter_ball_candidates_to_pitch,
)
from control_room_vision.gamestate import (  # noqa: E402
    parse_soccernet_gamestate,
)
from control_room_vision.homography_import import (  # noqa: E402
    read_ground_homographies,
)
from control_room_vision.spatial_ball_policy_selection import (  # noqa: E402
    SpatialBallPolicyDevelopmentContract,
    SpatialBallPolicyDevelopmentScore,
    build_spatial_ball_policy_grid,
    select_robust_spatial_ball_policy,
    validate_spatial_development_calibration,
)
from control_room_vision.validation import (  # noqa: E402
    dependency_versions,
    hardware_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-cache-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    return parser


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPOSITORY_ROOT / candidate


def _cache_matches_contract(
    *,
    cache: BallCandidateCache,
    contract: SpatialBallPolicyDevelopmentContract,
    sequence: str,
    source_frame_indices: tuple[int, ...],
) -> bool:
    expected_candidate_frames = {
        source_frame_index - 1 for source_frame_index in source_frame_indices
    }
    return (
        cache.sequence == sequence
        and cache.checkpoint_sha256 == contract.checkpoint_sha256
        and cache.candidate_floor == contract.candidate_floor
        and cache.tile_size == contract.tile_size
        and cache.maximum_detections == contract.maximum_detections
        and cache.source_frame_indices == source_frame_indices
        and set(cache.candidates_by_frame) == expected_candidate_frames
    )


def _leading_policy(
    scores: tuple[SpatialBallPolicyDevelopmentScore, ...],
) -> SpatialBallPolicyDevelopmentScore:
    return max(
        scores,
        key=lambda score: (
            min(item.f1 for item in score.sequences),
            sum(item.f1 for item in score.sequences),
            min(item.precision for item in score.sequences),
            min(item.recall for item in score.sequences),
        ),
    )


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.output.exists():
        raise FileExistsError(
            f"development evidence already exists: {arguments.output}"
        )
    contract = SpatialBallPolicyDevelopmentContract.model_validate_json(
        arguments.contract.read_text()
    )
    checkpoint = _resolve(contract.checkpoint_path)
    training_evidence = _resolve(contract.training_evidence_path)
    if sha256_file(checkpoint) != contract.checkpoint_sha256:
        raise ValueError("checkpoint hash differs from development contract")
    if sha256_file(training_evidence) != contract.training_evidence_sha256:
        raise ValueError(
            "training evidence hash differs from development contract"
        )

    policies = build_spatial_ball_policy_grid(contract)
    scores_by_policy: list[list[BallPolicySequenceScore]] = [
        [] for _ in policies
    ]
    source_evidence: list[dict[str, object]] = []
    predictor: UltralyticsBallTilePredictor | None = None
    arguments.candidate_cache_dir.mkdir(parents=True, exist_ok=True)

    for source in contract.sources:
        source_indices = development_source_frame_indices(source)
        labels_path = _resolve(source.labels_path)
        frames_root = _resolve(source.frames_root)
        video_path = _resolve(source.video_path)
        homographies_path = _resolve(source.homographies_path)
        for required_file in (labels_path, video_path, homographies_path):
            if not required_file.is_file():
                raise FileNotFoundError(required_file)
        if not frames_root.is_dir():
            raise FileNotFoundError(frames_root)

        sequence = parse_soccernet_gamestate(labels_path)
        homographies = read_ground_homographies(homographies_path)
        calibration_coverage = validate_spatial_development_calibration(
            contract=contract,
            homographies=homographies,
            source_video_path=video_path,
        )
        cache_path = arguments.candidate_cache_dir / f"{source.sequence}.json.gz"
        if cache_path.exists():
            cache = read_ball_candidate_cache(cache_path)
            if not _cache_matches_contract(
                cache=cache,
                contract=contract,
                sequence=source.sequence,
                source_frame_indices=source_indices,
            ):
                raise ValueError(
                    f"candidate cache differs from contract: {cache_path}"
                )
            candidates = cache.candidates_by_frame
        else:
            if predictor is None:
                from ultralytics import YOLO

                predictor = UltralyticsBallTilePredictor(
                    model=YOLO(str(checkpoint)),
                    device=arguments.device,
                    image_size=contract.tile_size,
                    confidence_floor=contract.candidate_floor,
                    maximum_detections=contract.maximum_detections,
                )
            candidates = infer_ball_source_frame_candidates(
                frames_root=frames_root,
                source_frame_indices=source_indices,
                predictor=predictor,
                tile_size=contract.tile_size,
                confidence_threshold=contract.candidate_floor,
            )
            write_ball_candidate_cache(
                BallCandidateCache(
                    sequence=source.sequence,
                    checkpoint_sha256=contract.checkpoint_sha256,
                    candidate_floor=contract.candidate_floor,
                    tile_size=contract.tile_size,
                    maximum_detections=contract.maximum_detections,
                    source_frame_indices=source_indices,
                    candidates_by_frame=candidates,
                ),
                cache_path,
            )

        truth = ball_truth_by_frame(
            sequence,
            frame_indices=tuple(index - 1 for index in source_indices),
        )
        spatial_parameters = {
            (
                policy.pitch_margin_m,
                policy.maximum_homography_age_frames,
            )
            for policy in policies
        }
        spatial_candidates = {
            (pitch_margin_m, homography_age): filter_ball_candidates_to_pitch(
                candidates,
                homographies,
                pitch_margin_m=pitch_margin_m,
                maximum_homography_age_frames=homography_age,
            )
            for pitch_margin_m, homography_age in spatial_parameters
        }
        for index, policy in enumerate(policies):
            filtered = spatial_candidates[
                (
                    policy.pitch_margin_m,
                    policy.maximum_homography_age_frames,
                )
            ]
            scores_by_policy[index].append(
                score_ball_policy_development_sequence(
                    sequence=source.sequence,
                    frame_stride=source.frame_stride,
                    candidates_by_frame=filtered,
                    truth_by_frame=truth,
                    temporal_config=policy.temporal_config,
                    maximum_center_error_px=(
                        contract.maximum_center_error_px
                    ),
                )
            )
        source_evidence.append(
            {
                **source.model_dump(mode="json"),
                "source_video_sha256": sha256_file(video_path),
                "homography_sha256": sha256_file(homographies_path),
                "calibration_sample_coverage": calibration_coverage,
                "calibration_projection_count": len(homographies.projections),
                "candidate_cache_path": str(cache_path),
                "candidate_cache_sha256": sha256_file(cache_path),
                "ground_truth_ball_frames": sum(
                    bool(boxes) for boxes in truth.values()
                ),
            }
        )
        print(
            f"scored {source.sequence} across {len(policies)} policies",
            flush=True,
        )

    scores = tuple(
        SpatialBallPolicyDevelopmentScore(
            policy=policy,
            sequences=tuple(sequence_scores),
        )
        for policy, sequence_scores in zip(
            policies,
            scores_by_policy,
            strict=True,
        )
    )
    passing = tuple(
        score
        for score in scores
        if all(
            sequence.precision >= contract.minimum_precision
            and sequence.recall >= contract.minimum_recall
            for sequence in score.sequences
        )
    )
    selected = (
        select_robust_spatial_ball_policy(
            scores,
            minimum_precision=contract.minimum_precision,
            minimum_recall=contract.minimum_recall,
        )
        if passing
        else None
    )
    leading = _leading_policy(scores)
    payload = {
        "schema_version": "1.0",
        "experiment_id": contract.experiment_id,
        "status": "passed" if selected is not None else "failed",
        "selection_policy": (
            "maximize_minimum_sequence_f1_subject_to_every_sequence_"
            "passing_precision_and_recall_gates"
        ),
        "contract_path": str(arguments.contract),
        "contract_sha256": sha256_file(arguments.contract),
        "checkpoint_sha256": contract.checkpoint_sha256,
        "training_evidence_sha256": contract.training_evidence_sha256,
        "candidate_floor": contract.candidate_floor,
        "tile_size": contract.tile_size,
        "maximum_detections": contract.maximum_detections,
        "maximum_center_error_px": contract.maximum_center_error_px,
        "minimum_precision": contract.minimum_precision,
        "minimum_recall": contract.minimum_recall,
        "candidate_policy_count": len(scores),
        "passing_policy_count": len(passing),
        "selected": (
            selected.model_dump(mode="json") if selected is not None else None
        ),
        "leading_candidate": leading.model_dump(mode="json"),
        "development_sources": source_evidence,
        "calibration_lineage": contract.calibration_lineage.model_dump(
            mode="json"
        ),
        "minimum_calibration_sample_coverage": (
            contract.minimum_calibration_sample_coverage
        ),
        "dependency_versions": dependency_versions(),
        "hardware": hardware_summary(),
        "device": arguments.device,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
