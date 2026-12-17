#!/usr/bin/env python3
# pyright: reportUnknownMemberType=false
"""Select one causal ball policy across declared development sequences."""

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
    BallPolicyDevelopmentContract,
    BallPolicyDevelopmentScore,
    BallPolicySequenceScore,
    build_ball_policy_grid,
    development_source_frame_indices,
    read_ball_candidate_cache,
    score_ball_policy_development_sequence,
    select_robust_ball_policy,
    write_ball_candidate_cache,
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
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-cache-dir", type=Path)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    return parser


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPOSITORY_ROOT / candidate


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.output.exists():
        raise FileExistsError(
            f"development evidence already exists: {arguments.output}"
        )
    contract = BallPolicyDevelopmentContract.model_validate_json(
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

    from ultralytics import YOLO

    predictor = UltralyticsBallTilePredictor(
        model=YOLO(str(checkpoint)),
        device=arguments.device,
        image_size=contract.tile_size,
        confidence_floor=contract.candidate_floor,
        maximum_detections=50,
    )
    policies = build_ball_policy_grid(contract)
    scores_by_policy: list[list[BallPolicySequenceScore]] = [
        [] for _ in policies
    ]
    for source in contract.sources:
        source_indices = development_source_frame_indices(source)
        labels = parse_soccernet_gamestate(_resolve(source.labels_path))
        cache_path = (
            arguments.candidate_cache_dir
            / f"{source.sequence}.json.gz"
            if arguments.candidate_cache_dir is not None
            else None
        )
        if cache_path is not None and cache_path.exists():
            cache = read_ball_candidate_cache(cache_path)
            if (
                cache.sequence != source.sequence
                or cache.checkpoint_sha256 != contract.checkpoint_sha256
                or cache.candidate_floor != contract.candidate_floor
                or cache.tile_size != contract.tile_size
                or cache.source_frame_indices != source_indices
            ):
                raise ValueError(
                    f"candidate cache differs from contract: {cache_path}"
                )
            candidates = cache.candidates_by_frame
        else:
            candidates = infer_ball_source_frame_candidates(
                frames_root=_resolve(source.frames_root),
                source_frame_indices=source_indices,
                predictor=predictor,
                tile_size=contract.tile_size,
                confidence_threshold=contract.candidate_floor,
            )
            if cache_path is not None:
                write_ball_candidate_cache(
                    BallCandidateCache(
                        sequence=source.sequence,
                        checkpoint_sha256=contract.checkpoint_sha256,
                        candidate_floor=contract.candidate_floor,
                        tile_size=contract.tile_size,
                        source_frame_indices=source_indices,
                        candidates_by_frame=candidates,
                    ),
                    cache_path,
                )
        truth = ball_truth_by_frame(
            labels,
            frame_indices=tuple(index - 1 for index in source_indices),
        )
        for index, policy in enumerate(policies):
            scores_by_policy[index].append(
                score_ball_policy_development_sequence(
                    sequence=source.sequence,
                    frame_stride=source.frame_stride,
                    candidates_by_frame=candidates,
                    truth_by_frame=truth,
                    temporal_config=policy,
                    maximum_center_error_px=(
                        contract.maximum_center_error_px
                    ),
                )
            )
        print(f"scored {source.sequence} across {len(policies)} policies")

    scores = tuple(
        BallPolicyDevelopmentScore(
            temporal_config=policy,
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
        select_robust_ball_policy(
            scores,
            minimum_precision=contract.minimum_precision,
            minimum_recall=contract.minimum_recall,
        )
        if passing
        else None
    )
    leading = max(
        scores,
        key=lambda score: (
            min(item.f1 for item in score.sequences),
            sum(item.f1 for item in score.sequences),
        ),
    )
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
        "maximum_center_error_px": contract.maximum_center_error_px,
        "minimum_precision": contract.minimum_precision,
        "minimum_recall": contract.minimum_recall,
        "candidate_policy_count": len(scores),
        "passing_policy_count": len(passing),
        "selected": (
            selected.model_dump(mode="json") if selected is not None else None
        ),
        "leading_candidate": leading.model_dump(mode="json"),
        "development_sources": [
            source.model_dump(mode="json") for source in contract.sources
        ],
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
