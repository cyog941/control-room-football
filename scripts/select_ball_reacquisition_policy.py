#!/usr/bin/env python3
"""Select a confidence-gated reacquisition policy on declared development data."""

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
)
from control_room_vision.ball_occlusion_development import (  # noqa: E402
    BallOcclusionDevelopmentContract,
)
from control_room_vision.ball_policy_selection import (  # noqa: E402
    BallPolicySequenceScore,
    read_ball_candidate_cache,
    score_ball_policy_development_sequence,
)
from control_room_vision.ball_reacquisition_policy_selection import (  # noqa: E402
    BallReacquisitionCandidateScore,
    BallReacquisitionDevelopmentContract,
    build_reacquisition_policy_grid,
    select_robust_reacquisition_policy,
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
from control_room_vision.spatial_ball_policy import (  # noqa: E402
    SpatialBallPolicyExperimentContract,
)
from control_room_vision.validation import (  # noqa: E402
    dependency_versions,
    hardware_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _resolve(declared: str) -> Path:
    path = Path(declared)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def _require_hash(path: Path, expected: str, *, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    if sha256_file(path) != expected:
        raise ValueError(f"{label} hash differs")


def _leading(
    scores: tuple[BallReacquisitionCandidateScore, ...],
) -> BallReacquisitionCandidateScore:
    return max(
        scores,
        key=lambda candidate: (
            min(score.f1 for score in candidate.sequences),
            sum(score.f1 for score in candidate.sequences),
            min(score.precision for score in candidate.sequences),
            min(score.recall for score in candidate.sequences),
            candidate.temporal_config.reacquisition_threshold or 0,
        ),
    )


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.output.exists():
        raise FileExistsError(
            f"development evidence already exists: {arguments.output}"
        )
    experiment = BallReacquisitionDevelopmentContract.model_validate_json(
        arguments.contract.read_text()
    )
    source_contract_path = _resolve(experiment.source_contract_path)
    base_contract_path = _resolve(experiment.base_policy_contract_path)
    _require_hash(
        source_contract_path,
        experiment.source_contract_sha256,
        label="source contract",
    )
    _require_hash(
        base_contract_path,
        experiment.base_policy_contract_sha256,
        label="base policy contract",
    )
    sources = BallOcclusionDevelopmentContract.model_validate_json(
        source_contract_path.read_text()
    )
    base = SpatialBallPolicyExperimentContract.model_validate_json(
        base_contract_path.read_text()
    )
    if (
        sources.v7_contract_path != experiment.base_policy_contract_path
        or sources.v7_contract_sha256
        != experiment.base_policy_contract_sha256
    ):
        raise ValueError("source contract does not bind the declared base policy")
    base_config = base.frozen_temporal_policy.temporal_config()
    policies = build_reacquisition_policy_grid(
        base_config=base_config,
        reacquisition_thresholds=experiment.reacquisition_thresholds,
    )
    scores_by_policy: list[list[BallPolicySequenceScore]] = [
        [] for _ in policies
    ]
    source_evidence: list[dict[str, object]] = []

    for source in sources.sources:
        labels_path = _resolve(source.labels_path)
        cache_path = _resolve(source.candidate_cache_path)
        homographies_path = _resolve(source.homographies_path)
        _require_hash(labels_path, source.labels_sha256, label="labels")
        _require_hash(
            cache_path,
            source.candidate_cache_sha256,
            label="candidate cache",
        )
        _require_hash(
            homographies_path,
            source.homographies_sha256,
            label="homographies",
        )
        sequence = parse_soccernet_gamestate(labels_path)
        cache = read_ball_candidate_cache(cache_path)
        if cache.sequence != source.candidate_sequence:
            raise ValueError("candidate cache sequence differs")
        if cache.checkpoint_sha256 != sources.v7_checkpoint_sha256:
            raise ValueError("candidate cache checkpoint differs")
        expected_frames = tuple(
            index - 1 for index in cache.source_frame_indices
        )
        if tuple(sorted(cache.candidates_by_frame)) != expected_frames:
            raise ValueError("candidate cache frames differ")
        homographies = read_ground_homographies(homographies_path)
        spatial = base.spatial_filter_policy
        filtered = filter_ball_candidates_to_pitch(
            cache.candidates_by_frame,
            homographies,
            pitch_margin_m=spatial.pitch_margin_m,
            maximum_homography_age_frames=(
                spatial.maximum_homography_age_frames
            ),
        )
        truth = ball_truth_by_frame(
            sequence,
            frame_indices=expected_frames,
        )
        for index, policy in enumerate(policies):
            scores_by_policy[index].append(
                score_ball_policy_development_sequence(
                    sequence=source.sequence,
                    frame_stride=1,
                    candidates_by_frame=filtered,
                    truth_by_frame=truth,
                    temporal_config=policy,
                    maximum_center_error_px=(
                        experiment.maximum_center_error_px
                    ),
                )
            )
        source_evidence.append(
            {
                "sequence": source.sequence,
                "candidate_sequence": source.candidate_sequence,
                "frame_count": len(expected_frames),
                "ground_truth_ball_frames": sum(
                    bool(boxes) for boxes in truth.values()
                ),
                "labels_sha256": source.labels_sha256,
                "candidate_cache_sha256": source.candidate_cache_sha256,
                "homographies_sha256": source.homographies_sha256,
            }
        )
        print(
            f"scored {source.sequence} across {len(policies)} policies",
            flush=True,
        )

    scores = tuple(
        BallReacquisitionCandidateScore(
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
        candidate
        for candidate in scores
        if all(
            score.precision >= experiment.minimum_precision
            and score.recall >= experiment.minimum_recall
            for score in candidate.sequences
        )
    )
    selected = (
        select_robust_reacquisition_policy(
            scores,
            minimum_precision=experiment.minimum_precision,
            minimum_recall=experiment.minimum_recall,
        )
        if passing
        else None
    )
    leading = _leading(scores)
    payload = {
        "schema_version": "1.0",
        "experiment_id": experiment.experiment_id,
        "status": "passed" if selected is not None else "failed",
        "selection_policy": (
            "maximize_minimum_sequence_f1_subject_to_every_sequence_"
            "passing_precision_and_recall_gates"
        ),
        "contract_path": str(arguments.contract),
        "contract_sha256": sha256_file(arguments.contract),
        "source_contract_path": experiment.source_contract_path,
        "source_contract_sha256": experiment.source_contract_sha256,
        "base_policy_contract_path": experiment.base_policy_contract_path,
        "base_policy_contract_sha256": (
            experiment.base_policy_contract_sha256
        ),
        "maximum_center_error_px": experiment.maximum_center_error_px,
        "minimum_precision": experiment.minimum_precision,
        "minimum_recall": experiment.minimum_recall,
        "candidate_policy_count": len(scores),
        "passing_policy_count": len(passing),
        "selected": (
            selected.model_dump(mode="json") if selected is not None else None
        ),
        "leading_candidate": leading.model_dump(mode="json"),
        "candidates": [
            candidate.model_dump(mode="json") for candidate in scores
        ],
        "development_sources": source_evidence,
        "dependency_versions": dependency_versions(),
        "hardware": hardware_summary(),
        "limitations": [
            "Development selection is not qualification or release evidence.",
            "SNGS-097 and SNGS-098 remain sealed and absent.",
            (
                "Reacquisition selects detector evidence; it does not publish "
                "a synthetic ball forecast."
            ),
        ],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
