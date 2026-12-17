#!/usr/bin/env python3
"""Freeze v12 development after the immutable v11 qualification failure."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_policy_selection import (  # noqa: E402
    read_ball_candidate_cache,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierContract,
    BallReacquisitionVerifierSource,
)

BASE_CONTRACT = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v10-development-contract.json"
)
PREDECESSOR_FAILURE = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v11-failure-analysis.json"
)
SNGS080_CANDIDATES = Path(
    "artifacts/ball-training/ball-reacquisition-verifier-v11/"
    "qualification/SNGS-080-candidates.json.gz"
)
SNGS080_HOMOGRAPHIES = Path(
    "artifacts/ball-training/ball-reacquisition-verifier-v11/"
    "qualification/SNGS-080-homographies.json"
)
FOLDS = (
    ("SNGS-033", "SNGS-085", "SNGS-079", "SNGS-080"),
    ("SNGS-086", "SNGS-087", "SNGS-084"),
    ("SNGS-088", "SNGS-089", "SNGS-090"),
    ("SNGS-091", "SNGS-092", "SNGS-093"),
    ("SNGS-094", "SNGS-095", "SNGS-096"),
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _assert_sealed(sequence: str) -> None:
    labels_root = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "soccernet"
        / "gamestate-2024"
        / sequence
    )
    video = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "video"
        / "soccernet"
        / f"{sequence}.mp4"
    )
    if labels_root.exists() or video.exists():
        raise ValueError(f"held-out sequence is already local: {sequence}")


def _sngs080_source(
    *,
    checkpoint_sha256: str,
) -> BallReacquisitionVerifierSource:
    sequence = "SNGS-080"
    sequence_root = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "soccernet"
        / "gamestate-2024"
        / sequence
    )
    labels = sequence_root / "Labels-GameState.json"
    frames = sequence_root / "img1"
    candidates = _resolve(SNGS080_CANDIDATES)
    homographies = _resolve(SNGS080_HOMOGRAPHIES)
    for path in (labels, candidates, homographies):
        if not path.is_file():
            raise FileNotFoundError(path)
    cache = read_ball_candidate_cache(candidates)
    if (
        cache.sequence != sequence
        or cache.checkpoint_sha256 != checkpoint_sha256
        or cache.source_frame_indices != tuple(range(1, 751))
    ):
        raise ValueError("SNGS080 development candidate cache differs")
    if any(
        not (frames / f"{source_index:06d}.jpg").is_file()
        for source_index in cache.source_frame_indices
    ):
        raise FileNotFoundError("SNGS080 development frames are incomplete")
    return BallReacquisitionVerifierSource(
        sequence=sequence,
        candidate_sequence=sequence,
        labels_path=str(labels.relative_to(REPOSITORY_ROOT)),
        labels_sha256=sha256_file(labels),
        frames_root=str(frames.relative_to(REPOSITORY_ROOT)),
        first_source_frame=1,
        frame_count=750,
        candidate_cache_path=str(SNGS080_CANDIDATES),
        candidate_cache_sha256=sha256_file(candidates),
        homographies_path=str(SNGS080_HOMOGRAPHIES),
        homographies_sha256=sha256_file(homographies),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(f"v12 contract already exists: {output_path}")
    _assert_sealed("SNGS-081")
    _assert_sealed("SNGS-083")

    base_contract_path = _resolve(BASE_CONTRACT)
    failure_path = _resolve(PREDECESSOR_FAILURE)
    base = BallReacquisitionVerifierContract.model_validate_json(
        base_contract_path.read_text()
    )
    if base.experiment_id != "ball-reacquisition-verifier-v10":
        raise ValueError("v12 base contract is not v10")
    failure = json.loads(failure_path.read_text())
    if (
        failure.get("status") != "failed_not_promoted"
        or failure.get("test_access_status")
        != "not_downloaded_not_inspected"
    ):
        raise ValueError("v11 failure does not authorize v12 development")
    for source in base.sources:
        for path, expected in (
            (source.labels_path, source.labels_sha256),
            (source.candidate_cache_path, source.candidate_cache_sha256),
            (source.homographies_path, source.homographies_sha256),
        ):
            if sha256_file(_resolve(path)) != expected:
                raise ValueError(
                    f"v10 development source hash differs: {source.sequence}"
                )
    added = _sngs080_source(
        checkpoint_sha256=base.checkpoint_sha256,
    )
    by_sequence = {
        source.sequence: source for source in (*base.sources, added)
    }
    sources = tuple(
        by_sequence[sequence]
        for fold in FOLDS
        for sequence in fold
    )
    contract = BallReacquisitionVerifierContract(
        experiment_id="ball-reacquisition-verifier-v12",
        image_truth_policy=(
            "bbox_image_independent_of_pitch_validity_plus_or_minus_one_frame"
        ),
        image_truth_temporal_radius_frames=1,
        predecessor_failure_evidence_path=str(PREDECESSOR_FAILURE),
        predecessor_failure_evidence_sha256=sha256_file(failure_path),
        base_policy_contract_path=base.base_policy_contract_path,
        base_policy_contract_sha256=base.base_policy_contract_sha256,
        checkpoint_path=base.checkpoint_path,
        checkpoint_sha256=base.checkpoint_sha256,
        architecture=base.architecture,
        training=base.training,
        sources=sources,
        cross_validation_folds=FOLDS,
        qualification_sequence="SNGS-081",
        test_sequence="SNGS-083",
        qualification_minimum_precision=(
            base.qualification_minimum_precision
        ),
        qualification_minimum_recall=base.qualification_minimum_recall,
        test_minimum_precision=base.test_minimum_precision,
        test_minimum_recall=base.test_minimum_recall,
        product_non_regression_required=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(contract.model_dump_json(indent=2) + "\n")
    print(contract.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
