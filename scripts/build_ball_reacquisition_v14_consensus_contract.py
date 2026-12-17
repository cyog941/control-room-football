#!/usr/bin/env python3
"""Freeze v14 consensus selection after the immutable v13 failure."""

import argparse
import json
import sys
from pathlib import Path
from typing import cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BallReacquisitionDevelopmentDatasetEvidence,
)
from control_room_vision.ball_reacquisition_ensemble import (  # noqa: E402
    BallReacquisitionConsensusContract,
)
from control_room_vision.ball_reacquisition_training import (  # noqa: E402
    BallReacquisitionFoldPredictions,
)

SCRATCH_CROSS_VALIDATION = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v12-cross-validation.json"
)
PRETRAINED_CROSS_VALIDATION = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v13-cross-validation.json"
)
PREDECESSOR_FAILURE = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v13-failure-analysis.json"
)
DATASET_EVIDENCE = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v13-dataset.json"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(f"v14 contract already exists: {output_path}")

    scratch_path = _resolve(SCRATCH_CROSS_VALIDATION)
    pretrained_path = _resolve(PRETRAINED_CROSS_VALIDATION)
    failure_path = _resolve(PREDECESSOR_FAILURE)
    dataset_path = _resolve(DATASET_EVIDENCE)
    scratch = cast(
        dict[str, object],
        json.loads(scratch_path.read_text()),
    )
    pretrained = cast(
        dict[str, object],
        json.loads(pretrained_path.read_text()),
    )
    failure = cast(
        dict[str, object],
        json.loads(failure_path.read_text()),
    )
    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    if (
        scratch.get("experiment_id")
        != "ball-reacquisition-verifier-v12"
        or pretrained.get("experiment_id")
        != "ball-reacquisition-verifier-v13"
        or failure.get("experiment_id")
        != "ball-reacquisition-verifier-v13"
        or failure.get("status")
        != "failed_development_not_qualified"
        or failure.get("qualification_access_status")
        != "not_downloaded_not_inspected"
        or failure.get("test_access_status")
        != "not_downloaded_not_inspected"
        or dataset.experiment_id != "ball-reacquisition-verifier-v13"
    ):
        raise ValueError("v13 failure does not authorize v14 consensus")
    raw_scratch_folds = scratch.get("folds")
    raw_pretrained_folds = pretrained.get("folds")
    if not isinstance(raw_scratch_folds, list) or not isinstance(
        raw_pretrained_folds,
        list,
    ):
        raise ValueError("component folds differ")
    scratch_fold_rows = cast(list[object], raw_scratch_folds)
    pretrained_fold_rows = cast(list[object], raw_pretrained_folds)
    if len(scratch_fold_rows) != len(pretrained_fold_rows):
        raise ValueError("component folds differ")
    scratch_folds = tuple(
        BallReacquisitionFoldPredictions.model_validate(raw)
        for raw in scratch_fold_rows
    )
    pretrained_folds = tuple(
        BallReacquisitionFoldPredictions.model_validate(raw)
        for raw in pretrained_fold_rows
    )
    for scratch_fold, pretrained_fold in zip(
        scratch_folds,
        pretrained_folds,
        strict=True,
    ):
        if (
            scratch_fold.fold_index != pretrained_fold.fold_index
            or scratch_fold.held_out_sequences
            != pretrained_fold.held_out_sequences
            or scratch_fold.labels != pretrained_fold.labels
        ):
            raise ValueError("component out-of-fold rows differ")
    for sequence in ("SNGS-081", "SNGS-083"):
        _assert_sealed(sequence)

    contract = BallReacquisitionConsensusContract(
        scratch_cross_validation_path=str(SCRATCH_CROSS_VALIDATION),
        scratch_cross_validation_sha256=sha256_file(scratch_path),
        pretrained_cross_validation_path=str(PRETRAINED_CROSS_VALIDATION),
        pretrained_cross_validation_sha256=sha256_file(pretrained_path),
        predecessor_failure_path=str(PREDECESSOR_FAILURE),
        predecessor_failure_sha256=sha256_file(failure_path),
        dataset_evidence_path=str(DATASET_EVIDENCE),
        dataset_evidence_sha256=sha256_file(dataset_path),
        qualification_sequence="SNGS-081",
        test_sequence="SNGS-083",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(contract.model_dump_json(indent=2) + "\n")
    print(contract.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
