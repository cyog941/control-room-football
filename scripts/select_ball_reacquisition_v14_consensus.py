#!/usr/bin/env python3
"""Select the frozen v14 consensus rule from paired out-of-fold evidence."""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BallReacquisitionDevelopmentDatasetEvidence,
    read_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_ensemble import (  # noqa: E402
    BallReacquisitionConsensusContract,
    BallReacquisitionConsensusFold,
    score_consensus_policy,
    select_robust_consensus_policy,
)
from control_room_vision.ball_reacquisition_training import (  # noqa: E402
    BallReacquisitionFoldPredictions,
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _load_cross_validation(
    path: Path,
) -> tuple[
    dict[str, object],
    tuple[BallReacquisitionFoldPredictions, ...],
]:
    payload = cast(dict[str, object], json.loads(path.read_text()))
    raw_folds = payload.get("folds")
    if not isinstance(raw_folds, list):
        raise ValueError(f"cross-validation folds are missing: {path}")
    folds = tuple(
        BallReacquisitionFoldPredictions.model_validate(raw)
        for raw in cast(list[object], raw_folds)
    )
    return payload, folds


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


def _required_int(row: dict[str, object], key: str) -> int:
    value = row.get(key)
    if not isinstance(value, int):
        raise ValueError(f"cross-validation {key} is not an integer")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    contract_path = _resolve(arguments.contract)
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(f"v14 consensus evidence exists: {output_path}")

    contract = BallReacquisitionConsensusContract.model_validate_json(
        contract_path.read_text()
    )
    scratch_path = _resolve(contract.scratch_cross_validation_path)
    pretrained_path = _resolve(contract.pretrained_cross_validation_path)
    failure_path = _resolve(contract.predecessor_failure_path)
    dataset_path = _resolve(contract.dataset_evidence_path)
    for path, expected, label in (
        (
            scratch_path,
            contract.scratch_cross_validation_sha256,
            "scratch cross-validation",
        ),
        (
            pretrained_path,
            contract.pretrained_cross_validation_sha256,
            "pretrained cross-validation",
        ),
        (
            failure_path,
            contract.predecessor_failure_sha256,
            "predecessor failure",
        ),
        (
            dataset_path,
            contract.dataset_evidence_sha256,
            "dataset evidence",
        ),
    ):
        if sha256_file(path) != expected:
            raise ValueError(f"{label} hash differs")
    for sequence in (
        contract.qualification_sequence,
        contract.test_sequence,
    ):
        _assert_sealed(sequence)

    scratch_payload, scratch_folds = _load_cross_validation(scratch_path)
    pretrained_payload, pretrained_folds = _load_cross_validation(
        pretrained_path
    )
    if (
        scratch_payload.get("experiment_id")
        != "ball-reacquisition-verifier-v12"
        or pretrained_payload.get("experiment_id")
        != "ball-reacquisition-verifier-v13"
        or len(scratch_folds) != len(pretrained_folds)
    ):
        raise ValueError("consensus component lineage differs")
    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    references = {
        reference.sequence: reference for reference in dataset.sources
    }
    consensus_folds: list[BallReacquisitionConsensusFold] = []
    scratch_best_epochs: list[int] = []
    pretrained_best_epochs: list[int] = []
    raw_scratch_folds = cast(
        list[object],
        scratch_payload["folds"],
    )
    raw_pretrained_folds = cast(
        list[object],
        pretrained_payload["folds"],
    )
    for scratch, pretrained, raw_scratch, raw_pretrained in zip(
        scratch_folds,
        pretrained_folds,
        raw_scratch_folds,
        raw_pretrained_folds,
        strict=True,
    ):
        if (
            scratch.fold_index != pretrained.fold_index
            or scratch.held_out_sequences
            != pretrained.held_out_sequences
            or scratch.labels != pretrained.labels
        ):
            raise ValueError("paired component folds differ")
        areas: list[float] = []
        manifest_labels: list[int] = []
        for sequence in scratch.held_out_sequences:
            reference = references[sequence]
            manifest_path = _resolve(reference.manifest_path)
            if sha256_file(manifest_path) != reference.manifest_sha256:
                raise ValueError(f"manifest hash differs for {sequence}")
            manifest = read_ball_reacquisition_manifest(manifest_path)
            for example in manifest.examples:
                if not example.reacquisition_event:
                    continue
                width = (
                    example.candidate.box.x_max
                    - example.candidate.box.x_min
                )
                height = (
                    example.candidate.box.y_max
                    - example.candidate.box.y_min
                )
                areas.append(
                    (width * height)
                    / (manifest.frame_width * manifest.frame_height)
                )
                manifest_labels.append(example.label)
        if tuple(manifest_labels) != scratch.labels:
            raise ValueError("consensus labels differ from manifests")
        consensus_folds.append(
            BallReacquisitionConsensusFold(
                fold_index=scratch.fold_index,
                held_out_sequences=scratch.held_out_sequences,
                scratch_probabilities=scratch.probabilities,
                pretrained_probabilities=pretrained.probabilities,
                labels=scratch.labels,
                normalized_candidate_areas=tuple(areas),
            )
        )
        scratch_row = cast(dict[str, object], raw_scratch)
        pretrained_row = cast(dict[str, object], raw_pretrained)
        scratch_best_epochs.append(
            _required_int(scratch_row, "best_epoch")
        )
        pretrained_best_epochs.append(
            _required_int(pretrained_row, "best_epoch")
        )

    folds = tuple(consensus_folds)
    scores = tuple(
        score_consensus_policy(
            folds=folds,
            scratch_probability_threshold=(
                contract.scratch_probability_threshold
            ),
            pretrained_probability_threshold=threshold,
            minimum_normalized_candidate_area=(
                contract.minimum_normalized_candidate_area
            ),
        )
        for threshold in contract.pretrained_probability_thresholds
    )
    try:
        selected = select_robust_consensus_policy(
            folds=folds,
            scratch_probability_threshold=(
                contract.scratch_probability_threshold
            ),
            pretrained_probability_thresholds=(
                contract.pretrained_probability_thresholds
            ),
            minimum_normalized_candidate_area=(
                contract.minimum_normalized_candidate_area
            ),
            minimum_precision=contract.minimum_precision,
            minimum_recall=contract.minimum_recall,
        )
    except ValueError:
        selected = None
    scratch_final_epochs = statistics.median(scratch_best_epochs)
    pretrained_final_epochs = statistics.median(
        pretrained_best_epochs
    )
    if (
        not float(scratch_final_epochs).is_integer()
        or not float(pretrained_final_epochs).is_integer()
    ):
        raise ValueError("component median epoch is not an integer")
    payload = {
        "schema_version": "1.0",
        "experiment_id": contract.experiment_id,
        "status": "passed" if selected is not None else "failed",
        "contract_path": str(arguments.contract),
        "contract_sha256": sha256_file(contract_path),
        "component_combination": contract.component_combination,
        "selection_policy": contract.selection_policy,
        "gate_scope": contract.gate_scope,
        "minimum_precision": contract.minimum_precision,
        "minimum_recall": contract.minimum_recall,
        "selected": (
            selected.model_dump(mode="json")
            if selected is not None
            else None
        ),
        "scores": [
            score.model_dump(mode="json") for score in scores
        ],
        "scratch_best_epochs": scratch_best_epochs,
        "scratch_final_training_epochs": int(scratch_final_epochs),
        "pretrained_best_epochs": pretrained_best_epochs,
        "pretrained_final_training_epochs": int(
            pretrained_final_epochs
        ),
        "qualification_sequence": contract.qualification_sequence,
        "qualification_access_status": (
            contract.qualification_access_status
        ),
        "test_sequence": contract.test_sequence,
        "test_access_status": contract.test_access_status,
        "limitations": [
            "This is development selection, not qualification.",
            "Both component predictions are match-held-out.",
            "A failed every-fold gate forbids qualification access.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
