#!/usr/bin/env python3
"""Select the frozen v11 probability-and-size safety gate."""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Literal

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BallReacquisitionDevelopmentDatasetEvidence,
    read_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_size_policy import (  # noqa: E402
    BallReacquisitionSizePolicyContract,
    BallReacquisitionSizePolicyFold,
    score_size_policy,
    select_robust_size_policy,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierContract,
)
from control_room_vision.validation import (  # noqa: E402
    dependency_versions,
    hardware_summary,
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = _resolve(arguments.output)
    if output.exists():
        raise FileExistsError(
            f"size-policy evidence already exists: {output}"
        )
    contract_path = _resolve(arguments.contract)
    contract = BallReacquisitionSizePolicyContract.model_validate_json(
        contract_path.read_text()
    )
    base_path = _resolve(contract.base_contract_path)
    dataset_path = _resolve(contract.dataset_evidence_path)
    development_path = _resolve(contract.development_evidence_path)
    for source_path, expected_hash, label in (
        (base_path, contract.base_contract_sha256, "base contract"),
        (
            dataset_path,
            contract.dataset_evidence_sha256,
            "dataset evidence",
        ),
        (
            development_path,
            contract.development_evidence_sha256,
            "development evidence",
        ),
    ):
        if sha256_file(source_path) != expected_hash:
            raise ValueError(f"{label} hash differs")
    base = BallReacquisitionVerifierContract.model_validate_json(
        base_path.read_text()
    )
    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    development = json.loads(development_path.read_text())
    if (
        base.experiment_id != "ball-reacquisition-verifier-v10"
        or dataset.experiment_id != base.experiment_id
        or development.get("experiment_id") != base.experiment_id
        or development.get("status")
        != contract.source_development_status_required
        or development.get("selected") is not None
    ):
        raise ValueError("v11 source experiment differs from the contract")
    references = {
        reference.sequence: reference for reference in dataset.sources
    }
    folds: list[BallReacquisitionSizePolicyFold] = []
    fold_sources: list[dict[str, object]] = []
    best_epochs: list[int] = []
    for raw_fold in development["folds"]:
        probabilities = tuple(
            float(value) for value in raw_fold["probabilities"]
        )
        labels = tuple(int(value) for value in raw_fold["labels"])
        areas: list[float] = []
        manifest_labels: list[Literal[0, 1]] = []
        for sequence in raw_fold["held_out_sequences"]:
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
        if (
            len(probabilities) != len(areas)
            or labels != tuple(manifest_labels)
        ):
            raise ValueError(
                f"fold {raw_fold['fold_index']} differs from manifests"
            )
        fold = BallReacquisitionSizePolicyFold(
            fold_index=int(raw_fold["fold_index"]),
            held_out_sequences=tuple(raw_fold["held_out_sequences"]),
            probabilities=probabilities,
            labels=tuple(manifest_labels),
            normalized_candidate_areas=tuple(areas),
        )
        folds.append(fold)
        best_epochs.append(int(raw_fold["best_epoch"]))
        fold_sources.append(
            {
                "fold_index": fold.fold_index,
                "held_out_sequences": fold.held_out_sequences,
                "event_count": len(fold.labels),
                "positive_event_count": sum(fold.labels),
                "best_epoch": int(raw_fold["best_epoch"]),
            }
        )
    folds_tuple = tuple(folds)
    scores = tuple(
        score_size_policy(
            folds=folds_tuple,
            probability_threshold=probability_threshold,
            minimum_normalized_candidate_area=minimum_area,
        )
        for probability_threshold in contract.probability_thresholds
        for minimum_area in contract.minimum_normalized_candidate_areas
    )
    passing = tuple(
        score
        for score in scores
        if score.pooled.precision >= contract.minimum_precision
        and score.pooled.recall >= contract.minimum_recall
        and all(
            fold.precision >= contract.minimum_precision
            and fold.recall >= contract.minimum_recall
            for fold in score.folds
        )
    )
    selected = (
        select_robust_size_policy(
            folds=folds_tuple,
            probability_thresholds=contract.probability_thresholds,
            minimum_normalized_candidate_areas=(
                contract.minimum_normalized_candidate_areas
            ),
            minimum_precision=contract.minimum_precision,
            minimum_recall=contract.minimum_recall,
        )
        if passing
        else None
    )
    median_best_epoch = statistics.median(best_epochs)
    if not float(median_best_epoch).is_integer():
        raise ValueError("median best epoch is not an integer")
    payload = {
        "schema_version": "1.0",
        "experiment_id": contract.experiment_id,
        "status": "passed" if selected is not None else "failed",
        "contract_path": str(arguments.contract),
        "contract_sha256": sha256_file(contract_path),
        "base_contract_path": contract.base_contract_path,
        "base_contract_sha256": contract.base_contract_sha256,
        "dataset_evidence_path": contract.dataset_evidence_path,
        "dataset_evidence_sha256": contract.dataset_evidence_sha256,
        "development_evidence_path": contract.development_evidence_path,
        "development_evidence_sha256": (
            contract.development_evidence_sha256
        ),
        "candidate_policy_count": len(scores),
        "passing_policy_count": len(passing),
        "selected": (
            selected.model_dump(mode="json")
            if selected is not None
            else None
        ),
        "scores": [score.model_dump(mode="json") for score in scores],
        "folds": fold_sources,
        "final_training_epoch_policy": (
            contract.final_training_epoch_policy
        ),
        "final_training_epochs": int(median_best_epoch),
        "qualification_sequence": contract.qualification_sequence,
        "test_sequence": contract.test_sequence,
        "qualification_access_status": "not_downloaded_not_inspected",
        "test_access_status": "not_downloaded_not_inspected",
        "dependency_versions": dependency_versions(),
        "hardware": hardware_summary(),
        "limitations": [
            "This is development-only policy selection.",
            "Qualification and test matches remain sealed.",
            "The size gate uses bbox area divided by frame area.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
