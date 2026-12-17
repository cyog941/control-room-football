#!/usr/bin/env python3
"""Score a precommitted probability-and-size policy exactly once."""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Literal, cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BallReacquisitionDevelopmentDatasetEvidence,
    read_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_size_policy import (  # noqa: E402
    BallReacquisitionFixedSizePolicyContract,
    BallReacquisitionSizePolicyFold,
    score_size_policy,
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-contract", type=Path, required=True)
    parser.add_argument("--cross-validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    policy_path = _resolve(arguments.policy_contract)
    cross_validation_path = _resolve(arguments.cross_validation)
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(f"fixed-policy evidence exists: {output_path}")
    policy = BallReacquisitionFixedSizePolicyContract.model_validate_json(
        policy_path.read_text()
    )
    development_path = _resolve(policy.development_contract_path)
    dataset_path = _resolve(policy.dataset_evidence_path)
    predecessor_path = _resolve(policy.predecessor_policy_evidence_path)
    for path, expected, label in (
        (
            development_path,
            policy.development_contract_sha256,
            "development contract",
        ),
        (dataset_path, policy.dataset_evidence_sha256, "dataset evidence"),
        (
            predecessor_path,
            policy.predecessor_policy_evidence_sha256,
            "predecessor policy evidence",
        ),
    ):
        if sha256_file(path) != expected:
            raise ValueError(f"{label} hash differs")
    cross_validation = json.loads(cross_validation_path.read_text())
    if (
        cross_validation.get("experiment_id") != policy.experiment_id
        or cross_validation.get("contract_sha256")
        != policy.development_contract_sha256
        or cross_validation.get("dataset_evidence_sha256")
        != policy.dataset_evidence_sha256
        or cross_validation.get("qualification_access_status")
        != "not_downloaded_not_inspected"
        or cross_validation.get("test_access_status")
        != "not_downloaded_not_inspected"
    ):
        raise ValueError("cross-validation lineage differs from fixed policy")
    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    references = {
        reference.sequence: reference for reference in dataset.sources
    }
    folds: list[BallReacquisitionSizePolicyFold] = []
    best_epochs: list[int] = []
    for raw_fold in cross_validation["folds"]:
        probabilities = tuple(
            float(value) for value in raw_fold["probabilities"]
        )
        labels = cast(
            tuple[Literal[0, 1], ...],
            tuple(int(value) for value in raw_fold["labels"]),
        )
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
        if labels != tuple(manifest_labels) or len(probabilities) != len(areas):
            raise ValueError("cross-validation fold differs from manifests")
        folds.append(
            BallReacquisitionSizePolicyFold(
                fold_index=int(raw_fold["fold_index"]),
                held_out_sequences=tuple(raw_fold["held_out_sequences"]),
                probabilities=probabilities,
                labels=tuple(manifest_labels),
                normalized_candidate_areas=tuple(areas),
            )
        )
        best_epochs.append(int(raw_fold["best_epoch"]))
    score = score_size_policy(
        folds=tuple(folds),
        probability_threshold=policy.probability_threshold,
        minimum_normalized_candidate_area=(
            policy.minimum_normalized_candidate_area
        ),
    )
    reasons: list[str] = []
    if score.pooled.precision < policy.minimum_precision:
        reasons.append("pooled_precision_below_gate")
    if score.pooled.recall < policy.minimum_recall:
        reasons.append("pooled_recall_below_gate")
    for index, fold_score in enumerate(score.folds):
        if fold_score.precision < policy.minimum_precision:
            reasons.append(f"fold_{index + 1}_precision_below_gate")
        if fold_score.recall < policy.minimum_recall:
            reasons.append(f"fold_{index + 1}_recall_below_gate")
    final_epochs = statistics.median(best_epochs)
    if not float(final_epochs).is_integer():
        raise ValueError("median best epoch is not an integer")
    payload = {
        "schema_version": "1.0",
        "experiment_id": policy.experiment_id,
        "status": "passed" if not reasons else "failed",
        "policy_contract_path": str(arguments.policy_contract),
        "policy_contract_sha256": sha256_file(policy_path),
        "cross_validation_path": str(arguments.cross_validation),
        "cross_validation_sha256": sha256_file(cross_validation_path),
        "decision_policy": policy.policy,
        "score": score.model_dump(mode="json"),
        "minimum_precision": policy.minimum_precision,
        "minimum_recall": policy.minimum_recall,
        "gate_scope": policy.gate_scope,
        "reasons": reasons,
        "best_epochs": best_epochs,
        "final_training_epoch_policy": (
            policy.final_training_epoch_policy
        ),
        "final_training_epochs": int(final_epochs),
        "qualification_sequence": policy.qualification_sequence,
        "qualification_access_status": "not_downloaded_not_inspected",
        "test_sequence": policy.test_sequence,
        "test_access_status": "not_downloaded_not_inspected",
        "limitations": [
            (
                "The fixed carried-forward policy was not selected on "
                f"{policy.experiment_id} outputs."
            ),
            "A failed every-fold gate forbids qualification access.",
            "Causal integration remains unqualified.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
