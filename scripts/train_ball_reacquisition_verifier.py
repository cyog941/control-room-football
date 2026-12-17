#!/usr/bin/env python3
"""Run frozen match-held-out development for the owned v9 verifier."""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BallReacquisitionDevelopmentDatasetEvidence,
    BallReacquisitionSequenceManifest,
    read_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_training import (  # noqa: E402
    BallReacquisitionFoldPredictions,
    BallReacquisitionThresholdScore,
    score_reacquisition_threshold,
    select_robust_reacquisition_threshold,
    train_ball_reacquisition_fold,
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


def _device(requested: str) -> torch.device:
    if requested == "auto":
        use_mps = torch.backends.mps.is_available()  # pyright: ignore[reportUnknownMemberType]
        return torch.device("mps" if use_mps else "cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():  # pyright: ignore[reportUnknownMemberType]
            raise ValueError("MPS was requested but is unavailable")
        return torch.device("mps")
    return torch.device("cpu")


def _leading(
    scores: tuple[BallReacquisitionThresholdScore, ...],
) -> BallReacquisitionThresholdScore:
    return max(
        scores,
        key=lambda score: (
            min(fold.f1 for fold in score.folds),
            score.pooled.f1,
            min(fold.precision for fold in score.folds),
            min(fold.recall for fold in score.folds),
            score.threshold,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--dataset-evidence", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
    )
    arguments = parser.parse_args()
    output_path = _resolve(arguments.output)
    output_dir = _resolve(arguments.output_dir)
    if output_path.exists():
        raise FileExistsError(
            f"development evidence already exists: {output_path}"
        )
    if output_dir.exists():
        raise FileExistsError(
            f"development output directory already exists: {output_dir}"
        )
    contract_path = _resolve(arguments.contract)
    dataset_evidence_path = _resolve(arguments.dataset_evidence)
    contract = BallReacquisitionVerifierContract.model_validate_json(
        contract_path.read_text()
    )
    contract_sha256 = sha256_file(contract_path)
    dataset_evidence = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_evidence_path.read_text()
        )
    )
    if (
        dataset_evidence.contract_path != str(arguments.contract)
        or dataset_evidence.contract_sha256 != contract_sha256
    ):
        raise ValueError("dataset evidence differs from the frozen contract")
    for held_out in (
        contract.qualification_sequence,
        contract.test_sequence,
    ):
        labels_root = (
            REPOSITORY_ROOT
            / "data"
            / "raw"
            / "soccernet"
            / "gamestate-2024"
            / held_out
        )
        video = (
            REPOSITORY_ROOT
            / "data"
            / "raw"
            / "video"
            / "soccernet"
            / f"{held_out}.mp4"
        )
        if labels_root.exists() or video.exists():
            raise ValueError(
                f"held-out sequence is already local: {held_out}"
            )

    manifests_by_sequence: dict[
        str,
        BallReacquisitionSequenceManifest,
    ] = {}
    for reference in dataset_evidence.sources:
        manifest_path = _resolve(reference.manifest_path)
        if sha256_file(manifest_path) != reference.manifest_sha256:
            raise ValueError(
                f"manifest hash differs for {reference.sequence}"
            )
        manifest = read_ball_reacquisition_manifest(manifest_path)
        if (
            manifest.sequence != reference.sequence
            or manifest.experiment_id != contract.experiment_id
            or manifest.experiment_contract_sha256 != contract_sha256
            or manifest.example_count != reference.example_count
            or manifest.positive_count != reference.positive_count
            or manifest.reacquisition_event_count
            != reference.reacquisition_event_count
            or manifest.positive_reacquisition_event_count
            != reference.positive_reacquisition_event_count
        ):
            raise ValueError(
                f"manifest evidence differs for {reference.sequence}"
            )
        manifests_by_sequence[reference.sequence] = manifest
    expected_sequences = {source.sequence for source in contract.sources}
    if set(manifests_by_sequence) != expected_sequences:
        raise ValueError("development manifests differ from contract sources")

    device = _device(arguments.device)
    output_dir.mkdir(parents=True)
    fold_predictions: list[BallReacquisitionFoldPredictions] = []
    fold_evidence: list[dict[str, object]] = []
    training = contract.training
    all_sequences = tuple(manifests_by_sequence)
    for fold_index, held_out_sequences in enumerate(
        contract.cross_validation_folds
    ):
        training_sequences = tuple(
            sequence
            for sequence in all_sequences
            if sequence not in held_out_sequences
        )
        print(
            f"fold {fold_index + 1}/{len(contract.cross_validation_folds)} "
            f"held out {', '.join(held_out_sequences)}",
            flush=True,
        )
        result = train_ball_reacquisition_fold(
            training_manifests=tuple(
                manifests_by_sequence[sequence]
                for sequence in training_sequences
            ),
            validation_manifests=tuple(
                manifests_by_sequence[sequence]
                for sequence in held_out_sequences
            ),
            architecture=contract.architecture,
            repository_root=REPOSITORY_ROOT,
            device=device,
            seed=training.seed + fold_index,
            epochs=training.epochs,
            patience=training.patience,
            batch_size=training.batch_size,
            learning_rate=training.learning_rate,
            weight_decay=training.weight_decay,
            horizontal_flip_probability=(
                training.horizontal_flip_probability
            ),
            brightness_jitter=training.brightness_jitter,
            contrast_jitter=training.contrast_jitter,
            progress=lambda epoch, loss, index=fold_index: print(
                f"fold {index + 1} epoch {epoch}: "
                f"balanced validation loss {loss:.6f}",
                flush=True,
            ),
        )
        checkpoint_path = output_dir / f"fold-{fold_index + 1}.pt"
        state = {
            name: value.detach().cpu()
            for name, value in result.model.state_dict().items()
        }
        torch.save(  # pyright: ignore[reportUnknownMemberType]
            {
                "schema_version": "1.0",
                "experiment_id": contract.experiment_id,
                "contract_sha256": contract_sha256,
                "fold_index": fold_index,
                "held_out_sequences": held_out_sequences,
                "best_epoch": result.best_epoch,
                "best_validation_loss": result.best_validation_loss,
                "architecture": contract.architecture.model_dump(
                    mode="json"
                ),
                "normalization": result.normalization.model_dump(
                    mode="json"
                ),
                "model_state_dict": state,
            },
            checkpoint_path,
        )
        predictions = BallReacquisitionFoldPredictions(
            fold_index=fold_index,
            held_out_sequences=held_out_sequences,
            probabilities=result.probabilities,
            labels=result.labels,
        )
        fold_predictions.append(predictions)
        fold_evidence.append(
            {
                "fold_index": fold_index,
                "training_sequences": training_sequences,
                "held_out_sequences": held_out_sequences,
                "training_example_count": (
                    result.training_example_count
                ),
                "validation_example_count": (
                    result.validation_example_count
                ),
                "reacquisition_event_count": len(result.labels),
                "positive_reacquisition_event_count": sum(result.labels),
                "best_epoch": result.best_epoch,
                "best_validation_loss": result.best_validation_loss,
                "normalization": result.normalization.model_dump(
                    mode="json"
                ),
                "checkpoint_path": str(
                    checkpoint_path.relative_to(REPOSITORY_ROOT)
                ),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "probabilities": result.probabilities,
                "labels": result.labels,
            }
        )
        del result
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()  # pyright: ignore[reportUnknownMemberType]

    predictions_tuple = tuple(fold_predictions)
    scores = tuple(
        score_reacquisition_threshold(
            folds=predictions_tuple,
            threshold=threshold,
        )
        for threshold in training.decision_thresholds
    )
    try:
        selected = select_robust_reacquisition_threshold(
            folds=predictions_tuple,
            thresholds=training.decision_thresholds,
            minimum_precision=training.minimum_cross_validated_precision,
            minimum_recall=training.minimum_cross_validated_recall,
        )
    except ValueError:
        selected = None
    leading = _leading(scores)
    payload = {
        "schema_version": "1.0",
        "experiment_id": contract.experiment_id,
        "status": "passed" if selected is not None else "failed",
        "contract_path": str(arguments.contract),
        "contract_sha256": contract_sha256,
        "dataset_evidence_path": str(arguments.dataset_evidence),
        "dataset_evidence_sha256": sha256_file(dataset_evidence_path),
        "device": str(device),
        "fold_count": len(fold_predictions),
        "minimum_cross_validated_precision": (
            training.minimum_cross_validated_precision
        ),
        "minimum_cross_validated_recall": (
            training.minimum_cross_validated_recall
        ),
        "threshold_selection_policy": (
            training.threshold_selection_policy
        ),
        "cross_validation_gate_scope": (
            training.cross_validation_gate_scope
        ),
        "selected": (
            selected.model_dump(mode="json")
            if selected is not None
            else None
        ),
        "leading_candidate": leading.model_dump(mode="json"),
        "threshold_scores": [
            score.model_dump(mode="json") for score in scores
        ],
        "folds": fold_evidence,
        "dependency_versions": dependency_versions(),
        "hardware": hardware_summary(),
        "qualification_access_status": "not_downloaded_not_inspected",
        "test_access_status": "not_downloaded_not_inspected",
        "limitations": [
            "This is development cross-validation, not qualification.",
            (
                "Hash-bound pretrained visual weights initialized each fold."
                if contract.architecture.pretrained_visual_weights
                else "No pretrained visual weights were loaded."
            ),
            "Only reacquisition-event predictions decide the gates.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
