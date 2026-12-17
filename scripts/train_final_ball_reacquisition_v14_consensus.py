#!/usr/bin/env python3
"""Train both final v14 consensus components without release-data access."""

import argparse
import json
import sys
from pathlib import Path
from typing import cast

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
from control_room_vision.ball_reacquisition_ensemble import (  # noqa: E402
    BallReacquisitionConsensusContract,
    BallReacquisitionConsensusScore,
)
from control_room_vision.ball_reacquisition_training import (  # noqa: E402
    TrainedFinalBallReacquisitionVerifier,
    train_final_ball_reacquisition_verifier,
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


def _load_component_lineage(
    cross_validation_path: Path,
    *,
    expected_experiment_id: str,
) -> tuple[
    BallReacquisitionVerifierContract,
    BallReacquisitionDevelopmentDatasetEvidence,
    tuple[BallReacquisitionSequenceManifest, ...],
]:
    cross_validation = cast(
        dict[str, object],
        json.loads(cross_validation_path.read_text()),
    )
    if cross_validation.get("experiment_id") != expected_experiment_id:
        raise ValueError("component experiment differs")
    raw_contract_path = cross_validation.get("contract_path")
    raw_contract_sha256 = cross_validation.get("contract_sha256")
    raw_dataset_path = cross_validation.get("dataset_evidence_path")
    raw_dataset_sha256 = cross_validation.get("dataset_evidence_sha256")
    if not all(
        isinstance(value, str)
        for value in (
            raw_contract_path,
            raw_contract_sha256,
            raw_dataset_path,
            raw_dataset_sha256,
        )
    ):
        raise ValueError("component lineage fields are missing")
    contract_path = _resolve(cast(str, raw_contract_path))
    dataset_path = _resolve(cast(str, raw_dataset_path))
    if (
        sha256_file(contract_path) != raw_contract_sha256
        or sha256_file(dataset_path) != raw_dataset_sha256
    ):
        raise ValueError("component lineage hash differs")
    contract = BallReacquisitionVerifierContract.model_validate_json(
        contract_path.read_text()
    )
    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    if (
        contract.experiment_id != expected_experiment_id
        or dataset.experiment_id != expected_experiment_id
        or dataset.contract_sha256 != raw_contract_sha256
    ):
        raise ValueError("component contract and dataset differ")
    manifests: list[BallReacquisitionSequenceManifest] = []
    for reference in dataset.sources:
        manifest_path = _resolve(reference.manifest_path)
        if sha256_file(manifest_path) != reference.manifest_sha256:
            raise ValueError(
                f"manifest hash differs for {reference.sequence}"
            )
        manifest = read_ball_reacquisition_manifest(manifest_path)
        if (
            manifest.sequence != reference.sequence
            or manifest.experiment_id != expected_experiment_id
            or manifest.experiment_contract_sha256
            != raw_contract_sha256
            or manifest.example_count != reference.example_count
            or manifest.positive_count != reference.positive_count
        ):
            raise ValueError(
                f"manifest evidence differs for {reference.sequence}"
            )
        manifests.append(manifest)
    if {manifest.sequence for manifest in manifests} != {
        source.sequence for source in contract.sources
    }:
        raise ValueError("component sequence allocation differs")
    return contract, dataset, tuple(manifests)


def _train_component(
    *,
    role: str,
    contract: BallReacquisitionVerifierContract,
    manifests: tuple[BallReacquisitionSequenceManifest, ...],
    epochs: int,
    device: torch.device,
) -> TrainedFinalBallReacquisitionVerifier:
    training = contract.training
    return train_final_ball_reacquisition_verifier(
        manifests=manifests,
        architecture=contract.architecture,
        repository_root=REPOSITORY_ROOT,
        device=device,
        seed=training.seed,
        epochs=epochs,
        batch_size=training.batch_size,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        horizontal_flip_probability=(
            training.horizontal_flip_probability
        ),
        brightness_jitter=training.brightness_jitter,
        contrast_jitter=training.contrast_jitter,
        progress=lambda epoch, loss: print(
            f"{role} epoch {epoch}/{epochs}: "
            f"balanced training loss {loss:.6f}",
            flush=True,
        ),
    )


def _save_component(
    *,
    path: Path,
    role: str,
    contract: BallReacquisitionVerifierContract,
    result: TrainedFinalBallReacquisitionVerifier,
    consensus_contract_sha256: str,
    selection_evidence_sha256: str,
    probability_threshold: float,
    minimum_normalized_candidate_area: float,
) -> None:
    state = {
        name: value.detach().cpu()
        for name, value in result.model.state_dict().items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(  # pyright: ignore[reportUnknownMemberType]
        {
            "schema_version": "1.0",
            "experiment_id": "ball-reacquisition-verifier-v14",
            "component_role": role,
            "consensus_contract_sha256": consensus_contract_sha256,
            "selection_evidence_sha256": selection_evidence_sha256,
            "source_experiment_id": contract.experiment_id,
            "architecture": contract.architecture.model_dump(mode="json"),
            "normalization": result.normalization.model_dump(mode="json"),
            "probability_threshold": probability_threshold,
            "minimum_normalized_candidate_area": (
                minimum_normalized_candidate_area
            ),
            "epochs_completed": result.epochs_completed,
            "model_state_dict": state,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--selection-evidence", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
    )
    arguments = parser.parse_args()
    contract_path = _resolve(arguments.contract)
    selection_path = _resolve(arguments.selection_evidence)
    output_dir = _resolve(arguments.output_dir)
    output_path = _resolve(arguments.output)
    if output_dir.exists() or output_path.exists():
        raise FileExistsError("v14 final training target already exists")

    consensus = BallReacquisitionConsensusContract.model_validate_json(
        contract_path.read_text()
    )
    selection = cast(
        dict[str, object],
        json.loads(selection_path.read_text()),
    )
    if (
        selection.get("experiment_id") != consensus.experiment_id
        or selection.get("status") != "passed"
        or selection.get("contract_sha256")
        != sha256_file(contract_path)
        or selection.get("qualification_access_status")
        != "not_downloaded_not_inspected"
        or selection.get("test_access_status")
        != "not_downloaded_not_inspected"
    ):
        raise ValueError("v14 selection does not authorize final training")
    selected = BallReacquisitionConsensusScore.model_validate(
        selection.get("selected")
    )
    scratch_epochs = selection.get("scratch_final_training_epochs")
    pretrained_epochs = selection.get(
        "pretrained_final_training_epochs"
    )
    if (
        not isinstance(scratch_epochs, int)
        or not isinstance(pretrained_epochs, int)
        or scratch_epochs <= 0
        or pretrained_epochs <= 0
    ):
        raise ValueError("v14 component epochs are invalid")
    for sequence in (
        consensus.qualification_sequence,
        consensus.test_sequence,
    ):
        _assert_sealed(sequence)

    scratch_contract, scratch_dataset, scratch_manifests = (
        _load_component_lineage(
            _resolve(consensus.scratch_cross_validation_path),
            expected_experiment_id="ball-reacquisition-verifier-v12",
        )
    )
    pretrained_contract, pretrained_dataset, pretrained_manifests = (
        _load_component_lineage(
            _resolve(consensus.pretrained_cross_validation_path),
            expected_experiment_id="ball-reacquisition-verifier-v13",
        )
    )
    if (
        scratch_dataset.example_count != pretrained_dataset.example_count
        or scratch_dataset.positive_count
        != pretrained_dataset.positive_count
        or {source.sequence for source in scratch_dataset.sources}
        != {source.sequence for source in pretrained_dataset.sources}
    ):
        raise ValueError("v14 component development populations differ")

    device = _device(arguments.device)
    scratch_result = _train_component(
        role="scratch",
        contract=scratch_contract,
        manifests=scratch_manifests,
        epochs=scratch_epochs,
        device=device,
    )
    pretrained_result = _train_component(
        role="pretrained",
        contract=pretrained_contract,
        manifests=pretrained_manifests,
        epochs=pretrained_epochs,
        device=device,
    )
    output_dir.mkdir(parents=True)
    scratch_checkpoint = output_dir / "scratch.pt"
    pretrained_checkpoint = output_dir / "pretrained.pt"
    contract_sha256 = sha256_file(contract_path)
    selection_sha256 = sha256_file(selection_path)
    _save_component(
        path=scratch_checkpoint,
        role="scratch",
        contract=scratch_contract,
        result=scratch_result,
        consensus_contract_sha256=contract_sha256,
        selection_evidence_sha256=selection_sha256,
        probability_threshold=(
            selected.scratch_probability_threshold
        ),
        minimum_normalized_candidate_area=(
            selected.minimum_normalized_candidate_area
        ),
    )
    _save_component(
        path=pretrained_checkpoint,
        role="pretrained",
        contract=pretrained_contract,
        result=pretrained_result,
        consensus_contract_sha256=contract_sha256,
        selection_evidence_sha256=selection_sha256,
        probability_threshold=(
            selected.pretrained_probability_threshold
        ),
        minimum_normalized_candidate_area=(
            selected.minimum_normalized_candidate_area
        ),
    )
    payload = {
        "schema_version": "1.0",
        "experiment_id": consensus.experiment_id,
        "status": "trained_development_only",
        "contract_path": str(arguments.contract),
        "contract_sha256": contract_sha256,
        "selection_evidence_path": str(arguments.selection_evidence),
        "selection_evidence_sha256": selection_sha256,
        "device": str(device),
        "component_combination": consensus.component_combination,
        "scratch": {
            "source_experiment_id": scratch_contract.experiment_id,
            "epochs_completed": scratch_result.epochs_completed,
            "training_losses": scratch_result.training_losses,
            "training_example_count": (
                scratch_result.training_example_count
            ),
            "positive_example_count": (
                scratch_result.positive_example_count
            ),
            "negative_example_count": (
                scratch_result.negative_example_count
            ),
            "normalization": scratch_result.normalization.model_dump(
                mode="json"
            ),
            "probability_threshold": (
                selected.scratch_probability_threshold
            ),
            "checkpoint_path": str(
                scratch_checkpoint.relative_to(REPOSITORY_ROOT)
            ),
            "checkpoint_sha256": sha256_file(scratch_checkpoint),
        },
        "pretrained": {
            "source_experiment_id": pretrained_contract.experiment_id,
            "epochs_completed": pretrained_result.epochs_completed,
            "training_losses": pretrained_result.training_losses,
            "training_example_count": (
                pretrained_result.training_example_count
            ),
            "positive_example_count": (
                pretrained_result.positive_example_count
            ),
            "negative_example_count": (
                pretrained_result.negative_example_count
            ),
            "normalization": pretrained_result.normalization.model_dump(
                mode="json"
            ),
            "probability_threshold": (
                selected.pretrained_probability_threshold
            ),
            "pretrained_visual_weights_loaded": True,
            "pretrained_visual_weights_sha256": (
                pretrained_contract.architecture
                .pretrained_visual_weights_sha256
            ),
            "checkpoint_path": str(
                pretrained_checkpoint.relative_to(REPOSITORY_ROOT)
            ),
            "checkpoint_sha256": sha256_file(pretrained_checkpoint),
        },
        "minimum_normalized_candidate_area": (
            selected.minimum_normalized_candidate_area
        ),
        "training_sequence_count": len(scratch_manifests),
        "qualification_sequence": consensus.qualification_sequence,
        "qualification_access_status": "not_downloaded_not_inspected",
        "test_sequence": consensus.test_sequence,
        "test_access_status": "not_downloaded_not_inspected",
        "dependency_versions": dependency_versions(),
        "hardware": hardware_summary(),
        "limitations": [
            "Neither checkpoint has seen qualification or test data.",
            "Qualification is required before any test access.",
            "Product non-regression remains required before promotion.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
