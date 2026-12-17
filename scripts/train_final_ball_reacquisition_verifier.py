#!/usr/bin/env python3
"""Train the final v11 verifier without opening qualification or test data."""

import argparse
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
from control_room_vision.ball_reacquisition_size_policy import (  # noqa: E402
    BallReacquisitionSizePolicyContract,
    BallReacquisitionSizePolicyScore,
)
from control_room_vision.ball_reacquisition_training import (  # noqa: E402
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


def _assert_release_sequences_are_sealed(
    qualification_sequence: str,
    test_sequence: str,
) -> None:
    for held_out in (qualification_sequence, test_sequence):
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
            raise ValueError(f"held-out sequence is already local: {held_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-contract", type=Path, required=True)
    parser.add_argument("--policy-evidence", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
    )
    arguments = parser.parse_args()
    policy_contract_path = _resolve(arguments.policy_contract)
    policy_evidence_path = _resolve(arguments.policy_evidence)
    checkpoint_path = _resolve(arguments.checkpoint)
    output_path = _resolve(arguments.output)
    for target in (checkpoint_path, output_path):
        if target.exists():
            raise FileExistsError(f"final training target exists: {target}")

    policy_contract = (
        BallReacquisitionSizePolicyContract.model_validate_json(
            policy_contract_path.read_text()
        )
    )
    policy_evidence = json.loads(policy_evidence_path.read_text())
    if (
        policy_evidence.get("status") != "passed"
        or policy_evidence.get("experiment_id")
        != policy_contract.experiment_id
        or policy_evidence.get("contract_sha256")
        != sha256_file(policy_contract_path)
        or policy_evidence.get("qualification_access_status")
        != "not_downloaded_not_inspected"
        or policy_evidence.get("test_access_status")
        != "not_downloaded_not_inspected"
    ):
        raise ValueError("development policy evidence is not authorized")
    selected = BallReacquisitionSizePolicyScore.model_validate(
        policy_evidence.get("selected")
    )
    final_epochs = int(policy_evidence["final_training_epochs"])
    if (
        final_epochs <= 0
        or policy_evidence.get("final_training_epoch_policy")
        != policy_contract.final_training_epoch_policy
    ):
        raise ValueError("final epoch selection differs from frozen policy")

    base_contract_path = _resolve(policy_contract.base_contract_path)
    dataset_evidence_path = _resolve(policy_contract.dataset_evidence_path)
    if (
        sha256_file(base_contract_path)
        != policy_contract.base_contract_sha256
        or sha256_file(dataset_evidence_path)
        != policy_contract.dataset_evidence_sha256
    ):
        raise ValueError("final training lineage hash differs")
    base_contract = BallReacquisitionVerifierContract.model_validate_json(
        base_contract_path.read_text()
    )
    dataset_evidence = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_evidence_path.read_text()
        )
    )
    if (
        base_contract.experiment_id != "ball-reacquisition-verifier-v10"
        or dataset_evidence.experiment_id != base_contract.experiment_id
        or dataset_evidence.contract_sha256
        != policy_contract.base_contract_sha256
    ):
        raise ValueError("final training sources differ from v10 development")
    _assert_release_sequences_are_sealed(
        policy_contract.qualification_sequence,
        policy_contract.test_sequence,
    )

    manifests: list[BallReacquisitionSequenceManifest] = []
    for reference in dataset_evidence.sources:
        manifest_path = _resolve(reference.manifest_path)
        if sha256_file(manifest_path) != reference.manifest_sha256:
            raise ValueError(
                f"manifest hash differs for {reference.sequence}"
            )
        manifest = read_ball_reacquisition_manifest(manifest_path)
        if (
            manifest.sequence != reference.sequence
            or manifest.experiment_id != base_contract.experiment_id
            or manifest.experiment_contract_sha256
            != policy_contract.base_contract_sha256
            or manifest.example_count != reference.example_count
            or manifest.positive_count != reference.positive_count
        ):
            raise ValueError(
                f"manifest evidence differs for {reference.sequence}"
            )
        manifests.append(manifest)
    if {manifest.sequence for manifest in manifests} != {
        source.sequence for source in base_contract.sources
    }:
        raise ValueError("final training sequence allocation differs")

    device = _device(arguments.device)
    training = base_contract.training
    result = train_final_ball_reacquisition_verifier(
        manifests=tuple(manifests),
        architecture=base_contract.architecture,
        repository_root=REPOSITORY_ROOT,
        device=device,
        seed=training.seed,
        epochs=final_epochs,
        batch_size=training.batch_size,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        horizontal_flip_probability=(
            training.horizontal_flip_probability
        ),
        brightness_jitter=training.brightness_jitter,
        contrast_jitter=training.contrast_jitter,
        progress=lambda epoch, loss: print(
            f"epoch {epoch}/{final_epochs}: "
            f"balanced training loss {loss:.6f}",
            flush=True,
        ),
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: value.detach().cpu()
        for name, value in result.model.state_dict().items()
    }
    torch.save(  # pyright: ignore[reportUnknownMemberType]
        {
            "schema_version": "1.0",
            "experiment_id": policy_contract.experiment_id,
            "policy_contract_sha256": sha256_file(policy_contract_path),
            "policy_evidence_sha256": sha256_file(policy_evidence_path),
            "architecture": base_contract.architecture.model_dump(mode="json"),
            "normalization": result.normalization.model_dump(mode="json"),
            "probability_threshold": selected.probability_threshold,
            "minimum_normalized_candidate_area": (
                selected.minimum_normalized_candidate_area
            ),
            "epochs_completed": result.epochs_completed,
            "model_state_dict": state,
        },
        checkpoint_path,
    )
    payload = {
        "schema_version": "1.0",
        "experiment_id": policy_contract.experiment_id,
        "status": "trained_development_only",
        "policy_contract_path": str(arguments.policy_contract),
        "policy_contract_sha256": sha256_file(policy_contract_path),
        "policy_evidence_path": str(arguments.policy_evidence),
        "policy_evidence_sha256": sha256_file(policy_evidence_path),
        "base_contract_path": policy_contract.base_contract_path,
        "base_contract_sha256": policy_contract.base_contract_sha256,
        "dataset_evidence_path": policy_contract.dataset_evidence_path,
        "dataset_evidence_sha256": (
            policy_contract.dataset_evidence_sha256
        ),
        "training_module_path": (
            "analytics/vision/src/control_room_vision/"
            "ball_reacquisition_training.py"
        ),
        "training_module_sha256": sha256_file(
            REPOSITORY_ROOT
            / "analytics"
            / "vision"
            / "src"
            / "control_room_vision"
            / "ball_reacquisition_training.py"
        ),
        "device": str(device),
        "seed": training.seed,
        "epochs_completed": result.epochs_completed,
        "training_losses": result.training_losses,
        "training_sequence_count": len(manifests),
        "training_example_count": result.training_example_count,
        "positive_example_count": result.positive_example_count,
        "negative_example_count": result.negative_example_count,
        "normalization": result.normalization.model_dump(mode="json"),
        "probability_threshold": selected.probability_threshold,
        "minimum_normalized_candidate_area": (
            selected.minimum_normalized_candidate_area
        ),
        "checkpoint_path": str(
            checkpoint_path.relative_to(REPOSITORY_ROOT)
        ),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "qualification_sequence": policy_contract.qualification_sequence,
        "test_sequence": policy_contract.test_sequence,
        "qualification_access_status": "not_downloaded_not_inspected",
        "test_access_status": "not_downloaded_not_inspected",
        "pretrained_visual_weights_loaded": False,
        "dependency_versions": dependency_versions(),
        "hardware": hardware_summary(),
        "limitations": [
            "The checkpoint has not seen qualification or test match data.",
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
