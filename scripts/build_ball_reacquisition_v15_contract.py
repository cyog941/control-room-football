#!/usr/bin/env python3
"""Freeze v15 perspective-aware fusion development before training."""

import argparse
import json
import sys
from pathlib import Path
from typing import cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_consensus_release import (  # noqa: E402
    BallReacquisitionConsensusQualificationEvidence,
)
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BallReacquisitionDevelopmentDatasetEvidence,
    read_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_ensemble import (  # noqa: E402
    BallReacquisitionConsensusContract,
)
from control_room_vision.ball_reacquisition_fusion_contract import (  # noqa: E402
    BallReacquisitionFusionDevelopmentContract,
)
from control_room_vision.ball_reacquisition_training import (  # noqa: E402
    BallReacquisitionFoldPredictions,
)

QUALIFICATION = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v14-qualification.json"
)
FAILURE = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v14-failure-analysis.json"
)
CONSENSUS = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v14-consensus-contract.json"
)
FINAL_TRAINING = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v14-final-training.json"
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _mapping(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} is not a mapping")
    return cast(dict[str, object], value)


def _string(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} is not a string")
    return value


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


def _folds(payload: dict[str, object]) -> tuple[
    BallReacquisitionFoldPredictions,
    ...,
]:
    raw = payload.get("folds")
    if not isinstance(raw, list):
        raise ValueError("cross-validation folds are missing")
    return tuple(
        BallReacquisitionFoldPredictions.model_validate(item)
        for item in cast(list[object], raw)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(f"v15 development contract exists: {output_path}")
    for sequence in ("SNGS-082", "SNGS-083"):
        _assert_sealed(sequence)

    qualification_path = _resolve(QUALIFICATION)
    failure_path = _resolve(FAILURE)
    consensus_path = _resolve(CONSENSUS)
    training_path = _resolve(FINAL_TRAINING)
    qualification = (
        BallReacquisitionConsensusQualificationEvidence.model_validate_json(
            qualification_path.read_text()
        )
    )
    failure = cast(
        dict[str, object],
        json.loads(failure_path.read_text()),
    )
    consensus = BallReacquisitionConsensusContract.model_validate_json(
        consensus_path.read_text()
    )
    training = cast(
        dict[str, object],
        json.loads(training_path.read_text()),
    )
    if (
        qualification.status != "failed"
        or qualification.sequence != "SNGS-081"
        or qualification.test_access_status
        != "not_downloaded_not_inspected"
        or failure.get("status")
        != "failed_qualification_not_test_authorized"
        or failure.get("qualification_evidence_sha256")
        != sha256_file(qualification_path)
        or training.get("status") != "trained_development_only"
        or training.get("contract_sha256") != sha256_file(consensus_path)
    ):
        raise ValueError("v14 predecessor lineage differs")

    scratch_cv_path = _resolve(consensus.scratch_cross_validation_path)
    pretrained_cv_path = _resolve(
        consensus.pretrained_cross_validation_path
    )
    dataset_path = _resolve(consensus.dataset_evidence_path)
    for path, expected, label in (
        (
            scratch_cv_path,
            consensus.scratch_cross_validation_sha256,
            "scratch cross-validation",
        ),
        (
            pretrained_cv_path,
            consensus.pretrained_cross_validation_sha256,
            "pretrained cross-validation",
        ),
        (
            dataset_path,
            consensus.dataset_evidence_sha256,
            "development dataset",
        ),
    ):
        if sha256_file(path) != expected:
            raise ValueError(f"{label} hash differs")
    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            dataset_path.read_text()
        )
    )
    scratch_payload = cast(
        dict[str, object],
        json.loads(scratch_cv_path.read_text()),
    )
    pretrained_payload = cast(
        dict[str, object],
        json.loads(pretrained_cv_path.read_text()),
    )
    scratch_folds = _folds(scratch_payload)
    pretrained_folds = _folds(pretrained_payload)
    if (
        len(scratch_folds) != 5
        or len(pretrained_folds) != 5
        or any(
            scratch.fold_index != pretrained.fold_index
            or scratch.held_out_sequences
            != pretrained.held_out_sequences
            or scratch.labels != pretrained.labels
            for scratch, pretrained in zip(
                scratch_folds,
                pretrained_folds,
                strict=True,
            )
        )
    ):
        raise ValueError("v14 component folds differ")
    groups = tuple(fold.held_out_sequences for fold in scratch_folds)
    original_sequences = tuple(
        sequence for group in groups for sequence in group
    )
    if (
        len(original_sequences) != 16
        or len(set(original_sequences)) != 16
        or set(original_sequences)
        != {source.sequence for source in dataset.sources}
    ):
        raise ValueError("v15 base development groups differ")

    manifest_path = _resolve(qualification.manifest_path)
    if sha256_file(manifest_path) != qualification.manifest_sha256:
        raise ValueError("SNGS-081 qualification manifest hash differs")
    manifest = read_ball_reacquisition_manifest(manifest_path)
    if (
        manifest.sequence != "SNGS-081"
        or manifest.experiment_id != "ball-reacquisition-verifier-v14"
        or manifest.reacquisition_event_count != qualification.event_count
        or manifest.positive_reacquisition_event_count
        != qualification.positive_event_count
    ):
        raise ValueError("SNGS-081 qualification manifest differs")

    scratch = _mapping(training, "scratch")
    pretrained = _mapping(training, "pretrained")
    scratch_checkpoint_path = _resolve(
        _string(scratch, "checkpoint_path")
    )
    pretrained_checkpoint_path = _resolve(
        _string(pretrained, "checkpoint_path")
    )
    scratch_checkpoint_sha256 = _string(scratch, "checkpoint_sha256")
    pretrained_checkpoint_sha256 = _string(
        pretrained,
        "checkpoint_sha256",
    )
    if (
        sha256_file(scratch_checkpoint_path)
        != scratch_checkpoint_sha256
        or sha256_file(pretrained_checkpoint_path)
        != pretrained_checkpoint_sha256
    ):
        raise ValueError("v14 final component checkpoint hash differs")

    contract = BallReacquisitionFusionDevelopmentContract(
        predecessor_qualification_path=str(QUALIFICATION),
        predecessor_qualification_sha256=sha256_file(
            qualification_path
        ),
        predecessor_failure_path=str(FAILURE),
        predecessor_failure_sha256=sha256_file(failure_path),
        consensus_contract_path=str(CONSENSUS),
        consensus_contract_sha256=sha256_file(consensus_path),
        final_component_training_path=str(FINAL_TRAINING),
        final_component_training_sha256=sha256_file(training_path),
        scratch_cross_validation_path=(
            consensus.scratch_cross_validation_path
        ),
        scratch_cross_validation_sha256=(
            consensus.scratch_cross_validation_sha256
        ),
        pretrained_cross_validation_path=(
            consensus.pretrained_cross_validation_path
        ),
        pretrained_cross_validation_sha256=(
            consensus.pretrained_cross_validation_sha256
        ),
        development_dataset_path=consensus.dataset_evidence_path,
        development_dataset_sha256=consensus.dataset_evidence_sha256,
        qualification_manifest_path=qualification.manifest_path,
        qualification_manifest_sha256=qualification.manifest_sha256,
        scratch_checkpoint_path=_string(scratch, "checkpoint_path"),
        scratch_checkpoint_sha256=scratch_checkpoint_sha256,
        pretrained_checkpoint_path=_string(
            pretrained,
            "checkpoint_path",
        ),
        pretrained_checkpoint_sha256=pretrained_checkpoint_sha256,
        development_groups=(*groups, ("SNGS-081",)),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            contract.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": "frozen",
                "output": str(arguments.output),
                "output_sha256": sha256_file(output_path),
                "development_sequence_count": len(original_sequences) + 1,
                "development_group_count": len(contract.development_groups),
                "qualification_sequence": contract.qualification_sequence,
                "test_sequence": contract.test_sequence,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
