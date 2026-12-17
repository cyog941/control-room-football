#!/usr/bin/env python3
"""Assemble hash-bound match-held-out rows for v15 fusion."""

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
    BallReacquisitionSequenceManifest,
    read_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_fusion_contract import (  # noqa: E402
    BallReacquisitionFusionDevelopmentContract,
)
from control_room_vision.ball_reacquisition_fusion_dataset import (  # noqa: E402
    BallReacquisitionFusionDatasetArtifact,
    BallReacquisitionFusionDatasetEvidence,
    BallReacquisitionFusionFoldRows,
    BallReacquisitionFusionGroupReference,
    pair_fold_rows,
    qualification_rows,
    write_fusion_dataset_artifact,
)
from control_room_vision.ball_reacquisition_training import (  # noqa: E402
    BallReacquisitionFoldPredictions,
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _require_hash(path: Path, expected: str, *, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    if sha256_file(path) != expected:
        raise ValueError(f"{label} hash differs")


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


def _folds(path: Path) -> tuple[BallReacquisitionFoldPredictions, ...]:
    payload = cast(dict[str, object], json.loads(path.read_text()))
    raw = payload.get("folds")
    if not isinstance(raw, list):
        raise ValueError(f"cross-validation folds are missing: {path}")
    return tuple(
        BallReacquisitionFoldPredictions.model_validate(item)
        for item in cast(list[object], raw)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    contract_path = _resolve(arguments.contract)
    rows_path = _resolve(arguments.rows)
    output_path = _resolve(arguments.output)
    if rows_path.exists() or output_path.exists():
        raise FileExistsError("v15 fusion dataset output already exists")

    contract = (
        BallReacquisitionFusionDevelopmentContract.model_validate_json(
            contract_path.read_text()
        )
    )
    for sequence in (
        contract.qualification_sequence,
        contract.test_sequence,
    ):
        _assert_sealed(sequence)
    referenced = (
        (
            _resolve(contract.predecessor_qualification_path),
            contract.predecessor_qualification_sha256,
            "predecessor qualification",
        ),
        (
            _resolve(contract.predecessor_failure_path),
            contract.predecessor_failure_sha256,
            "predecessor failure",
        ),
        (
            _resolve(contract.consensus_contract_path),
            contract.consensus_contract_sha256,
            "consensus contract",
        ),
        (
            _resolve(contract.final_component_training_path),
            contract.final_component_training_sha256,
            "component training",
        ),
        (
            _resolve(contract.scratch_cross_validation_path),
            contract.scratch_cross_validation_sha256,
            "scratch cross-validation",
        ),
        (
            _resolve(contract.pretrained_cross_validation_path),
            contract.pretrained_cross_validation_sha256,
            "pretrained cross-validation",
        ),
        (
            _resolve(contract.development_dataset_path),
            contract.development_dataset_sha256,
            "development dataset",
        ),
        (
            _resolve(contract.qualification_manifest_path),
            contract.qualification_manifest_sha256,
            "SNGS-081 manifest",
        ),
        (
            _resolve(contract.scratch_checkpoint_path),
            contract.scratch_checkpoint_sha256,
            "scratch checkpoint",
        ),
        (
            _resolve(contract.pretrained_checkpoint_path),
            contract.pretrained_checkpoint_sha256,
            "pretrained checkpoint",
        ),
    )
    for path, expected, label in referenced:
        _require_hash(path, expected, label=label)

    dataset = (
        BallReacquisitionDevelopmentDatasetEvidence.model_validate_json(
            _resolve(contract.development_dataset_path).read_text()
        )
    )
    references = {
        reference.sequence: reference for reference in dataset.sources
    }
    scratch_folds = _folds(
        _resolve(contract.scratch_cross_validation_path)
    )
    pretrained_folds = _folds(
        _resolve(contract.pretrained_cross_validation_path)
    )
    groups: list[BallReacquisitionFusionFoldRows] = []
    for fold_index, (scratch, pretrained) in enumerate(
        zip(scratch_folds, pretrained_folds, strict=True)
    ):
        expected_sequences = contract.development_groups[fold_index]
        if scratch.held_out_sequences != expected_sequences:
            raise ValueError("component fold differs from v15 contract")
        manifests: list[BallReacquisitionSequenceManifest] = []
        for sequence in expected_sequences:
            reference = references[sequence]
            manifest_path = _resolve(reference.manifest_path)
            _require_hash(
                manifest_path,
                reference.manifest_sha256,
                label=f"{sequence} manifest",
            )
            manifest = read_ball_reacquisition_manifest(manifest_path)
            if (
                manifest.sequence != reference.sequence
                or manifest.example_count != reference.example_count
                or manifest.reacquisition_event_count
                != reference.reacquisition_event_count
            ):
                raise ValueError(
                    f"{sequence} manifest differs from dataset evidence"
                )
            manifests.append(manifest)
        rows = pair_fold_rows(
            scratch=scratch,
            pretrained=pretrained,
            manifests=tuple(manifests),
        )
        groups.append(
            BallReacquisitionFusionFoldRows(
                fold_index=fold_index,
                sequences=expected_sequences,
                rows=rows,
            )
        )

    qualification = (
        BallReacquisitionConsensusQualificationEvidence.model_validate_json(
            _resolve(contract.predecessor_qualification_path).read_text()
        )
    )
    qualification_manifest = read_ball_reacquisition_manifest(
        _resolve(contract.qualification_manifest_path)
    )
    sngs081_rows = qualification_rows(
        predictions=qualification.event_predictions,
        manifest=qualification_manifest,
    )
    groups.append(
        BallReacquisitionFusionFoldRows(
            fold_index=5,
            sequences=("SNGS-081",),
            rows=sngs081_rows,
        )
    )
    rows = tuple(row for group in groups for row in group.rows)
    artifact = BallReacquisitionFusionDatasetArtifact(
        contract_sha256=sha256_file(contract_path),
        group_count=len(groups),
        sequence_count=sum(len(group.sequences) for group in groups),
        event_count=len(rows),
        positive_event_count=sum(row.label for row in rows),
        negative_event_count=sum(row.label == 0 for row in rows),
        groups=tuple(groups),
    )
    write_fusion_dataset_artifact(artifact, rows_path)
    group_references = tuple(
        BallReacquisitionFusionGroupReference(
            fold_index=group.fold_index,
            sequences=group.sequences,
            event_count=len(group.rows),
            positive_event_count=sum(row.label for row in group.rows),
            negative_event_count=sum(row.label == 0 for row in group.rows),
        )
        for group in groups
    )
    evidence = BallReacquisitionFusionDatasetEvidence(
        contract_path=str(arguments.contract),
        contract_sha256=sha256_file(contract_path),
        rows_path=str(arguments.rows),
        rows_sha256=sha256_file(rows_path),
        group_count=artifact.group_count,
        sequence_count=artifact.sequence_count,
        event_count=artifact.event_count,
        positive_event_count=artifact.positive_event_count,
        negative_event_count=artifact.negative_event_count,
        groups=group_references,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
