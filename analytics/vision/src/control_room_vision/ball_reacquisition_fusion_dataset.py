"""Leakage-safe dataset assembly for perspective-aware ball fusion."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from control_room_vision.ball_reacquisition_consensus_release import (
    BallReacquisitionConsensusEventPrediction,
)
from control_room_vision.ball_reacquisition_dataset import (
    BallReacquisitionSequenceManifest,
)
from control_room_vision.ball_reacquisition_fusion import (
    BallReacquisitionFusionModel,
    BallReacquisitionFusionRow,
    build_fusion_row,
)
from control_room_vision.ball_reacquisition_training import (
    BallReacquisitionFoldPredictions,
)


class BallReacquisitionFusionFoldRows(BallReacquisitionFusionModel):
    """One outer group of match-held-out component predictions."""

    fold_index: int = Field(ge=0)
    sequences: tuple[str, ...] = Field(min_length=1)
    rows: tuple[BallReacquisitionFusionRow, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_group(self) -> Self:
        if len(self.sequences) != len(set(self.sequences)):
            raise ValueError("fusion group sequences must be unique")
        if {row.sequence for row in self.rows} != set(self.sequences):
            raise ValueError("fusion group rows differ from sequences")
        identities = tuple(
            (row.sequence, row.source_frame_index) for row in self.rows
        )
        if len(identities) != len(set(identities)):
            raise ValueError("fusion group rows must be unique")
        return self


class BallReacquisitionFusionDatasetArtifact(
    BallReacquisitionFusionModel
):
    """Local row-level evidence grouped for outer cross-validation."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v15"] = (
        "ball-reacquisition-verifier-v15"
    )
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    group_count: int = Field(ge=1)
    sequence_count: int = Field(ge=1)
    event_count: int = Field(ge=1)
    positive_event_count: int = Field(ge=0)
    negative_event_count: int = Field(ge=0)
    groups: tuple[BallReacquisitionFusionFoldRows, ...] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        sequences = tuple(
            sequence for group in self.groups for sequence in group.sequences
        )
        rows = tuple(row for group in self.groups for row in group.rows)
        expected = (
            len(self.groups),
            len(sequences),
            len(rows),
            sum(row.label for row in rows),
            sum(row.label == 0 for row in rows),
        )
        actual = (
            self.group_count,
            self.sequence_count,
            self.event_count,
            self.positive_event_count,
            self.negative_event_count,
        )
        if actual != expected:
            raise ValueError("fusion dataset totals differ")
        if len(sequences) != len(set(sequences)):
            raise ValueError(
                "fusion dataset sequences must remain unique across groups"
            )
        if tuple(group.fold_index for group in self.groups) != tuple(
            range(len(self.groups))
        ):
            raise ValueError("fusion dataset fold indices differ")
        return self


class BallReacquisitionFusionGroupReference(
    BallReacquisitionFusionModel
):
    """Committed counts for one local fusion group."""

    fold_index: int = Field(ge=0)
    sequences: tuple[str, ...] = Field(min_length=1)
    event_count: int = Field(ge=1)
    positive_event_count: int = Field(ge=0)
    negative_event_count: int = Field(ge=0)


class BallReacquisitionFusionDatasetEvidence(
    BallReacquisitionFusionModel
):
    """Committed hash and counts for local fusion rows."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-reacquisition-verifier-v15"] = (
        "ball-reacquisition-verifier-v15"
    )
    status: Literal["development_dataset_built"] = (
        "development_dataset_built"
    )
    contract_path: str = Field(min_length=1)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rows_path: str = Field(min_length=1)
    rows_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    group_count: int = Field(ge=1)
    sequence_count: int = Field(ge=1)
    event_count: int = Field(ge=1)
    positive_event_count: int = Field(ge=0)
    negative_event_count: int = Field(ge=0)
    groups: tuple[BallReacquisitionFusionGroupReference, ...] = Field(
        min_length=1
    )
    qualification_sequence: Literal["SNGS-082"] = "SNGS-082"
    test_sequence: Literal["SNGS-083"] = "SNGS-083"
    qualification_access_status: Literal[
        "not_downloaded_not_inspected"
    ] = "not_downloaded_not_inspected"
    test_access_status: Literal["not_downloaded_not_inspected"] = (
        "not_downloaded_not_inspected"
    )
    data_policy: str = (
        "Fusion rows remain local because they are derived from licensed "
        "match annotations and frames. Committed evidence contains hashes "
        "and aggregate counts only."
    )

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        sequences = tuple(
            sequence for group in self.groups for sequence in group.sequences
        )
        expected = (
            len(self.groups),
            len(sequences),
            sum(group.event_count for group in self.groups),
            sum(group.positive_event_count for group in self.groups),
            sum(group.negative_event_count for group in self.groups),
        )
        actual = (
            self.group_count,
            self.sequence_count,
            self.event_count,
            self.positive_event_count,
            self.negative_event_count,
        )
        if actual != expected:
            raise ValueError("fusion dataset evidence totals differ")
        if len(sequences) != len(set(sequences)):
            raise ValueError(
                "fusion evidence sequences must remain unique"
            )
        return self


def pair_fold_rows(
    *,
    scratch: BallReacquisitionFoldPredictions,
    pretrained: BallReacquisitionFoldPredictions,
    manifests: tuple[BallReacquisitionSequenceManifest, ...],
) -> tuple[BallReacquisitionFusionRow, ...]:
    """Align paired component OOF predictions with manifest geometry."""

    if (
        scratch.fold_index != pretrained.fold_index
        or scratch.held_out_sequences != pretrained.held_out_sequences
        or scratch.labels != pretrained.labels
    ):
        raise ValueError("fusion component fold labels differ")
    if tuple(manifest.sequence for manifest in manifests) != (
        scratch.held_out_sequences
    ):
        raise ValueError("fusion manifest sequence order differs")
    event_examples = tuple(
        (manifest, example)
        for manifest in manifests
        for example in manifest.examples
        if example.reacquisition_event
    )
    labels = tuple(example.label for _, example in event_examples)
    if labels != scratch.labels:
        raise ValueError("fusion manifest labels differ")
    return tuple(
        build_fusion_row(
            sequence=example.sequence,
            source_frame_index=example.source_frame_index,
            scratch_probability=scratch_probability,
            pretrained_probability=pretrained_probability,
            candidate_box=example.candidate.box,
            frame_width=manifest.frame_width,
            frame_height=manifest.frame_height,
            label=example.label,
        )
        for (
            (manifest, example),
            scratch_probability,
            pretrained_probability,
        ) in zip(
            event_examples,
            scratch.probabilities,
            pretrained.probabilities,
            strict=True,
        )
    )


def qualification_rows(
    *,
    predictions: tuple[
        BallReacquisitionConsensusEventPrediction,
        ...,
    ],
    manifest: BallReacquisitionSequenceManifest,
) -> tuple[BallReacquisitionFusionRow, ...]:
    """Build SNGS081 rows from scores made before qualification access."""

    if manifest.sequence != "SNGS-081":
        raise ValueError("fusion qualification rows require SNGS-081")
    examples = tuple(
        example
        for example in manifest.examples
        if example.reacquisition_event
    )
    identities = tuple(
        (example.source_frame_index, example.label)
        for example in examples
    )
    prediction_identities = tuple(
        (prediction.source_frame_index, prediction.label)
        for prediction in predictions
    )
    if identities != prediction_identities:
        raise ValueError(
            "qualification prediction and manifest order differs"
        )
    return tuple(
        build_fusion_row(
            sequence=example.sequence,
            source_frame_index=example.source_frame_index,
            scratch_probability=prediction.scratch_probability,
            pretrained_probability=prediction.pretrained_probability,
            candidate_box=example.candidate.box,
            frame_width=manifest.frame_width,
            frame_height=manifest.frame_height,
            label=example.label,
        )
        for prediction, example in zip(predictions, examples, strict=True)
    )


def write_fusion_dataset_artifact(
    artifact: BallReacquisitionFusionDatasetArtifact,
    path: Path,
) -> None:
    """Write local row evidence once without replacement."""

    if path.exists():
        raise FileExistsError(f"fusion dataset rows already exist: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "xt", encoding="utf-8") as output:
        json.dump(artifact.model_dump(mode="json"), output, sort_keys=True)
        output.write("\n")


def read_fusion_dataset_artifact(
    path: Path,
) -> BallReacquisitionFusionDatasetArtifact:
    """Read local row evidence through its strict schema."""

    with gzip.open(path, "rt", encoding="utf-8") as source:
        return BallReacquisitionFusionDatasetArtifact.model_validate(
            json.load(source)
        )
