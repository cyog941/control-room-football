"""Immutable validation-only confidence selection for the compact ball model."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.assets import sha256_file
from control_room_vision.ball_dataset import MatchSeparatedBallDatasetManifest
from control_room_vision.ball_inference import (
    BallTilePredictor,
    infer_full_frame_ball,
    infer_full_frame_ball_candidates,
)
from control_room_vision.ball_threshold import (
    BallThresholdMetrics,
    evaluate_ball_threshold,
    select_ball_confidence_threshold,
)
from control_room_vision.ball_tracking import (
    BallTemporalConfig,
    track_ball_candidates,
)
from control_room_vision.ball_training import BallTrainingEvidence
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)
from control_room_vision.gamestate import GameStateSequence


class BallCalibrationModel(BaseModel):
    """Immutable base for validation-threshold evidence."""

    model_config = ConfigDict(frozen=True)


class BallValidationContract(BallCalibrationModel):
    """Verified checkpoint and validation split, with no test exposure."""

    training_run_id: str = Field(min_length=1)
    dataset_manifest_path: str = Field(min_length=1)
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    validation_sequences: tuple[str, ...] = Field(min_length=1)
    tile_size: int = Field(gt=0)


class BallThresholdEvidence(BallCalibrationModel):
    """Reproducible selection of one deployable confidence threshold."""

    schema_version: Literal["1.0", "2.0"] = "1.0"
    run_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    training_run_id: str = Field(min_length=1)
    selection_policy: Literal[
        "validation_full_frame_f1",
        "validation_independent_activation_then_temporal_evaluation",
    ] = (
        "validation_full_frame_f1"
    )
    dataset_manifest_path: str = Field(min_length=1)
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    validation_sequences: tuple[str, ...] = Field(min_length=1)
    frame_count: int = Field(ge=1)
    tile_size: int = Field(gt=0)
    candidate_floor: float = Field(ge=0, le=1)
    maximum_center_error_px: float = Field(ge=0)
    selected: BallThresholdMetrics
    temporal_config: BallTemporalConfig | None = None
    dependency_versions: dict[str, str]
    hardware: str = Field(min_length=1)


def validate_ball_validation_contract(
    *,
    training_evidence_path: Path,
    dataset_manifest_path: Path,
    checkpoint_path: Path,
) -> BallValidationContract:
    """Link threshold selection to training while rejecting split leakage."""

    training = BallTrainingEvidence.model_validate_json(
        training_evidence_path.read_text()
    )
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        dataset_manifest_path.read_text()
    )
    manifest_sha256 = sha256_file(dataset_manifest_path)
    if training.dataset_manifest_sha256 != manifest_sha256:
        raise ValueError("dataset manifest hash differs from training evidence")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if training.best_checkpoint_sha256 != checkpoint_sha256:
        raise ValueError("checkpoint hash differs from training evidence")

    train_sequences = set(manifest.split_sequences["train"])
    validation_sequences = tuple(manifest.split_sequences["validation"])
    test_sequences = set(manifest.split_sequences["test"])
    if (
        train_sequences & set(validation_sequences)
        or train_sequences & test_sequences
        or set(validation_sequences) & test_sequences
    ):
        raise ValueError("dataset manifest leaks sequences across splits")
    return BallValidationContract(
        training_run_id=training.run_id,
        dataset_manifest_path=str(dataset_manifest_path),
        dataset_manifest_sha256=manifest_sha256,
        checkpoint_path=str(checkpoint_path),
        checkpoint_sha256=checkpoint_sha256,
        validation_sequences=validation_sequences,
        tile_size=manifest.tile_size,
    )


def ball_truth_by_frame(
    sequence: GameStateSequence,
    *,
    frame_indices: tuple[int, ...],
) -> dict[int, tuple[BoundingBox, ...]]:
    """Select only annotated balls for the explicitly requested frames."""

    requested = set(frame_indices)
    result: dict[int, list[BoundingBox]] = defaultdict(list)
    for frame_index in requested:
        result[frame_index]
    for annotation in sequence.annotations:
        if (
            annotation.frame_index in requested
            and annotation.object_class is ObjectClass.BALL
        ):
            result[annotation.frame_index].append(annotation.box)
    return {
        frame_index: tuple(boxes)
        for frame_index, boxes in sorted(result.items())
    }


def validation_source_frame_indices(
    manifest: MatchSeparatedBallDatasetManifest,
    *,
    sequence: str,
) -> tuple[int, ...]:
    """Return unique one-based source frames for one validation sequence."""

    if sequence not in manifest.split_sequences["validation"]:
        raise ValueError(f"{sequence} is not a validation sequence")
    return tuple(
        sorted(
            {
                entry.source_frame_index
                for entry in manifest.entries
                if entry.split == "validation" and entry.sequence == sequence
            }
        )
    )


def infer_ball_source_frames(
    *,
    frames_root: Path,
    source_frame_indices: tuple[int, ...],
    predictor: BallTilePredictor,
    tile_size: int,
    confidence_threshold: float,
) -> dict[int, ImageDetection | None]:
    """Run tiled inference on explicit source images using model frame indices."""

    predictions: dict[int, ImageDetection | None] = {}
    for source_frame_index in source_frame_indices:
        image_path = frames_root / f"{source_frame_index:06d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"could not read source frame: {image_path}")
        predictions[source_frame_index - 1] = infer_full_frame_ball(
            np.asarray(image, dtype=np.uint8),
            predictor=predictor,
            tile_size=tile_size,
            confidence_threshold=confidence_threshold,
        )
    return predictions


def infer_ball_source_frame_candidates(
    *,
    frames_root: Path,
    source_frame_indices: tuple[int, ...],
    predictor: BallTilePredictor,
    tile_size: int,
    confidence_threshold: float,
) -> dict[int, tuple[ImageDetection, ...]]:
    """Run tiled inference once while retaining alternatives for temporal tracking."""

    predictions: dict[int, tuple[ImageDetection, ...]] = {}
    for source_frame_index in source_frame_indices:
        image_path = frames_root / f"{source_frame_index:06d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"could not read source frame: {image_path}")
        predictions[source_frame_index - 1] = infer_full_frame_ball_candidates(
            np.asarray(image, dtype=np.uint8),
            predictor=predictor,
            tile_size=tile_size,
            confidence_threshold=confidence_threshold,
        )
    return predictions


def calibrate_ball_threshold(
    *,
    manifest: MatchSeparatedBallDatasetManifest,
    sequence: GameStateSequence,
    frames_root: Path,
    predictor: BallTilePredictor,
    candidate_floor: float,
    maximum_center_error_px: float,
) -> BallThresholdMetrics:
    """Select one confidence threshold using full validation frames only."""

    source_frame_indices = validation_source_frame_indices(
        manifest,
        sequence=sequence.name,
    )
    predictions = infer_ball_source_frames(
        frames_root=frames_root,
        source_frame_indices=source_frame_indices,
        predictor=predictor,
        tile_size=manifest.tile_size,
        confidence_threshold=candidate_floor,
    )
    truth = ball_truth_by_frame(
        sequence,
        frame_indices=tuple(index - 1 for index in source_frame_indices),
    )
    return select_ball_confidence_threshold(
        predictions_by_frame=predictions,
        truth_by_frame=truth,
        maximum_center_error_px=maximum_center_error_px,
    )


def calibrate_temporal_ball_threshold(
    *,
    manifest: MatchSeparatedBallDatasetManifest,
    sequence: GameStateSequence,
    frames_root: Path,
    predictor: BallTilePredictor,
    candidate_floor: float,
    maximum_center_error_px: float,
    temporal_template: BallTemporalConfig,
) -> tuple[BallThresholdMetrics, BallTemporalConfig]:
    """Select only the track-activation threshold on validation full frames."""

    source_frame_indices = validation_source_frame_indices(
        manifest,
        sequence=sequence.name,
    )
    candidates = infer_ball_source_frame_candidates(
        frames_root=frames_root,
        source_frame_indices=source_frame_indices,
        predictor=predictor,
        tile_size=manifest.tile_size,
        confidence_threshold=candidate_floor,
    )
    truth = ball_truth_by_frame(
        sequence,
        frame_indices=tuple(index - 1 for index in source_frame_indices),
    )
    independent_predictions = {
        frame_index: frame_candidates[0] if frame_candidates else None
        for frame_index, frame_candidates in candidates.items()
    }
    independent_selection = select_ball_confidence_threshold(
        predictions_by_frame=independent_predictions,
        truth_by_frame=truth,
        maximum_center_error_px=maximum_center_error_px,
    )
    config = temporal_template.model_copy(
        update={"activation_threshold": independent_selection.threshold}
    )
    predictions = track_ball_candidates(candidates, config=config)
    metrics = evaluate_ball_threshold(
        predictions_by_frame=predictions,
        truth_by_frame=truth,
        threshold=0.0,
        maximum_center_error_px=maximum_center_error_px,
    ).model_copy(update={"threshold": independent_selection.threshold})
    return metrics, config


def build_ball_threshold_evidence(
    *,
    run_id: str,
    contract: BallValidationContract,
    frame_count: int,
    candidate_floor: float,
    maximum_center_error_px: float,
    selected: BallThresholdMetrics,
    temporal_config: BallTemporalConfig | None = None,
    dependency_versions: dict[str, str],
    hardware: str,
) -> BallThresholdEvidence:
    """Freeze the validation-selected threshold and its exact inputs."""

    if (
        temporal_config is not None
        and temporal_config.activation_threshold != selected.threshold
    ):
        raise ValueError(
            "temporal activation threshold differs from selected validation threshold"
        )
    return BallThresholdEvidence(
        schema_version="2.0" if temporal_config is not None else "1.0",
        run_id=run_id,
        training_run_id=contract.training_run_id,
        selection_policy=(
            "validation_independent_activation_then_temporal_evaluation"
            if temporal_config is not None
            else "validation_full_frame_f1"
        ),
        dataset_manifest_path=contract.dataset_manifest_path,
        dataset_manifest_sha256=contract.dataset_manifest_sha256,
        checkpoint_path=contract.checkpoint_path,
        checkpoint_sha256=contract.checkpoint_sha256,
        validation_sequences=contract.validation_sequences,
        frame_count=frame_count,
        tile_size=contract.tile_size,
        candidate_floor=candidate_floor,
        maximum_center_error_px=maximum_center_error_px,
        selected=selected,
        temporal_config=temporal_config,
        dependency_versions=dependency_versions,
        hardware=hardware,
    )


def write_ball_threshold_evidence(
    evidence: BallThresholdEvidence,
    path: Path,
) -> None:
    """Persist threshold selection as stable JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
