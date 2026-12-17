"""One-shot held-out evaluation evidence for the compact ball detector."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.assets import sha256_file
from control_room_vision.ball_calibration import (
    BallThresholdEvidence,
    ball_truth_by_frame,
    infer_ball_source_frame_candidates,
    infer_ball_source_frames,
)
from control_room_vision.ball_dataset import MatchSeparatedBallDatasetManifest
from control_room_vision.ball_inference import BallTilePredictor
from control_room_vision.ball_threshold import evaluate_ball_threshold
from control_room_vision.ball_tracking import (
    BallTemporalConfig,
    track_ball_candidates,
)
from control_room_vision.ball_training import BallTrainingEvidence
from control_room_vision.gamestate import GameStateSequence

MINIMUM_FULL_FRAME_PRECISION = 0.8
MINIMUM_FULL_FRAME_RECALL = 0.7


class BallEvaluationModel(BaseModel):
    """Immutable base for held-out detector evidence."""

    model_config = ConfigDict(frozen=True)


class BallTestContract(BallEvaluationModel):
    """Verified link from training and validation to reserved test sequences."""

    training_run_id: str = Field(min_length=1)
    dataset_manifest_path: str = Field(min_length=1)
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    threshold_evidence_path: str = Field(min_length=1)
    threshold_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    frozen_threshold: float = Field(ge=0, le=1)
    tile_size: int = Field(gt=0)
    maximum_center_error_px: float = Field(ge=0)
    test_sequences: tuple[str, ...] = Field(min_length=1)
    temporal_config: BallTemporalConfig | None = None


class BallTileTestMetrics(BallEvaluationModel):
    """Tile-level held-out measurements reported by Ultralytics."""

    image_count: int = Field(ge=1)
    instance_count: int = Field(ge=1)
    precision_at_best_f1: float = Field(ge=0, le=1)
    recall_at_best_f1: float = Field(ge=0, le=1)
    map50: float = Field(ge=0, le=1)
    map50_95: float = Field(ge=0, le=1)
    inference_ms_per_image: float = Field(ge=0)


class BallFullFrameTestMetrics(BallEvaluationModel):
    """Deployment-style test metrics at the frozen validation threshold."""

    frame_count: int = Field(ge=1)
    ground_truth_ball_frames: int = Field(ge=1)
    threshold: float = Field(ge=0, le=1)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    end_to_end_ms_per_frame: float = Field(default=0, ge=0)


class BallTestEvidence(BallEvaluationModel):
    """Machine-readable result for one final held-out evaluation."""

    schema_version: Literal["2.0", "3.0"] = "2.0"
    run_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    training_run_id: str = Field(min_length=1)
    evaluation_policy: Literal["one_shot_held_out_sequence"] = (
        "one_shot_held_out_sequence"
    )
    dataset_manifest_path: str = Field(min_length=1)
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    threshold_evidence_path: str = Field(min_length=1)
    threshold_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tile_size: int = Field(gt=0)
    maximum_center_error_px: float = Field(ge=0)
    test_sequences: tuple[str, ...] = Field(min_length=1)
    temporal_config: BallTemporalConfig | None = None
    status: Literal["passed", "failed"]
    minimum_full_frame_precision: float = Field(ge=0, le=1)
    minimum_full_frame_recall: float = Field(ge=0, le=1)
    reasons: tuple[str, ...] = ()
    tile_metrics: BallTileTestMetrics
    full_frame_metrics: BallFullFrameTestMetrics
    dependency_versions: dict[str, str]
    hardware: str = Field(min_length=1)


def evaluate_ball_test_sequence(
    *,
    manifest: MatchSeparatedBallDatasetManifest,
    sequence: GameStateSequence,
    frames_root: Path,
    predictor: BallTilePredictor,
    frozen_threshold: float,
    maximum_center_error_px: float,
    temporal_config: BallTemporalConfig | None = None,
) -> BallFullFrameTestMetrics:
    """Measure one held-out sequence without selecting on its outcomes."""

    if sequence.name not in manifest.split_sequences["test"]:
        raise ValueError(f"{sequence.name} is not a test sequence")
    source_frame_indices = tuple(
        sorted(
            {
                entry.source_frame_index
                for entry in manifest.entries
                if entry.split == "test" and entry.sequence == sequence.name
            }
        )
    )
    if not source_frame_indices:
        raise ValueError(f"test sequence has no sampled frames: {sequence.name}")
    inference_started = perf_counter()
    if temporal_config is None:
        predictions = infer_ball_source_frames(
            frames_root=frames_root,
            source_frame_indices=source_frame_indices,
            predictor=predictor,
            tile_size=manifest.tile_size,
            confidence_threshold=frozen_threshold,
        )
        evaluation_threshold = frozen_threshold
    else:
        if temporal_config.activation_threshold != frozen_threshold:
            raise ValueError(
                "temporal activation threshold differs from frozen threshold"
            )
        candidates = infer_ball_source_frame_candidates(
            frames_root=frames_root,
            source_frame_indices=source_frame_indices,
            predictor=predictor,
            tile_size=manifest.tile_size,
            confidence_threshold=temporal_config.continuation_threshold,
        )
        predictions = track_ball_candidates(
            candidates,
            config=temporal_config,
        )
        evaluation_threshold = 0.0
    end_to_end_ms_per_frame = (
        (perf_counter() - inference_started)
        * 1000
        / len(source_frame_indices)
    )
    truth = ball_truth_by_frame(
        sequence,
        frame_indices=tuple(index - 1 for index in source_frame_indices),
    )
    frame_metrics = evaluate_ball_threshold(
        predictions_by_frame=predictions,
        truth_by_frame=truth,
        threshold=evaluation_threshold,
        maximum_center_error_px=maximum_center_error_px,
    )
    return BallFullFrameTestMetrics(
        frame_count=len(source_frame_indices),
        ground_truth_ball_frames=sum(bool(boxes) for boxes in truth.values()),
        threshold=frozen_threshold,
        true_positives=frame_metrics.true_positives,
        false_positives=frame_metrics.false_positives,
        false_negatives=frame_metrics.false_negatives,
        precision=frame_metrics.precision,
        recall=frame_metrics.recall,
        f1=frame_metrics.f1,
        end_to_end_ms_per_frame=end_to_end_ms_per_frame,
    )


def validate_ball_test_contract(
    *,
    training_evidence_path: Path,
    threshold_evidence_path: Path,
    threshold_evidence_sha256: str,
    dataset_manifest_path: Path,
    checkpoint_path: Path,
) -> BallTestContract:
    """Reject test access unless training and validation evidence are frozen."""

    training = BallTrainingEvidence.model_validate_json(
        training_evidence_path.read_text()
    )
    threshold_evidence = BallThresholdEvidence.model_validate_json(
        threshold_evidence_path.read_text()
    )
    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        dataset_manifest_path.read_text()
    )
    actual_threshold_sha256 = sha256_file(threshold_evidence_path)
    if actual_threshold_sha256 != threshold_evidence_sha256:
        raise ValueError("threshold evidence hash differs from frozen value")
    manifest_sha256 = sha256_file(dataset_manifest_path)
    if training.dataset_manifest_sha256 != manifest_sha256:
        raise ValueError("dataset manifest hash differs from training evidence")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if training.best_checkpoint_sha256 != checkpoint_sha256:
        raise ValueError("checkpoint hash differs from training evidence")
    if threshold_evidence.training_run_id != training.run_id:
        raise ValueError("threshold evidence names a different training run")
    if threshold_evidence.dataset_manifest_sha256 != manifest_sha256:
        raise ValueError("threshold evidence names a different dataset manifest")
    if threshold_evidence.checkpoint_sha256 != checkpoint_sha256:
        raise ValueError("threshold evidence names a different checkpoint")

    train_sequences = set(manifest.split_sequences["train"])
    validation_sequences = set(manifest.split_sequences["validation"])
    test_sequences = tuple(manifest.split_sequences["test"])
    if (
        train_sequences & validation_sequences
        or train_sequences & set(test_sequences)
        or validation_sequences & set(test_sequences)
    ):
        raise ValueError("dataset manifest leaks sequences across splits")
    if set(threshold_evidence.validation_sequences) != validation_sequences:
        raise ValueError(
            "threshold evidence differs from the manifest validation split"
        )
    return BallTestContract(
        training_run_id=training.run_id,
        dataset_manifest_path=str(dataset_manifest_path),
        dataset_manifest_sha256=manifest_sha256,
        checkpoint_path=str(checkpoint_path),
        checkpoint_sha256=checkpoint_sha256,
        threshold_evidence_path=str(threshold_evidence_path),
        threshold_evidence_sha256=actual_threshold_sha256,
        frozen_threshold=threshold_evidence.selected.threshold,
        tile_size=threshold_evidence.tile_size,
        maximum_center_error_px=threshold_evidence.maximum_center_error_px,
        test_sequences=test_sequences,
        temporal_config=threshold_evidence.temporal_config,
    )


def build_ball_test_evidence(
    *,
    run_id: str,
    contract: BallTestContract,
    tile_metrics: BallTileTestMetrics,
    full_frame_metrics: BallFullFrameTestMetrics,
    dependency_versions: dict[str, str],
    hardware: str,
) -> BallTestEvidence:
    """Build the immutable result after the one-shot evaluation finishes."""

    if full_frame_metrics.threshold != contract.frozen_threshold:
        raise ValueError(
            "full-frame metrics do not use the frozen validation threshold"
        )
    reasons: list[str] = []
    if full_frame_metrics.precision < MINIMUM_FULL_FRAME_PRECISION:
        reasons.append("full_frame_precision_below_threshold")
    if full_frame_metrics.recall < MINIMUM_FULL_FRAME_RECALL:
        reasons.append("full_frame_recall_below_threshold")
    return BallTestEvidence(
        schema_version="3.0" if contract.temporal_config is not None else "2.0",
        run_id=run_id,
        training_run_id=contract.training_run_id,
        dataset_manifest_path=contract.dataset_manifest_path,
        dataset_manifest_sha256=contract.dataset_manifest_sha256,
        checkpoint_path=contract.checkpoint_path,
        checkpoint_sha256=contract.checkpoint_sha256,
        threshold_evidence_path=contract.threshold_evidence_path,
        threshold_evidence_sha256=contract.threshold_evidence_sha256,
        tile_size=contract.tile_size,
        maximum_center_error_px=contract.maximum_center_error_px,
        test_sequences=contract.test_sequences,
        temporal_config=contract.temporal_config,
        status="failed" if reasons else "passed",
        minimum_full_frame_precision=MINIMUM_FULL_FRAME_PRECISION,
        minimum_full_frame_recall=MINIMUM_FULL_FRAME_RECALL,
        reasons=tuple(reasons),
        tile_metrics=tile_metrics,
        full_frame_metrics=full_frame_metrics,
        dependency_versions=dependency_versions,
        hardware=hardware,
    )


def write_ball_test_evidence(
    evidence: BallTestEvidence,
    path: Path,
) -> None:
    """Persist one held-out result without mutating the training record."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
