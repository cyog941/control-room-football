"""Frozen temporal-policy qualification before a one-shot release test."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.assets import sha256_file
from control_room_vision.ball_calibration import (
    ball_truth_by_frame,
    infer_ball_source_frame_candidates,
)
from control_room_vision.ball_evaluation import BallFullFrameTestMetrics
from control_room_vision.ball_inference import BallTilePredictor
from control_room_vision.ball_threshold import evaluate_ball_threshold
from control_room_vision.ball_tracking import BallTemporalConfig, track_ball_candidates
from control_room_vision.gamestate import GameStateSequence


class BallPolicyModel(BaseModel):
    """Immutable base for policy contracts and evidence."""

    model_config = ConfigDict(frozen=True)


class BallPolicyModelLineage(BallPolicyModel):
    """Detector artifacts reused by the policy-only experiment."""

    training_run_id: str = Field(min_length=1)
    training_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BallTrainingEvidenceIdentity(BallPolicyModel):
    """Minimum audited identity read from a detector training run."""

    run_id: str = Field(min_length=1)
    best_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class FrozenBallTemporalPolicy(BallPolicyModel):
    """Preregistered temporal policy with an explicit candidate floor."""

    selection_mode: Literal[
        "causal_constant_velocity",
        "causal_constant_velocity_with_confident_reacquisition",
    ]
    activation_threshold: float = Field(ge=0, le=1)
    candidate_floor: float = Field(ge=0, le=1)
    continuation_threshold: float = Field(ge=0, le=1)
    reacquisition_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    maximum_displacement_px_per_sample: float = Field(gt=0)
    nominal_frame_step: int = Field(ge=1)
    maximum_gap_samples: int = Field(ge=0)
    continuity_weight: float = Field(ge=0)
    use_velocity: bool

    @model_validator(mode="after")
    def validate_selection_mode(self) -> Self:
        uses_reacquisition = self.selection_mode == (
            "causal_constant_velocity_with_confident_reacquisition"
        )
        if uses_reacquisition != (self.reacquisition_threshold is not None):
            raise ValueError(
                "reacquisition mode and threshold must be declared together"
            )
        return self

    def temporal_config(self) -> BallTemporalConfig:
        """Return the tracker configuration without the inference-only floor."""

        return BallTemporalConfig(
            activation_threshold=self.activation_threshold,
            continuation_threshold=self.continuation_threshold,
            reacquisition_threshold=self.reacquisition_threshold,
            maximum_displacement_px_per_sample=(
                self.maximum_displacement_px_per_sample
            ),
            nominal_frame_step=self.nominal_frame_step,
            maximum_gap_samples=self.maximum_gap_samples,
            continuity_weight=self.continuity_weight,
            use_velocity=self.use_velocity,
        )


class BallPolicyGate(BallPolicyModel):
    """One frozen sequence-level precision and recall gate."""

    sequence: str = Field(min_length=1)
    frame_stride: int = Field(ge=1)
    maximum_center_error_px: float = Field(ge=0)
    minimum_full_frame_precision: float = Field(ge=0, le=1)
    minimum_full_frame_recall: float = Field(ge=0, le=1)
    policy: str = Field(min_length=1)


class BallPolicyExperimentContract(BallPolicyModel):
    """Public preregistration consumed by qualification and release tooling."""

    schema_version: Literal["1.0"]
    experiment_id: str = Field(min_length=1)
    model_lineage: BallPolicyModelLineage
    frozen_temporal_policy: FrozenBallTemporalPolicy
    validation_gate: BallPolicyGate
    release_gate: BallPolicyGate


class BallPolicyLineage(BallPolicyModel):
    """Verified local inputs for one frozen policy experiment."""

    experiment_id: str = Field(min_length=1)
    contract_path: str = Field(min_length=1)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_run_id: str = Field(min_length=1)
    training_evidence_path: str = Field(min_length=1)
    training_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_floor: float = Field(ge=0, le=1)
    temporal_config: BallTemporalConfig
    validation_sequence: str = Field(min_length=1)
    test_sequence: str = Field(min_length=1)
    validation_gate: BallPolicyGate
    release_gate: BallPolicyGate


class BallPolicyGateEvidence(BallPolicyModel):
    """Hash-linked result for validation qualification or one-shot release."""

    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    phase: Literal["validation", "test"]
    experiment_id: str = Field(min_length=1)
    contract_path: str = Field(min_length=1)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_run_id: str = Field(min_length=1)
    training_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_path: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sequence: str = Field(min_length=1)
    frame_stride: int = Field(ge=1)
    candidate_floor: float = Field(ge=0, le=1)
    temporal_config: BallTemporalConfig
    maximum_center_error_px: float = Field(ge=0)
    minimum_full_frame_precision: float = Field(ge=0, le=1)
    minimum_full_frame_recall: float = Field(ge=0, le=1)
    status: Literal["passed", "failed"]
    reasons: tuple[str, ...] = ()
    full_frame_metrics: BallFullFrameTestMetrics
    dependency_versions: dict[str, str]
    hardware: str = Field(min_length=1)


def _training_evidence_identity(path: Path) -> tuple[str, str]:
    identity = BallTrainingEvidenceIdentity.model_validate_json(path.read_text())
    return identity.run_id, identity.best_checkpoint_sha256


def validate_ball_policy_lineage(
    *,
    contract_path: Path,
    training_evidence_path: Path,
    checkpoint_path: Path,
) -> BallPolicyLineage:
    """Bind a preregistered policy to unchanged detector artifacts."""

    for path in (contract_path, training_evidence_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f"policy input is missing: {path}")
    contract = BallPolicyExperimentContract.model_validate_json(
        contract_path.read_text()
    )
    actual_training_sha256 = sha256_file(training_evidence_path)
    if (
        actual_training_sha256
        != contract.model_lineage.training_evidence_sha256
    ):
        raise ValueError("training evidence hash differs from policy contract")
    actual_checkpoint_sha256 = sha256_file(checkpoint_path)
    if actual_checkpoint_sha256 != contract.model_lineage.checkpoint_sha256:
        raise ValueError("checkpoint hash differs from policy contract")
    training_run_id, training_checkpoint_sha256 = _training_evidence_identity(
        training_evidence_path
    )
    if training_run_id != contract.model_lineage.training_run_id:
        raise ValueError("training run id differs from policy contract")
    if training_checkpoint_sha256 != actual_checkpoint_sha256:
        raise ValueError("checkpoint hash differs from training evidence")
    policy = contract.frozen_temporal_policy
    if policy.candidate_floor > policy.continuation_threshold:
        raise ValueError("candidate floor exceeds continuation threshold")
    return BallPolicyLineage(
        experiment_id=contract.experiment_id,
        contract_path=str(contract_path),
        contract_sha256=sha256_file(contract_path),
        training_run_id=training_run_id,
        training_evidence_path=str(training_evidence_path),
        training_evidence_sha256=actual_training_sha256,
        checkpoint_path=str(checkpoint_path),
        checkpoint_sha256=actual_checkpoint_sha256,
        candidate_floor=policy.candidate_floor,
        temporal_config=policy.temporal_config(),
        validation_sequence=contract.validation_gate.sequence,
        test_sequence=contract.release_gate.sequence,
        validation_gate=contract.validation_gate,
        release_gate=contract.release_gate,
    )


def policy_source_frame_indices(
    frames_root: Path,
    *,
    frame_stride: int,
) -> tuple[int, ...]:
    """Return a deterministic stride over one complete local image sequence."""

    if frame_stride <= 0:
        raise ValueError("frame stride must be positive")
    frame_indices = tuple(
        sorted(
            int(path.stem)
            for path in frames_root.glob("*.jpg")
            if path.stem.isdigit()
        )
    )
    if not frame_indices:
        raise ValueError("policy sequence contains no JPEG frames")
    expected = tuple(range(frame_indices[0], frame_indices[-1] + 1))
    if frame_indices != expected:
        raise ValueError("policy sequence frame indices must be contiguous")
    return frame_indices[::frame_stride]


def evaluate_ball_policy_sequence(
    *,
    lineage: BallPolicyLineage,
    phase: Literal["validation", "test"],
    sequence: GameStateSequence,
    frames_root: Path,
    predictor: BallTilePredictor,
    tile_size: int,
) -> BallFullFrameTestMetrics:
    """Evaluate one frozen policy without selecting or changing parameters."""

    gate = (
        lineage.validation_gate
        if phase == "validation"
        else lineage.release_gate
    )
    if sequence.name != gate.sequence:
        raise ValueError("sequence differs from frozen policy gate")
    source_frame_indices = policy_source_frame_indices(
        frames_root,
        frame_stride=gate.frame_stride,
    )
    inference_started = perf_counter()
    candidates = infer_ball_source_frame_candidates(
        frames_root=frames_root,
        source_frame_indices=source_frame_indices,
        predictor=predictor,
        tile_size=tile_size,
        confidence_threshold=lineage.temporal_config.continuation_threshold,
    )
    predictions = track_ball_candidates(
        candidates,
        config=lineage.temporal_config,
    )
    end_to_end_ms_per_frame = (
        (perf_counter() - inference_started)
        * 1000
        / len(source_frame_indices)
    )
    truth = ball_truth_by_frame(
        sequence,
        frame_indices=tuple(index - 1 for index in source_frame_indices),
    )
    measured = evaluate_ball_threshold(
        predictions_by_frame=predictions,
        truth_by_frame=truth,
        threshold=0,
        maximum_center_error_px=gate.maximum_center_error_px,
    )
    return BallFullFrameTestMetrics(
        frame_count=len(source_frame_indices),
        ground_truth_ball_frames=sum(bool(boxes) for boxes in truth.values()),
        threshold=lineage.temporal_config.activation_threshold,
        true_positives=measured.true_positives,
        false_positives=measured.false_positives,
        false_negatives=measured.false_negatives,
        precision=measured.precision,
        recall=measured.recall,
        f1=measured.f1,
        end_to_end_ms_per_frame=end_to_end_ms_per_frame,
    )


def build_ball_policy_gate_evidence(
    *,
    run_id: str,
    phase: Literal["validation", "test"],
    lineage: BallPolicyLineage,
    sequence: str,
    metrics: BallFullFrameTestMetrics,
    dependency_versions: dict[str, str],
    hardware: str,
) -> BallPolicyGateEvidence:
    """Apply the preregistered gate without selecting any parameter."""

    gate = (
        lineage.validation_gate
        if phase == "validation"
        else lineage.release_gate
    )
    if sequence != gate.sequence:
        raise ValueError("sequence differs from frozen policy gate")
    if metrics.threshold != lineage.temporal_config.activation_threshold:
        raise ValueError("metric threshold differs from frozen policy")
    reasons: list[str] = []
    if metrics.precision < gate.minimum_full_frame_precision:
        reasons.append("full_frame_precision_below_threshold")
    if metrics.recall < gate.minimum_full_frame_recall:
        reasons.append("full_frame_recall_below_threshold")
    return BallPolicyGateEvidence(
        run_id=run_id,
        phase=phase,
        experiment_id=lineage.experiment_id,
        contract_path=lineage.contract_path,
        contract_sha256=lineage.contract_sha256,
        training_run_id=lineage.training_run_id,
        training_evidence_sha256=lineage.training_evidence_sha256,
        checkpoint_path=lineage.checkpoint_path,
        checkpoint_sha256=lineage.checkpoint_sha256,
        sequence=sequence,
        frame_stride=gate.frame_stride,
        candidate_floor=lineage.candidate_floor,
        temporal_config=lineage.temporal_config,
        maximum_center_error_px=gate.maximum_center_error_px,
        minimum_full_frame_precision=gate.minimum_full_frame_precision,
        minimum_full_frame_recall=gate.minimum_full_frame_recall,
        status="failed" if reasons else "passed",
        reasons=tuple(reasons),
        full_frame_metrics=metrics,
        dependency_versions=dependency_versions,
        hardware=hardware,
    )


def write_ball_policy_gate_evidence(
    evidence: BallPolicyGateEvidence,
    path: Path,
) -> None:
    """Persist policy evidence without overwriting an earlier gate result."""

    if path.exists():
        raise FileExistsError(f"policy evidence already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def authorize_ball_policy_test(
    *,
    contract_path: Path,
    training_evidence_path: Path,
    checkpoint_path: Path,
    qualification_evidence_path: Path,
    qualification_evidence_sha256: str,
) -> BallPolicyLineage:
    """Reject test access until unchanged qualification evidence passed."""

    lineage = validate_ball_policy_lineage(
        contract_path=contract_path,
        training_evidence_path=training_evidence_path,
        checkpoint_path=checkpoint_path,
    )
    actual_qualification_sha256 = sha256_file(qualification_evidence_path)
    if actual_qualification_sha256 != qualification_evidence_sha256:
        raise ValueError("qualification evidence hash differs from frozen value")
    evidence = BallPolicyGateEvidence.model_validate_json(
        qualification_evidence_path.read_text()
    )
    if evidence.phase != "validation":
        raise ValueError("qualification evidence is not a validation gate")
    if evidence.status != "passed" or evidence.reasons:
        raise ValueError("ball policy qualification did not pass")
    if evidence.experiment_id != lineage.experiment_id:
        raise ValueError("qualification experiment differs from policy contract")
    if evidence.contract_sha256 != lineage.contract_sha256:
        raise ValueError("qualification contract hash differs from current contract")
    if evidence.training_evidence_sha256 != lineage.training_evidence_sha256:
        raise ValueError("qualification training evidence hash differs")
    if evidence.checkpoint_sha256 != lineage.checkpoint_sha256:
        raise ValueError("qualification checkpoint hash differs")
    if evidence.sequence != lineage.validation_sequence:
        raise ValueError("qualification sequence differs from policy contract")
    if evidence.temporal_config != lineage.temporal_config:
        raise ValueError("qualification temporal policy differs")
    return lineage
