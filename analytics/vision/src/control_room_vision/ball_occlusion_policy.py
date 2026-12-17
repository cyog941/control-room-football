"""Frozen lineage and held-out authorization for ball-occlusion recovery."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from control_room_vision.assets import sha256_file
from control_room_vision.ball_occlusion import BallOcclusionConfig
from control_room_vision.ball_occlusion_evaluation import BallOcclusionGate


class BallOcclusionPolicyModel(BaseModel):
    """Immutable contract shared by policy and gate evidence."""

    model_config = ConfigDict(frozen=True)


class BallOcclusionSequenceAllocation(BallOcclusionPolicyModel):
    """Disjoint development, qualification, and test sequence identities."""

    development_sequences: tuple[str, ...] = Field(min_length=1)
    qualification_sequence: Literal["SNGS-097"]
    test_sequence: Literal["SNGS-098"]

    @model_validator(mode="after")
    def validate_disjoint_allocation(self) -> Self:
        development = set(self.development_sequences)
        all_sequences = (
            *self.development_sequences,
            self.qualification_sequence,
            self.test_sequence,
        )
        if (
            len(development) != len(self.development_sequences)
            or self.qualification_sequence in development
            or self.test_sequence in development
        ):
            raise ValueError("sequence allocation must be disjoint")
        if any(not item.strip() for item in all_sequences):
            raise ValueError("sequence allocation cannot contain blanks")
        return self


class BallOcclusionPolicyContract(BallOcclusionPolicyModel):
    """Hash-frozen recovery behavior and held-out sequence allocation."""

    schema_version: Literal["1.0"] = "1.0"
    experiment_id: Literal["ball-occlusion-v1-two-frame-causal"] = (
        "ball-occlusion-v1-two-frame-causal"
    )
    config: BallOcclusionConfig = Field(default_factory=BallOcclusionConfig)
    gate: BallOcclusionGate = Field(default_factory=BallOcclusionGate)
    allocation: BallOcclusionSequenceAllocation
    v7_contract_path: str = Field(min_length=1)
    v7_contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    v7_checkpoint_path: str = Field(min_length=1)
    v7_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    recovery_source_path: str = Field(min_length=1)
    recovery_source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    development_evidence_path: str = Field(min_length=1)
    development_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_frozen_gate(self) -> Self:
        if self.gate != BallOcclusionGate():
            raise ValueError("ball occlusion gate must remain frozen")
        return self


class BallOcclusionPolicyLineage(BallOcclusionPolicyModel):
    """Verified local files authorized by one frozen policy contract."""

    contract: BallOcclusionPolicyContract
    contract_path: str = Field(min_length=1)
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    qualification_sequence: str = Field(min_length=1)
    test_sequence: str = Field(min_length=1)


class BallOcclusionGateEvidence(BallOcclusionPolicyModel):
    """Hash-linked result authorizing the next held-out phase."""

    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    phase: Literal["validation", "test"]
    experiment_id: Literal["ball-occlusion-v1-two-frame-causal"]
    contract_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    development_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sequence: str = Field(min_length=1)
    status: Literal["passed", "failed", "insufficient_reference"]
    reasons: tuple[str, ...] = ()
    evaluation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_status_reasons(self) -> Self:
        if self.status == "passed" and self.reasons:
            raise ValueError("passing gate evidence cannot contain reasons")
        if self.status != "passed" and not self.reasons:
            raise ValueError("non-passing gate evidence requires reasons")
        return self


def _require_path(
    declared: str,
    supplied: Path,
    *,
    label: str,
) -> None:
    if Path(declared).resolve() != supplied.resolve():
        raise ValueError(f"{label} path differs from policy contract")
    if not supplied.is_file():
        raise FileNotFoundError(f"{label} is missing: {supplied}")


def _require_hash(
    path: Path,
    expected: str,
    *,
    label: str,
) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"{label} hash differs")


def validate_ball_occlusion_policy_lineage(
    *,
    contract_path: Path,
    v7_contract_path: Path,
    v7_checkpoint_path: Path,
    recovery_source_path: Path,
    development_evidence_path: Path,
) -> BallOcclusionPolicyLineage:
    """Bind recovery to unchanged source, model, and development evidence."""

    if not contract_path.is_file():
        raise FileNotFoundError(f"occlusion policy is missing: {contract_path}")
    contract = BallOcclusionPolicyContract.model_validate_json(
        contract_path.read_text()
    )
    inputs = (
        (
            contract.v7_contract_path,
            v7_contract_path,
            contract.v7_contract_sha256,
            "v7 contract",
        ),
        (
            contract.v7_checkpoint_path,
            v7_checkpoint_path,
            contract.v7_checkpoint_sha256,
            "v7 checkpoint",
        ),
        (
            contract.recovery_source_path,
            recovery_source_path,
            contract.recovery_source_sha256,
            "recovery source",
        ),
        (
            contract.development_evidence_path,
            development_evidence_path,
            contract.development_evidence_sha256,
            "development evidence",
        ),
    )
    for declared, supplied, expected_hash, label in inputs:
        _require_path(declared, supplied, label=label)
        _require_hash(supplied, expected_hash, label=label)
    try:
        development_payload = json.loads(
            development_evidence_path.read_text()
        )
    except json.JSONDecodeError as error:
        raise ValueError("development evidence is not valid JSON") from error
    if (
        not isinstance(development_payload, dict)
        or cast(dict[str, object], development_payload).get("status")
        != "passed"
    ):
        raise ValueError("development evidence did not pass")
    return BallOcclusionPolicyLineage(
        contract=contract,
        contract_path=str(contract_path),
        contract_sha256=sha256_file(contract_path),
        qualification_sequence=(
            contract.allocation.qualification_sequence
        ),
        test_sequence=contract.allocation.test_sequence,
    )


def assert_held_out_absent(
    repository_root: Path,
    allocation: BallOcclusionSequenceAllocation,
) -> None:
    """Prevent contract freeze after held-out data has become locally visible."""

    leaked: list[Path] = []
    for sequence in (
        allocation.qualification_sequence,
        allocation.test_sequence,
    ):
        candidates = (
            repository_root
            / "data/raw/soccernet/gamestate-2024"
            / sequence,
            repository_root
            / "data/raw/video/soccernet"
            / f"{sequence}.mp4",
        )
        leaked.extend(path for path in candidates if path.exists())
    if leaked:
        rendered = ", ".join(str(path) for path in leaked)
        raise ValueError(f"held-out sequence exists before freeze: {rendered}")


def authorize_ball_occlusion_qualification(
    *,
    contract_path: Path,
    v7_contract_path: Path,
    v7_checkpoint_path: Path,
    recovery_source_path: Path,
    development_evidence_path: Path,
) -> BallOcclusionPolicyLineage:
    """Authorize only the contract's qualification sequence."""

    return validate_ball_occlusion_policy_lineage(
        contract_path=contract_path,
        v7_contract_path=v7_contract_path,
        v7_checkpoint_path=v7_checkpoint_path,
        recovery_source_path=recovery_source_path,
        development_evidence_path=development_evidence_path,
    )


def authorize_ball_occlusion_test(
    *,
    contract_path: Path,
    v7_contract_path: Path,
    v7_checkpoint_path: Path,
    recovery_source_path: Path,
    development_evidence_path: Path,
    qualification_evidence_path: Path,
    qualification_evidence_sha256: str,
) -> BallOcclusionPolicyLineage:
    """Authorize test access only from unchanged passing qualification."""

    lineage = validate_ball_occlusion_policy_lineage(
        contract_path=contract_path,
        v7_contract_path=v7_contract_path,
        v7_checkpoint_path=v7_checkpoint_path,
        recovery_source_path=recovery_source_path,
        development_evidence_path=development_evidence_path,
    )
    if not qualification_evidence_path.is_file():
        raise FileNotFoundError(
            "qualification evidence is missing: "
            f"{qualification_evidence_path}"
        )
    if (
        sha256_file(qualification_evidence_path)
        != qualification_evidence_sha256
    ):
        raise ValueError("qualification evidence hash differs")
    evidence = BallOcclusionGateEvidence.model_validate_json(
        qualification_evidence_path.read_text()
    )
    if evidence.phase != "validation":
        raise ValueError("qualification evidence is not a validation result")
    if evidence.status != "passed":
        raise ValueError("qualification did not pass")
    if evidence.sequence != lineage.qualification_sequence:
        raise ValueError("qualification sequence differs")
    if evidence.experiment_id != lineage.contract.experiment_id:
        raise ValueError("qualification experiment differs")
    if evidence.contract_sha256 != lineage.contract_sha256:
        raise ValueError("qualification contract hash differs")
    if (
        evidence.development_evidence_sha256
        != lineage.contract.development_evidence_sha256
    ):
        raise ValueError("qualification development evidence hash differs")
    return lineage


def write_ball_occlusion_gate_evidence(
    evidence: BallOcclusionGateEvidence,
    path: Path,
) -> None:
    """Persist a gate result once without silently replacing history."""

    if path.exists():
        raise FileExistsError(f"gate evidence already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
