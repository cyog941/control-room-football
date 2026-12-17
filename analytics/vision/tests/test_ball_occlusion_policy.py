from pathlib import Path

import pytest
from control_room_vision.assets import sha256_file
from control_room_vision.ball_occlusion_policy import (
    BallOcclusionGateEvidence,
    BallOcclusionPolicyContract,
    BallOcclusionSequenceAllocation,
    assert_held_out_absent,
    authorize_ball_occlusion_qualification,
    authorize_ball_occlusion_test,
    validate_ball_occlusion_policy_lineage,
    write_ball_occlusion_gate_evidence,
)
from pydantic import ValidationError


def write_policy_inputs(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path, Path]:
    v7_contract = tmp_path / "v7-contract.json"
    v7_contract.write_text('{"experiment_id":"v7"}\n')
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    recovery_source = tmp_path / "ball_occlusion.py"
    recovery_source.write_text("def recover(): return None\n")
    development = tmp_path / "development.json"
    development.write_text('{"status":"passed","sources":13}\n')
    contract = tmp_path / "occlusion-policy.json"
    contract.write_text(
        BallOcclusionPolicyContract(
            experiment_id="ball-occlusion-v1-two-frame-causal",
            allocation=BallOcclusionSequenceAllocation(
                development_sequences=(
                    "SNGS-033",
                    "SNGS-085",
                    "SNGS-096",
                ),
                qualification_sequence="SNGS-097",
                test_sequence="SNGS-098",
            ),
            v7_contract_path=str(v7_contract),
            v7_contract_sha256=sha256_file(v7_contract),
            v7_checkpoint_path=str(checkpoint),
            v7_checkpoint_sha256=sha256_file(checkpoint),
            recovery_source_path=str(recovery_source),
            recovery_source_sha256=sha256_file(recovery_source),
            development_evidence_path=str(development),
            development_evidence_sha256=sha256_file(development),
        ).model_dump_json(indent=2)
        + "\n"
    )
    return (
        contract,
        v7_contract,
        checkpoint,
        recovery_source,
        development,
    )


def qualification_evidence(
    *,
    contract_sha256: str,
    development_sha256: str,
    status: str = "passed",
    phase: str = "validation",
    sequence: str = "SNGS-097",
) -> BallOcclusionGateEvidence:
    return BallOcclusionGateEvidence.model_validate(
        {
            "run_id": "ball-occlusion-v1-qualification",
            "phase": phase,
            "experiment_id": "ball-occlusion-v1-two-frame-causal",
            "contract_sha256": contract_sha256,
            "development_evidence_sha256": development_sha256,
            "sequence": sequence,
            "status": status,
            "reasons": [] if status == "passed" else ["failed_gate"],
            "evaluation_sha256": "e" * 64,
        }
    )


def test_sequence_allocation_rejects_overlap_between_phases() -> None:
    with pytest.raises(ValidationError, match="sequence allocation"):
        BallOcclusionSequenceAllocation(
            development_sequences=("SNGS-033", "SNGS-097"),
            qualification_sequence="SNGS-097",
            test_sequence="SNGS-098",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("qualification_sequence", "SNGS-096"),
        ("test_sequence", "SNGS-099"),
    ],
)
def test_sequence_allocation_rejects_changed_held_out_sequences(
    field: str,
    value: str,
) -> None:
    payload = {
        "development_sequences": ("SNGS-033",),
        "qualification_sequence": "SNGS-097",
        "test_sequence": "SNGS-098",
        field: value,
    }

    with pytest.raises(ValidationError, match=field):
        BallOcclusionSequenceAllocation.model_validate(payload)


def test_policy_contract_rejects_changed_gate() -> None:
    with pytest.raises(ValidationError, match="gate must remain frozen"):
        BallOcclusionPolicyContract(
            allocation=BallOcclusionSequenceAllocation(
                development_sequences=("SNGS-033",),
                qualification_sequence="SNGS-097",
                test_sequence="SNGS-098",
            ),
            gate={"minimum_forecast_precision": 0.79},
            v7_contract_path="v7.json",
            v7_contract_sha256="a" * 64,
            v7_checkpoint_path="best.pt",
            v7_checkpoint_sha256="b" * 64,
            recovery_source_path="ball_occlusion.py",
            recovery_source_sha256="c" * 64,
            development_evidence_path="development.json",
            development_evidence_sha256="d" * 64,
        )


def test_policy_lineage_binds_every_external_input_hash(
    tmp_path: Path,
) -> None:
    contract, v7_contract, checkpoint, recovery_source, development = (
        write_policy_inputs(tmp_path)
    )

    lineage = validate_ball_occlusion_policy_lineage(
        contract_path=contract,
        v7_contract_path=v7_contract,
        v7_checkpoint_path=checkpoint,
        recovery_source_path=recovery_source,
        development_evidence_path=development,
    )

    assert lineage.contract.config.maximum_age_frames == 2
    assert lineage.contract.config.maximum_speed_mps == 45
    assert lineage.contract.config.reliability_decay == 0.65
    assert lineage.contract.gate.minimum_forecast_precision == 0.8
    assert lineage.qualification_sequence == "SNGS-097"
    assert lineage.test_sequence == "SNGS-098"


@pytest.mark.parametrize(
    ("input_index", "message"),
    [
        (1, "v7 contract hash differs"),
        (2, "v7 checkpoint hash differs"),
        (3, "recovery source hash differs"),
        (4, "development evidence hash differs"),
    ],
)
def test_policy_lineage_rejects_changed_inputs(
    tmp_path: Path,
    input_index: int,
    message: str,
) -> None:
    paths = list(write_policy_inputs(tmp_path))
    paths[input_index].write_bytes(paths[input_index].read_bytes() + b"changed")

    with pytest.raises(ValueError, match=message):
        validate_ball_occlusion_policy_lineage(
            contract_path=paths[0],
            v7_contract_path=paths[1],
            v7_checkpoint_path=paths[2],
            recovery_source_path=paths[3],
            development_evidence_path=paths[4],
        )


def test_freeze_guard_requires_both_held_out_sequences_absent(
    tmp_path: Path,
) -> None:
    allocation = BallOcclusionSequenceAllocation(
        development_sequences=("SNGS-033",),
        qualification_sequence="SNGS-097",
        test_sequence="SNGS-098",
    )

    assert_held_out_absent(tmp_path, allocation)

    leaked = (
        tmp_path
        / "data/raw/soccernet/gamestate-2024/SNGS-097"
        / "Labels-GameState.json"
    )
    leaked.parent.mkdir(parents=True)
    leaked.write_text("{}")
    with pytest.raises(ValueError, match="held-out sequence exists"):
        assert_held_out_absent(tmp_path, allocation)


def test_qualification_authorization_names_only_the_frozen_sequence(
    tmp_path: Path,
) -> None:
    contract, v7_contract, checkpoint, recovery_source, development = (
        write_policy_inputs(tmp_path)
    )

    authorization = authorize_ball_occlusion_qualification(
        contract_path=contract,
        v7_contract_path=v7_contract,
        v7_checkpoint_path=checkpoint,
        recovery_source_path=recovery_source,
        development_evidence_path=development,
    )

    assert authorization.qualification_sequence == "SNGS-097"


def test_test_authorization_requires_unchanged_passing_qualification(
    tmp_path: Path,
) -> None:
    contract, v7_contract, checkpoint, recovery_source, development = (
        write_policy_inputs(tmp_path)
    )
    evidence_path = tmp_path / "qualification.json"
    evidence = qualification_evidence(
        contract_sha256=sha256_file(contract),
        development_sha256=sha256_file(development),
    )
    write_ball_occlusion_gate_evidence(evidence, evidence_path)

    authorization = authorize_ball_occlusion_test(
        contract_path=contract,
        v7_contract_path=v7_contract,
        v7_checkpoint_path=checkpoint,
        recovery_source_path=recovery_source,
        development_evidence_path=development,
        qualification_evidence_path=evidence_path,
        qualification_evidence_sha256=sha256_file(evidence_path),
    )

    assert authorization.test_sequence == "SNGS-098"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"status": "failed"}, "qualification did not pass"),
        ({"phase": "test"}, "not a validation result"),
        ({"sequence": "SNGS-098"}, "qualification sequence differs"),
    ],
)
def test_test_authorization_rejects_invalid_qualification(
    tmp_path: Path,
    changes: dict[str, str],
    message: str,
) -> None:
    contract, v7_contract, checkpoint, recovery_source, development = (
        write_policy_inputs(tmp_path)
    )
    evidence_path = tmp_path / "qualification.json"
    evidence = qualification_evidence(
        contract_sha256=sha256_file(contract),
        development_sha256=sha256_file(development),
        **changes,
    )
    write_ball_occlusion_gate_evidence(evidence, evidence_path)

    with pytest.raises(ValueError, match=message):
        authorize_ball_occlusion_test(
            contract_path=contract,
            v7_contract_path=v7_contract,
            v7_checkpoint_path=checkpoint,
            recovery_source_path=recovery_source,
            development_evidence_path=development,
            qualification_evidence_path=evidence_path,
            qualification_evidence_sha256=sha256_file(evidence_path),
        )


def test_test_authorization_rejects_changed_qualification_hash(
    tmp_path: Path,
) -> None:
    contract, v7_contract, checkpoint, recovery_source, development = (
        write_policy_inputs(tmp_path)
    )
    evidence_path = tmp_path / "qualification.json"
    evidence = qualification_evidence(
        contract_sha256=sha256_file(contract),
        development_sha256=sha256_file(development),
    )
    write_ball_occlusion_gate_evidence(evidence, evidence_path)

    with pytest.raises(ValueError, match="qualification evidence hash"):
        authorize_ball_occlusion_test(
            contract_path=contract,
            v7_contract_path=v7_contract,
            v7_checkpoint_path=checkpoint,
            recovery_source_path=recovery_source,
            development_evidence_path=development,
            qualification_evidence_path=evidence_path,
            qualification_evidence_sha256="0" * 64,
        )


def test_gate_evidence_writer_refuses_to_overwrite(
    tmp_path: Path,
) -> None:
    path = tmp_path / "qualification.json"
    evidence = qualification_evidence(
        contract_sha256="c" * 64,
        development_sha256="d" * 64,
    )

    write_ball_occlusion_gate_evidence(evidence, path)

    with pytest.raises(FileExistsError, match="already exists"):
        write_ball_occlusion_gate_evidence(evidence, path)
    restored = BallOcclusionGateEvidence.model_validate_json(path.read_text())
    assert restored == evidence
