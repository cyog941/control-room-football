import json
from pathlib import Path
from typing import Literal

import pytest
from control_room_vision.assets import sha256_file
from control_room_vision.ball_evaluation import BallFullFrameTestMetrics
from control_room_vision.ball_policy import (
    BallPolicyGateEvidence,
    authorize_ball_policy_test,
    build_ball_policy_gate_evidence,
    policy_source_frame_indices,
    validate_ball_policy_lineage,
    write_ball_policy_gate_evidence,
)


def _write_policy_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    training_evidence = tmp_path / "training-evidence.json"
    training_evidence.write_text(
        json.dumps(
            {
                "run_id": "ball-v3",
                "best_checkpoint_sha256": sha256_file(checkpoint),
            }
        )
    )
    contract = tmp_path / "policy-contract.json"
    contract.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "experiment_id": "ball-v4-policy",
                "model_lineage": {
                    "training_run_id": "ball-v3",
                    "training_evidence_sha256": sha256_file(training_evidence),
                    "checkpoint_sha256": sha256_file(checkpoint),
                },
                "frozen_temporal_policy": {
                    "selection_mode": "causal_constant_velocity",
                    "activation_threshold": 0.25,
                    "candidate_floor": 0.001,
                    "continuation_threshold": 0.08,
                    "maximum_displacement_px_per_sample": 60,
                    "nominal_frame_step": 5,
                    "maximum_gap_samples": 0,
                    "continuity_weight": 1,
                    "use_velocity": True,
                },
                "validation_gate": {
                    "sequence": "SNGS-097",
                    "frame_stride": 5,
                    "maximum_center_error_px": 25,
                    "minimum_full_frame_precision": 0.8,
                    "minimum_full_frame_recall": 0.7,
                    "policy": "qualification_only_no_parameter_selection",
                    "required_before_test_access": "passed",
                },
                "release_gate": {
                    "sequence": "SNGS-098",
                    "frame_stride": 5,
                    "maximum_center_error_px": 25,
                    "minimum_full_frame_precision": 0.8,
                    "minimum_full_frame_recall": 0.7,
                    "policy": "one_shot_held_out_sequence",
                    "integration_requires_status": "passed",
                },
            }
        )
    )
    return contract, training_evidence, checkpoint


def _metrics(
    *,
    precision: float,
    recall: float,
) -> BallFullFrameTestMetrics:
    return BallFullFrameTestMetrics(
        frame_count=150,
        ground_truth_ball_frames=100,
        threshold=0.25,
        true_positives=80,
        false_positives=20,
        false_negatives=20,
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / (precision + recall),
        end_to_end_ms_per_frame=65,
    )


def _write_qualification(
    tmp_path: Path,
    *,
    status: Literal["passed", "failed"],
) -> Path:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    lineage = validate_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )
    evidence = build_ball_policy_gate_evidence(
        run_id="ball-v4-validation",
        phase="validation",
        lineage=lineage,
        sequence="SNGS-097",
        metrics=_metrics(
            precision=0.82 if status == "passed" else 0.79,
            recall=0.75,
        ),
        dependency_versions={"torch": "2.13.0"},
        hardware="Darwin arm64",
    )
    path = tmp_path / f"qualification-{status}.json"
    write_ball_policy_gate_evidence(evidence, path)
    return path


def test_policy_lineage_freezes_checkpoint_and_temporal_policy(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)

    lineage = validate_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )

    assert lineage.experiment_id == "ball-v4-policy"
    assert lineage.validation_sequence == "SNGS-097"
    assert lineage.test_sequence == "SNGS-098"
    assert lineage.temporal_config.activation_threshold == 0.25
    assert lineage.temporal_config.continuation_threshold == 0.08
    assert lineage.temporal_config.maximum_displacement_px_per_sample == 60


def test_policy_lineage_supports_confidence_gated_reacquisition(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    payload = json.loads(contract.read_text())
    payload["frozen_temporal_policy"]["selection_mode"] = (
        "causal_constant_velocity_with_confident_reacquisition"
    )
    payload["frozen_temporal_policy"]["reacquisition_threshold"] = 0.3
    contract.write_text(json.dumps(payload))

    lineage = validate_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )

    assert lineage.temporal_config.reacquisition_threshold == 0.3


def test_policy_lineage_rejects_changed_checkpoint(tmp_path: Path) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    checkpoint.write_bytes(b"changed")

    with pytest.raises(ValueError, match="checkpoint hash"):
        validate_ball_policy_lineage(
            contract_path=contract,
            training_evidence_path=training_evidence,
            checkpoint_path=checkpoint,
        )


def test_policy_gate_uses_frozen_precision_and_recall_requirements(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    lineage = validate_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )

    passed = build_ball_policy_gate_evidence(
        run_id="validation-pass",
        phase="validation",
        lineage=lineage,
        sequence="SNGS-097",
        metrics=_metrics(precision=0.8, recall=0.7),
        dependency_versions={},
        hardware="Darwin arm64",
    )
    failed = build_ball_policy_gate_evidence(
        run_id="validation-fail",
        phase="validation",
        lineage=lineage,
        sequence="SNGS-097",
        metrics=_metrics(precision=0.79, recall=0.69),
        dependency_versions={},
        hardware="Darwin arm64",
    )

    assert passed.status == "passed"
    assert passed.reasons == ()
    assert failed.status == "failed"
    assert failed.reasons == (
        "full_frame_precision_below_threshold",
        "full_frame_recall_below_threshold",
    )


def test_policy_gate_rejects_the_wrong_sequence(tmp_path: Path) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    lineage = validate_ball_policy_lineage(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
    )

    with pytest.raises(ValueError, match="sequence differs"):
        build_ball_policy_gate_evidence(
            run_id="wrong-sequence",
            phase="validation",
            lineage=lineage,
            sequence="SNGS-098",
            metrics=_metrics(precision=0.9, recall=0.9),
            dependency_versions={},
            hardware="Darwin arm64",
        )


def test_test_authorization_requires_unchanged_passing_qualification(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    qualification = _write_qualification(tmp_path, status="passed")

    authorization = authorize_ball_policy_test(
        contract_path=contract,
        training_evidence_path=training_evidence,
        checkpoint_path=checkpoint,
        qualification_evidence_path=qualification,
        qualification_evidence_sha256=sha256_file(qualification),
    )

    assert authorization.test_sequence == "SNGS-098"
    assert authorization.temporal_config.activation_threshold == 0.25


def test_test_authorization_rejects_failed_or_changed_qualification(
    tmp_path: Path,
) -> None:
    contract, training_evidence, checkpoint = _write_policy_inputs(tmp_path)
    failed = _write_qualification(tmp_path, status="failed")

    with pytest.raises(ValueError, match="did not pass"):
        authorize_ball_policy_test(
            contract_path=contract,
            training_evidence_path=training_evidence,
            checkpoint_path=checkpoint,
            qualification_evidence_path=failed,
            qualification_evidence_sha256=sha256_file(failed),
        )

    passing = _write_qualification(tmp_path, status="passed")
    with pytest.raises(ValueError, match="qualification evidence hash"):
        authorize_ball_policy_test(
            contract_path=contract,
            training_evidence_path=training_evidence,
            checkpoint_path=checkpoint,
            qualification_evidence_path=passing,
            qualification_evidence_sha256="0" * 64,
        )


def test_policy_evidence_round_trips_as_stable_json(tmp_path: Path) -> None:
    qualification = _write_qualification(tmp_path, status="passed")

    evidence = BallPolicyGateEvidence.model_validate_json(
        qualification.read_text()
    )

    assert evidence.phase == "validation"
    assert evidence.sequence == "SNGS-097"
    assert evidence.status == "passed"


def test_policy_source_frames_are_complete_and_deterministically_sampled(
    tmp_path: Path,
) -> None:
    frames = tmp_path / "img1"
    frames.mkdir()
    for frame_index in range(1, 11):
        (frames / f"{frame_index:06d}.jpg").touch()

    assert policy_source_frame_indices(frames, frame_stride=5) == (1, 6)

    (frames / "000005.jpg").unlink()
    with pytest.raises(ValueError, match="contiguous"):
        policy_source_frame_indices(frames, frame_stride=5)
