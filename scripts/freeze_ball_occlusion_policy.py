#!/usr/bin/env python3
"""Freeze the causal ball-occlusion policy before held-out access."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_occlusion import (  # noqa: E402
    BallOcclusionConfig,
)
from control_room_vision.ball_occlusion_evaluation import (  # noqa: E402
    BallOcclusionGate,
)
from control_room_vision.ball_occlusion_policy import (  # noqa: E402
    BallOcclusionPolicyContract,
    BallOcclusionSequenceAllocation,
    assert_held_out_absent,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=REPOSITORY_ROOT,
    )
    parser.add_argument(
        "--development-contract",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--development-evidence",
        type=Path,
        required=True,
    )
    parser.add_argument("--v7-contract", type=Path, required=True)
    parser.add_argument("--v7-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--recovery-source",
        type=Path,
        default=(
            VISION_SOURCE
            / "control_room_vision"
            / "ball_occlusion.py"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _require_files(paths: tuple[Path, ...]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"ball occlusion freeze inputs are missing: {', '.join(missing)}"
        )


def _validate_development_evidence(path: Path) -> None:
    payload = TypeAdapter(dict[str, object]).validate_json(path.read_text())
    reports_value = payload.get("reports")
    if reports_value is not None:
        try:
            reports = TypeAdapter(list[dict[str, object]]).validate_python(
                reports_value
            )
        except ValidationError as error:
            raise ValueError("every development report must pass") from error
        if not reports or any(
            report.get("status") != "passed" for report in reports
        ):
            raise ValueError("every development report must pass")
    if payload.get("status") != "passed":
        raise ValueError("development evidence did not pass")


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.output.exists():
        raise FileExistsError(
            f"ball occlusion policy already exists: {arguments.output}"
        )
    inputs = (
        arguments.development_contract,
        arguments.development_evidence,
        arguments.v7_contract,
        arguments.v7_checkpoint,
        arguments.recovery_source,
    )
    _require_files(inputs)
    settings = TypeAdapter(dict[str, object]).validate_json(
        arguments.development_contract.read_text()
    )
    if (
        settings.get("experiment_id")
        != "ball-occlusion-v1-two-frame-causal"
    ):
        raise ValueError("unexpected ball occlusion experiment")
    allocation = BallOcclusionSequenceAllocation.model_validate(
        settings.get("allocation")
    )
    config = BallOcclusionConfig.model_validate(settings.get("config", {}))
    gate = BallOcclusionGate.model_validate(settings.get("gate", {}))
    assert_held_out_absent(arguments.repository_root, allocation)
    _validate_development_evidence(arguments.development_evidence)
    contract = BallOcclusionPolicyContract(
        experiment_id="ball-occlusion-v1-two-frame-causal",
        config=config,
        gate=gate,
        allocation=allocation,
        v7_contract_path=str(arguments.v7_contract.resolve()),
        v7_contract_sha256=sha256_file(arguments.v7_contract),
        v7_checkpoint_path=str(arguments.v7_checkpoint.resolve()),
        v7_checkpoint_sha256=sha256_file(arguments.v7_checkpoint),
        recovery_source_path=str(arguments.recovery_source.resolve()),
        recovery_source_sha256=sha256_file(arguments.recovery_source),
        development_evidence_path=str(
            arguments.development_evidence.resolve()
        ),
        development_evidence_sha256=sha256_file(
            arguments.development_evidence
        ),
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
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
                "experiment_id": contract.experiment_id,
                "output": str(arguments.output),
                "output_sha256": sha256_file(arguments.output),
                "qualification_sequence": (
                    contract.allocation.qualification_sequence
                ),
                "test_sequence": contract.allocation.test_sequence,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
