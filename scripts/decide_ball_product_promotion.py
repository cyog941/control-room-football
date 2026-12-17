#!/usr/bin/env python3
"""Apply the product-window non-regression gate to a validated ball policy."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_product_promotion import (  # noqa: E402
    assess_ball_product_promotion,
)
from control_room_vision.gamestate import (  # noqa: E402
    BallDetectionBenchmark,
)
from control_room_vision.spatial_model_evaluation import (  # noqa: E402
    SpatialModelEvaluation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-release-evidence", type=Path, required=True)
    parser.add_argument("--baseline-ball", type=Path, required=True)
    parser.add_argument("--candidate-ball", type=Path, required=True)
    parser.add_argument("--baseline-spatial", type=Path, required=True)
    parser.add_argument("--candidate-spatial", type=Path, required=True)
    parser.add_argument("--sealed-test-evidence", type=Path, required=True)
    parser.add_argument("--release-candidate-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.output.exists():
        raise FileExistsError(
            f"product promotion decision already exists: {arguments.output}"
        )
    inputs = {
        "baseline_release_evidence": arguments.baseline_release_evidence,
        "baseline_ball": arguments.baseline_ball,
        "candidate_ball": arguments.candidate_ball,
        "baseline_spatial": arguments.baseline_spatial,
        "candidate_spatial": arguments.candidate_spatial,
        "sealed_test_evidence": arguments.sealed_test_evidence,
        "release_candidate_evidence": arguments.release_candidate_evidence,
    }
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"product promotion inputs are missing: {', '.join(missing)}"
        )
    sealed_test = json.loads(arguments.sealed_test_evidence.read_text())
    if sealed_test.get("status") != "passed":
        raise ValueError("sealed test evidence did not pass")
    release_candidate = json.loads(
        arguments.release_candidate_evidence.read_text()
    )
    if release_candidate.get("status") != "released":
        raise ValueError("release candidate evidence is not complete")
    decision = assess_ball_product_promotion(
        baseline_ball=BallDetectionBenchmark.model_validate_json(
            arguments.baseline_ball.read_text()
        ),
        candidate_ball=BallDetectionBenchmark.model_validate_json(
            arguments.candidate_ball.read_text()
        ),
        baseline_spatial=SpatialModelEvaluation.model_validate_json(
            arguments.baseline_spatial.read_text()
        ),
        candidate_spatial=SpatialModelEvaluation.model_validate_json(
            arguments.candidate_spatial.read_text()
        ),
    )
    payload = {
        "schema_version": "1.0",
        "status": decision.status,
        "candidate_policy": release_candidate.get("experiment_id"),
        "candidate_test_status": sealed_test.get("status"),
        "candidate_test_run_id": sealed_test.get("run_id"),
        "default_policy": "yolo26n-p2-match-separated-v7-spatial-full-rate-policy",
        "decision": decision.model_dump(mode="json"),
        "inputs": {
            name: {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for name, path in inputs.items()
        },
        "integration": (
            "Keep the existing Coach View v7 artifacts when any product "
            "non-regression reason is present."
        ),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
