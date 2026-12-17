#!/usr/bin/env python3
"""Freeze v13 development after the immutable v12 every-fold gate failure."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierArchitecture,
    BallReacquisitionVerifierContract,
    BallReacquisitionVerifierTraining,
)

BASE_CONTRACT = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v12-development-contract.json"
)
PREDECESSOR_FAILURE = Path(
    "docs/benchmarks/ball-reacquisition-verifier-v12-failure-analysis.json"
)
PRETRAINED_WEIGHTS = Path(
    "artifacts/upstream/mobilenet_v3_small-047dcff4.pth"
)
PRETRAINED_WEIGHTS_SHA256 = (
    "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
)
PRETRAINED_WEIGHTS_URL = (
    "https://download.pytorch.org/models/"
    "mobilenet_v3_small-047dcff4.pth"
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(f"v13 contract already exists: {output_path}")

    base_path = _resolve(BASE_CONTRACT)
    failure_path = _resolve(PREDECESSOR_FAILURE)
    weights_path = _resolve(PRETRAINED_WEIGHTS)
    base = BallReacquisitionVerifierContract.model_validate_json(
        base_path.read_text()
    )
    failure = json.loads(failure_path.read_text())
    if (
        base.experiment_id != "ball-reacquisition-verifier-v12"
        or failure.get("experiment_id")
        != "ball-reacquisition-verifier-v12"
        or failure.get("status")
        != "failed_development_not_qualified"
        or failure.get("qualification_access_status")
        != "not_downloaded_not_inspected"
        or failure.get("test_access_status")
        != "not_downloaded_not_inspected"
    ):
        raise ValueError("v12 failure does not authorize v13 development")
    for sequence in (base.qualification_sequence, base.test_sequence):
        _assert_sealed(sequence)
    for source in base.sources:
        for path, expected in (
            (source.labels_path, source.labels_sha256),
            (source.candidate_cache_path, source.candidate_cache_sha256),
            (source.homographies_path, source.homographies_sha256),
        ):
            if sha256_file(_resolve(path)) != expected:
                raise ValueError(
                    f"v12 development source hash differs: {source.sequence}"
                )
    if (
        not weights_path.is_file()
        or sha256_file(weights_path) != PRETRAINED_WEIGHTS_SHA256
    ):
        raise ValueError("pretrained MobileNetV3 weights hash differs")

    architecture = BallReacquisitionVerifierArchitecture(
        visual_encoder="mobilenet_v3_small_dual_scale",
        image_normalization="imagenet",
        wide_minimum_context_px=128,
        wide_context_scale=12,
        pretrained_visual_weights=True,
        pretrained_visual_weights_path=str(PRETRAINED_WEIGHTS),
        pretrained_visual_weights_sha256=PRETRAINED_WEIGHTS_SHA256,
        pretrained_visual_weights_url=PRETRAINED_WEIGHTS_URL,
        fine_tuning_policy="pretrained_all_layers_trainable",
    )
    training = BallReacquisitionVerifierTraining(
        training_strategy=(
            "pretrained_full_finetune_balanced_binary_cross_entropy"
        ),
        batch_size=64,
        learning_rate=0.0003,
    )
    contract = BallReacquisitionVerifierContract(
        experiment_id="ball-reacquisition-verifier-v13",
        image_truth_policy=(
            "bbox_image_independent_of_pitch_validity_plus_or_minus_one_frame"
        ),
        image_truth_temporal_radius_frames=1,
        predecessor_failure_evidence_path=str(PREDECESSOR_FAILURE),
        predecessor_failure_evidence_sha256=sha256_file(failure_path),
        base_policy_contract_path=base.base_policy_contract_path,
        base_policy_contract_sha256=base.base_policy_contract_sha256,
        checkpoint_path=base.checkpoint_path,
        checkpoint_sha256=base.checkpoint_sha256,
        architecture=architecture,
        training=training,
        sources=base.sources,
        cross_validation_folds=base.cross_validation_folds,
        qualification_sequence=base.qualification_sequence,
        test_sequence=base.test_sequence,
        qualification_minimum_precision=(
            base.qualification_minimum_precision
        ),
        qualification_minimum_recall=base.qualification_minimum_recall,
        test_minimum_precision=base.test_minimum_precision,
        test_minimum_recall=base.test_minimum_recall,
        product_non_regression_required=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(contract.model_dump_json(indent=2) + "\n")
    print(contract.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
