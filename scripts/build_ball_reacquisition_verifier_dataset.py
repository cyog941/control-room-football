#!/usr/bin/env python3
"""Build local v9 verifier examples from frozen development inputs."""

import argparse
import json
import sys
from pathlib import Path

import cv2

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_calibration import (  # noqa: E402
    ball_truth_by_frame,
)
from control_room_vision.ball_policy_selection import (  # noqa: E402
    read_ball_candidate_cache,
)
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BALL_REACQUISITION_FEATURE_NAMES,
    BallReacquisitionDevelopmentDatasetEvidence,
    BallReacquisitionManifestReference,
    build_ball_reacquisition_examples,
    build_ball_reacquisition_manifest,
    expand_ball_truth_temporally,
    write_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierContract,
)
from control_room_vision.ball_spatial_filter import (  # noqa: E402
    filter_ball_candidates_to_pitch,
)
from control_room_vision.gamestate import (  # noqa: E402
    parse_soccernet_ball_image_truth,
    parse_soccernet_gamestate,
)
from control_room_vision.homography_import import (  # noqa: E402
    read_ground_homographies,
)
from control_room_vision.spatial_ball_policy import (  # noqa: E402
    SpatialBallPolicyExperimentContract,
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _require_hash(path: Path, expected: str, *, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    if sha256_file(path) != expected:
        raise ValueError(f"{label} hash differs")


def _frame_dimensions(path: Path) -> tuple[int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read source frame: {path}")
    height, width = image.shape[:2]
    return int(width), int(height)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    manifest_dir = _resolve(arguments.manifest_dir)
    output_path = _resolve(arguments.output)
    if output_path.exists():
        raise FileExistsError(
            f"dataset evidence already exists: {output_path}"
        )

    contract_path = _resolve(arguments.contract)
    contract = BallReacquisitionVerifierContract.model_validate_json(
        contract_path.read_text()
    )
    contract_sha256 = sha256_file(contract_path)
    if (
        tuple(contract.architecture.scalar_feature_names)
        != BALL_REACQUISITION_FEATURE_NAMES
    ):
        raise ValueError("dataset feature order differs from frozen architecture")
    base_policy_path = _resolve(contract.base_policy_contract_path)
    _require_hash(
        base_policy_path,
        contract.base_policy_contract_sha256,
        label="base policy contract",
    )
    _require_hash(
        _resolve(contract.checkpoint_path),
        contract.checkpoint_sha256,
        label="detector checkpoint",
    )
    base_policy = SpatialBallPolicyExperimentContract.model_validate_json(
        base_policy_path.read_text()
    )
    temporal_config = base_policy.frozen_temporal_policy.temporal_config()
    spatial_policy = base_policy.spatial_filter_policy
    references: list[BallReacquisitionManifestReference] = []

    for source in contract.sources:
        labels_path = _resolve(source.labels_path)
        cache_path = _resolve(source.candidate_cache_path)
        homographies_path = _resolve(source.homographies_path)
        frames_root = _resolve(source.frames_root)
        _require_hash(labels_path, source.labels_sha256, label="labels")
        _require_hash(
            cache_path,
            source.candidate_cache_sha256,
            label="candidate cache",
        )
        _require_hash(
            homographies_path,
            source.homographies_sha256,
            label="homographies",
        )
        cache = read_ball_candidate_cache(cache_path)
        if cache.sequence != source.candidate_sequence:
            raise ValueError(
                f"candidate sequence differs for {source.sequence}"
            )
        if cache.checkpoint_sha256 != contract.checkpoint_sha256:
            raise ValueError(
                f"candidate checkpoint differs for {source.sequence}"
            )
        frame_indices = tuple(index - 1 for index in cache.source_frame_indices)
        if tuple(sorted(cache.candidates_by_frame)) != frame_indices:
            raise ValueError(
                f"candidate frames differ for {source.sequence}"
            )
        frame_width, frame_height = _frame_dimensions(
            frames_root / f"{source.first_source_frame:06d}.jpg"
        )
        if contract.image_truth_policy == (
            "pitch_valid_game_state_annotations"
        ):
            truth = ball_truth_by_frame(
                parse_soccernet_gamestate(labels_path),
                frame_indices=frame_indices,
            )
        else:
            radius = contract.image_truth_temporal_radius_frames
            truth_frame_indices = tuple(
                sorted(
                    {
                        neighbor
                        for frame_index in frame_indices
                        for neighbor in range(
                            max(0, frame_index - radius),
                            frame_index + radius + 1,
                        )
                    }
                )
            )
            image_truth = parse_soccernet_ball_image_truth(
                labels_path,
                frame_indices=truth_frame_indices,
            )
            truth = expand_ball_truth_temporally(
                image_truth,
                frame_indices=frame_indices,
                radius_frames=radius,
            )
        filtered = filter_ball_candidates_to_pitch(
            cache.candidates_by_frame,
            read_ground_homographies(homographies_path),
            pitch_margin_m=spatial_policy.pitch_margin_m,
            maximum_homography_age_frames=(
                spatial_policy.maximum_homography_age_frames
            ),
        )
        examples = build_ball_reacquisition_examples(
            sequence=source.sequence,
            candidates_by_frame=filtered,
            truth_by_frame=truth,
            temporal_config=temporal_config,
            frame_width=frame_width,
            frame_height=frame_height,
            candidate_confidence_floor=(
                contract.training.candidate_confidence_floor
            ),
            maximum_center_error_px=(
                contract.training.maximum_center_error_px
            ),
            minimum_context_px=contract.architecture.minimum_context_px,
            context_scale=contract.architecture.context_scale,
            wide_minimum_context_px=(
                contract.architecture.wide_minimum_context_px
            ),
            wide_context_scale=contract.architecture.wide_context_scale,
        )
        manifest = build_ball_reacquisition_manifest(
            experiment_id=contract.experiment_id,
            experiment_contract_sha256=contract_sha256,
            sequence=source.sequence,
            frames_root=source.frames_root,
            frame_width=frame_width,
            frame_height=frame_height,
            examples=examples,
        )
        manifest_path = manifest_dir / f"{source.sequence}.json.gz"
        write_ball_reacquisition_manifest(manifest, manifest_path)
        references.append(
            BallReacquisitionManifestReference(
                sequence=source.sequence,
                manifest_path=str(
                    manifest_path.relative_to(REPOSITORY_ROOT)
                ),
                manifest_sha256=sha256_file(manifest_path),
                example_count=manifest.example_count,
                positive_count=manifest.positive_count,
                reacquisition_event_count=(
                    manifest.reacquisition_event_count
                ),
                positive_reacquisition_event_count=(
                    manifest.positive_reacquisition_event_count
                ),
            )
        )
        print(
            f"built {source.sequence}: {manifest.example_count} examples, "
            f"{manifest.reacquisition_event_count} reacquisition events",
            flush=True,
        )

    evidence = BallReacquisitionDevelopmentDatasetEvidence(
        experiment_id=contract.experiment_id,
        contract_path=str(arguments.contract),
        contract_sha256=contract_sha256,
        source_count=len(references),
        example_count=sum(
            reference.example_count for reference in references
        ),
        positive_count=sum(
            reference.positive_count for reference in references
        ),
        reacquisition_event_count=sum(
            reference.reacquisition_event_count
            for reference in references
        ),
        positive_reacquisition_event_count=sum(
            reference.positive_reacquisition_event_count
            for reference in references
        ),
        sources=tuple(references),
    )
    payload = evidence.model_dump(mode="json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
