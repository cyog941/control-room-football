#!/usr/bin/env python3
"""Freeze the v9 owned visual-verifier development contract."""

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_occlusion_development import (  # noqa: E402
    BallOcclusionDevelopmentContract,
)
from control_room_vision.ball_policy_selection import (  # noqa: E402
    read_ball_candidate_cache,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierContract,
    BallReacquisitionVerifierSource,
)

BASE_POLICY = Path(
    "docs/benchmarks/ball-detector-v7-spatial-policy-contract.json"
)
CHECKPOINT = Path(
    "artifacts/ball-training/yolo26n-p2-match-separated-v7/weights/best.pt"
)
SOURCE_CONTRACT = Path(
    "docs/benchmarks/ball-occlusion-v1-development-contract.json"
)
ADDITIONAL_SOURCES = {
    "SNGS-079": {
        "candidate_cache_path": (
            "artifacts/ball-training/ball-reacquisition-verifier-v9/"
            "development/candidates/SNGS-079.json.gz"
        ),
        "homographies_path": (
            "artifacts/ball-training/yolo26n-p2-match-separated-v8/"
            "qualification/SNGS-079-homographies.json"
        ),
    },
    "SNGS-084": {
        "candidate_cache_path": (
            "artifacts/ball-training/ball-reacquisition-verifier-v9/"
            "development/candidates/SNGS-084.json.gz"
        ),
        "homographies_path": (
            "artifacts/ball-training/yolo26n-p2-match-separated-v8/"
            "test/SNGS-084-homographies.json"
        ),
    },
}
FOLDS = (
    ("SNGS-033", "SNGS-085", "SNGS-079"),
    ("SNGS-086", "SNGS-087", "SNGS-084"),
    ("SNGS-088", "SNGS-089", "SNGS-090"),
    ("SNGS-091", "SNGS-092", "SNGS-093"),
    ("SNGS-094", "SNGS-095", "SNGS-096"),
)


def _resolve(path: Path | str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _source(
    *,
    sequence: str,
    candidate_sequence: str,
    labels_path: str,
    candidate_cache_path: str,
    homographies_path: str,
) -> BallReacquisitionVerifierSource:
    labels = _resolve(labels_path)
    cache_path = _resolve(candidate_cache_path)
    homographies = _resolve(homographies_path)
    frames_root = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "soccernet"
        / "gamestate-2024"
        / sequence
        / "img1"
    )
    for path in (labels, cache_path, homographies):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not frames_root.is_dir():
        raise FileNotFoundError(frames_root)
    cache = read_ball_candidate_cache(cache_path)
    if cache.sequence != candidate_sequence:
        raise ValueError(f"candidate sequence differs for {sequence}")
    if cache.checkpoint_sha256 != sha256_file(_resolve(CHECKPOINT)):
        raise ValueError(f"candidate checkpoint differs for {sequence}")
    first_source_frame = cache.source_frame_indices[0]
    expected = tuple(
        range(
            first_source_frame,
            first_source_frame + len(cache.source_frame_indices),
        )
    )
    if cache.source_frame_indices != expected:
        raise ValueError(f"source frame indices are not contiguous for {sequence}")
    missing_frames = [
        index
        for index in cache.source_frame_indices
        if not (frames_root / f"{index:06d}.jpg").is_file()
    ]
    if missing_frames:
        raise FileNotFoundError(
            f"source frames are missing for {sequence}: {missing_frames[0]}"
        )
    return BallReacquisitionVerifierSource(
        sequence=sequence,
        candidate_sequence=candidate_sequence,
        labels_path=str(labels.relative_to(REPOSITORY_ROOT)),
        labels_sha256=sha256_file(labels),
        frames_root=str(frames_root.relative_to(REPOSITORY_ROOT)),
        first_source_frame=first_source_frame,
        frame_count=len(cache.source_frame_indices),
        candidate_cache_path=str(cache_path.relative_to(REPOSITORY_ROOT)),
        candidate_cache_sha256=sha256_file(cache_path),
        homographies_path=str(homographies.relative_to(REPOSITORY_ROOT)),
        homographies_sha256=sha256_file(homographies),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experiment-id",
        choices=(
            "ball-reacquisition-verifier-v9",
            "ball-reacquisition-verifier-v10",
        ),
        default="ball-reacquisition-verifier-v9",
    )
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(
            f"verifier contract already exists: {arguments.output}"
        )
    for held_out in ("SNGS-080", "SNGS-083"):
        labels_root = (
            REPOSITORY_ROOT
            / "data"
            / "raw"
            / "soccernet"
            / "gamestate-2024"
            / held_out
        )
        video = (
            REPOSITORY_ROOT
            / "data"
            / "raw"
            / "video"
            / "soccernet"
            / f"{held_out}.mp4"
        )
        if labels_root.exists() or video.exists():
            raise ValueError(f"held-out sequence is already local: {held_out}")

    source_contract = BallOcclusionDevelopmentContract.model_validate_json(
        _resolve(SOURCE_CONTRACT).read_text()
    )
    sources = [
        _source(
            sequence=source.sequence,
            candidate_sequence=source.candidate_sequence,
            labels_path=source.labels_path,
            candidate_cache_path=source.candidate_cache_path,
            homographies_path=source.homographies_path,
        )
        for source in source_contract.sources
    ]
    for sequence, paths in ADDITIONAL_SOURCES.items():
        sources.append(
            _source(
                sequence=sequence,
                candidate_sequence=sequence,
                labels_path=(
                    f"data/raw/soccernet/gamestate-2024/{sequence}/"
                    "Labels-GameState.json"
                ),
                candidate_cache_path=paths["candidate_cache_path"],
                homographies_path=paths["homographies_path"],
            )
        )
    by_sequence = {source.sequence: source for source in sources}
    ordered = tuple(
        by_sequence[sequence]
        for fold in FOLDS
        for sequence in fold
    )
    contract = BallReacquisitionVerifierContract(
        experiment_id=arguments.experiment_id,
        image_truth_policy=(
            "bbox_image_independent_of_pitch_validity"
            if arguments.experiment_id
            == "ball-reacquisition-verifier-v10"
            else "pitch_valid_game_state_annotations"
        ),
        base_policy_contract_path=str(BASE_POLICY),
        base_policy_contract_sha256=sha256_file(_resolve(BASE_POLICY)),
        checkpoint_path=str(CHECKPOINT),
        checkpoint_sha256=sha256_file(_resolve(CHECKPOINT)),
        sources=ordered,
        cross_validation_folds=FOLDS,
        qualification_sequence="SNGS-080",
        test_sequence="SNGS-083",
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(contract.model_dump_json(indent=2) + "\n")
    print(contract.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
