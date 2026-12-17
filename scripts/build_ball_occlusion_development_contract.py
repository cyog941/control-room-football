#!/usr/bin/env python3
"""Freeze every development source before ball-occlusion batch scoring."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_occlusion_development import (  # noqa: E402
    BallOcclusionDevelopmentContract,
    BallOcclusionDevelopmentSource,
)
from control_room_vision.ball_occlusion_policy import (  # noqa: E402
    BallOcclusionSequenceAllocation,
    assert_held_out_absent,
)
from control_room_vision.ball_policy_selection import (  # noqa: E402
    read_ball_candidate_cache,
)
from control_room_vision.cuts import is_camera_cut  # noqa: E402

DEVELOPMENT_SEQUENCES = (
    "SNGS-033",
    "SNGS-085",
    "SNGS-086",
    "SNGS-087",
    "SNGS-088",
    "SNGS-089",
    "SNGS-090",
    "SNGS-091",
    "SNGS-092",
    "SNGS-093",
    "SNGS-094",
    "SNGS-095",
    "SNGS-096",
)

HOMOGRAPHY_PATHS = {
    "SNGS-033": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "policy-development/homographies/"
        "SNGS-033-professional-replay.json"
    ),
    "SNGS-085": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "policy-development/homographies/SNGS-085.json"
    ),
    "SNGS-086": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "policy-development/homographies/SNGS-086.json"
    ),
    "SNGS-087": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "policy-development/homographies/SNGS-087.json"
    ),
    "SNGS-088": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v3/"
        "v5-qualification/SNGS-088-homographies.json"
    ),
    "SNGS-089": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v3/"
        "v6-qualification/SNGS-089-homographies.json"
    ),
    "SNGS-090": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v3/"
        "v6-test/SNGS-090-homographies.json"
    ),
    "SNGS-091": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "policy-development/homographies/SNGS-091.json"
    ),
    "SNGS-092": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "qualification/SNGS-092-homographies.json"
    ),
    "SNGS-093": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "test/SNGS-093-homographies.json"
    ),
    "SNGS-094": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "policy-development/homographies/SNGS-094.json"
    ),
    "SNGS-095": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "policy-development/homographies/SNGS-095.json"
    ),
    "SNGS-096": (
        "artifacts/ball-training/yolo26n-p2-match-separated-v7/"
        "policy-development/homographies/SNGS-096.json"
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v7-contract",
        type=Path,
        default=Path(
            "docs/benchmarks/"
            "ball-detector-v7-spatial-policy-contract.json"
        ),
    )
    parser.add_argument(
        "--v7-checkpoint",
        type=Path,
        default=Path(
            "artifacts/ball-training/"
            "yolo26n-p2-match-separated-v7/weights/best.pt"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _camera_cuts(
    frames_root: Path,
    source_frame_indices: tuple[int, ...],
) -> tuple[int, ...]:
    previous: NDArray[np.uint8] | None = None
    cuts: list[int] = []
    for source_index in source_frame_indices:
        path = frames_root / f"{source_index:06d}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"could not read source frame: {path}")
        current = np.asarray(image, dtype=np.uint8)
        if previous is not None and is_camera_cut(previous, current):
            cuts.append(source_index - 1)
        previous = current
    return tuple(cuts)


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.output.exists():
        raise FileExistsError(
            f"development contract already exists: {arguments.output}"
        )
    if not arguments.v7_contract.is_file():
        raise FileNotFoundError(arguments.v7_contract)
    if not arguments.v7_checkpoint.is_file():
        raise FileNotFoundError(arguments.v7_checkpoint)
    allocation = BallOcclusionSequenceAllocation(
        development_sequences=DEVELOPMENT_SEQUENCES,
        qualification_sequence="SNGS-097",
        test_sequence="SNGS-098",
    )
    assert_held_out_absent(REPOSITORY_ROOT, allocation)
    sources: list[BallOcclusionDevelopmentSource] = []
    for sequence in DEVELOPMENT_SEQUENCES:
        labels = Path(
            f"data/raw/soccernet/gamestate-2024/{sequence}/"
            "Labels-GameState.json"
        )
        frames_root = Path(
            f"data/raw/soccernet/gamestate-2024/{sequence}/img1"
        )
        video = Path(f"data/raw/video/soccernet/{sequence}.mp4")
        candidate_name = (
            "SNGS-033-professional-replay"
            if sequence == "SNGS-033"
            else sequence
        )
        cache = Path(
            "artifacts/ball-training/"
            "yolo26n-p2-match-separated-v7/"
            f"policy-development/candidates/{candidate_name}.json.gz"
        )
        homographies = Path(HOMOGRAPHY_PATHS[sequence])
        required_files = (labels, video, cache, homographies)
        missing = [str(path) for path in required_files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"development inputs are missing: {', '.join(missing)}"
            )
        candidate_cache = read_ball_candidate_cache(cache)
        first_frame = (
            frames_root
            / f"{candidate_cache.source_frame_indices[0]:06d}.jpg"
        )
        image = cv2.imread(str(first_frame))
        if image is None:
            raise FileNotFoundError(first_frame)
        height, width = image.shape[:2]
        sources.append(
            BallOcclusionDevelopmentSource(
                sequence=sequence,
                candidate_sequence=candidate_name,
                labels_path=str(labels),
                labels_sha256=sha256_file(labels),
                video_path=str(video),
                video_sha256=sha256_file(video),
                candidate_cache_path=str(cache),
                candidate_cache_sha256=sha256_file(cache),
                homographies_path=str(homographies),
                homographies_sha256=sha256_file(homographies),
                source_width=width,
                source_height=height,
                fps=25,
                team_zero_label="right",
                team_zero_direction=1,
                camera_cut_frames=_camera_cuts(
                    frames_root,
                    candidate_cache.source_frame_indices,
                ),
            )
        )
    contract = BallOcclusionDevelopmentContract(
        allocation=allocation,
        v7_contract_path=str(arguments.v7_contract),
        v7_contract_sha256=sha256_file(arguments.v7_contract),
        v7_checkpoint_path=str(arguments.v7_checkpoint),
        v7_checkpoint_sha256=sha256_file(arguments.v7_checkpoint),
        sources=tuple(sources),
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
                "source_count": len(contract.sources),
                "camera_cut_count": sum(
                    len(source.camera_cut_frames)
                    for source in contract.sources
                ),
                "output": str(arguments.output),
                "output_sha256": sha256_file(arguments.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
