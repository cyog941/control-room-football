#!/usr/bin/env python3
"""Benchmark real player and ball detections on frozen MUVY-labelled frames."""

import argparse
import json
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.annotations import (  # noqa: E402
    normalize_predictions_for_muvy,
    parse_muvy_detections,
)
from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.backends.roboflow_sports import (  # noqa: E402
    RoboflowSportsBackend,
)
from control_room_vision.contracts import ImageDetection  # noqa: E402
from control_room_vision.evaluation import evaluate_detections  # noqa: E402
from control_room_vision.runtime import select_torch_device  # noqa: E402
from control_room_vision.validation import dependency_versions, hardware_summary  # noqa: E402
from control_room_vision.video import iter_frames  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--player-model", type=Path, required=True)
    parser.add_argument("--pitch-model", type=Path, required=True)
    parser.add_argument("--ball-model", type=Path, required=True)
    parser.add_argument("--first-frame", type=int, default=570)
    parser.add_argument("--last-frame", type=int, default=581)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.first_frame < 0 or arguments.last_frame < arguments.first_frame:
        parser.error("invalid frame range")

    selected_frames = set(range(arguments.first_frame, arguments.last_frame + 1))
    all_annotations = parse_muvy_detections(arguments.annotations)
    annotations = [
        annotation
        for annotation in all_annotations
        if annotation.frame_index in selected_frames
    ]
    if {annotation.frame_index for annotation in annotations} != selected_frames:
        parser.error("every selected frame must have at least one ground-truth annotation")

    selected_device = select_torch_device(arguments.device)
    backend = RoboflowSportsBackend(
        player_model_path=arguments.player_model,
        pitch_model_path=arguments.pitch_model,
        ball_model_path=arguments.ball_model,
        device=selected_device,
    )
    predictions: dict[int, tuple[ImageDetection, ...]] = {}
    started = time.perf_counter()
    for frame in iter_frames(arguments.video):
        if frame.index > arguments.last_frame:
            break
        if frame.index in selected_frames:
            predictions[frame.index] = normalize_predictions_for_muvy(
                backend.infer(frame).detections
            )
    elapsed = time.perf_counter() - started
    evaluation = evaluate_detections(annotations, predictions, iou_threshold=0.5)
    payload = {
        "schema_version": "1.0",
        "dataset": "MUVY v1.0",
        "dataset_doi": "10.5281/zenodo.13883315",
        "licence": "CC-BY-4.0",
        "video_sha256": sha256_file(arguments.video),
        "annotations_sha256": sha256_file(arguments.annotations),
        "model_sha256": {
            "players": sha256_file(arguments.player_model),
            "pitch": sha256_file(arguments.pitch_model),
            "ball": sha256_file(arguments.ball_model),
        },
        "requested_device": arguments.device,
        "selected_device": selected_device,
        "hardware": hardware_summary(),
        "dependency_versions": dependency_versions(),
        "selected_frames": sorted(selected_frames),
        "elapsed_s": elapsed,
        "inference_fps": len(selected_frames) / elapsed,
        "metrics": evaluation.model_dump(mode="json"),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
