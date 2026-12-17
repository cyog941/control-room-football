"""Export neutral ground homographies from an external PnLCalib checkout.

This research adapter keeps GPL-licensed PnLCalib outside Control Room. It
imports a user-supplied checkout only at runtime and writes the provider-neutral
artifact consumed by the vision pipeline.
"""

# pyright: reportAttributeAccessIssue=false, reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.homography_import import (  # noqa: E402
    sampled_frame_indices,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights-kp", type=Path, required=True)
    parser.add_argument("--weights-line", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--max-frames", type=int, required=True)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--kp-threshold", type=float, default=0.3434)
    parser.add_argument("--line-threshold", type=float, default=0.7867)
    parser.add_argument("--max-reprojection-error", type=float, default=50)
    parser.add_argument("--pnl-refine", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.start_frame < 0:
        raise ValueError("start frame cannot be negative")
    if arguments.max_frames <= 0:
        raise ValueError("max frames must be positive")
    if arguments.frame_stride <= 0:
        raise ValueError("frame stride must be positive")
    if arguments.max_reprojection_error <= 0:
        raise ValueError("maximum reprojection error must be positive")
    checkout = arguments.checkout.resolve()
    if not (checkout / "inference.py").exists():
        raise FileNotFoundError("PnLCalib checkout is missing inference.py")
    for path in (
        arguments.video,
        arguments.weights_kp,
        arguments.weights_line,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    sys.path.insert(0, str(checkout))
    import torch
    import torchvision.transforms as transforms
    import yaml

    inference_module = importlib.import_module("inference")
    keypoint_module = importlib.import_module("model.cls_hrnet")
    line_module = importlib.import_module("model.cls_hrnet_l")
    calibration_module = importlib.import_module("utils.utils_calib")

    device = torch.device(arguments.device)
    keypoint_config = yaml.safe_load(
        (checkout / "config/hrnetv2_w48.yaml").read_text()
    )
    line_config = yaml.safe_load(
        (checkout / "config/hrnetv2_w48_l.yaml").read_text()
    )
    keypoint_model = keypoint_module.get_cls_net(keypoint_config)
    keypoint_model.load_state_dict(
        torch.load(
            arguments.weights_kp,
            map_location=device,
            weights_only=True,
        )
    )
    keypoint_model.to(device).eval()
    line_model = line_module.get_cls_net(line_config)
    line_model.load_state_dict(
        torch.load(
            arguments.weights_line,
            map_location=device,
            weights_only=True,
        )
    )
    line_model.to(device).eval()
    inference_module.device = device
    inference_module.transform2 = transforms.Resize((540, 960))

    capture = cv2.VideoCapture(str(arguments.video))
    if not capture.isOpened():
        raise RuntimeError("video could not be opened")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, arguments.start_frame)
    calibrator = calibration_module.FramebyFrameCalib(
        iwidth=width,
        iheight=height,
        denormalize=True,
    )
    projections: list[dict[str, object]] = []
    failures: list[int] = []
    frame_indices = sampled_frame_indices(
        start_frame=arguments.start_frame,
        sample_count=arguments.max_frames,
        frame_stride=arguments.frame_stride,
    )
    try:
        for offset, frame_index in enumerate(frame_indices):
            while int(capture.get(cv2.CAP_PROP_POS_FRAMES)) < frame_index:
                if not capture.grab():
                    failures.extend(frame_indices[offset:])
                    break
            if failures and failures[-1] == frame_indices[-1]:
                break
            ok, frame = capture.read()
            if not ok:
                failures.extend(frame_indices[offset:])
                break
            result = inference_module.inference(
                calibrator,
                frame,
                keypoint_model,
                line_model,
                arguments.kp_threshold,
                arguments.line_threshold,
                arguments.pnl_refine,
            )
            if result is None:
                failures.append(frame_index)
                continue
            payload = cast(dict[str, Any], result)
            reprojection_error = float(
                payload.get("rep_err", arguments.max_reprojection_error)
            )
            if reprojection_error > arguments.max_reprojection_error:
                failures.append(frame_index)
                continue
            projection = np.asarray(
                inference_module.projection_from_cam_params(payload),
                dtype=np.float64,
            )
            ground_homography = projection[:, (0, 1, 3)]
            confidence = max(
                0.0,
                min(
                    1.0,
                    1 - reprojection_error / arguments.max_reprojection_error,
                ),
            )
            projections.append(
                {
                    "frame_index": frame_index,
                    "ground_homography": ground_homography.tolist(),
                    "confidence": confidence,
                }
            )
    finally:
        capture.release()

    artifact = {
        "schema_version": "1.0",
        "provider": "PnLCalib external research comparator",
        "coordinate_system": "pitch_center_metres",
        "projections": projections,
        "generation": {
            "source_video_sha256": sha256_file(arguments.video),
            "calibration_checkout_commit": subprocess.check_output(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"],
                text=True,
            ).strip(),
            "keypoint_weights_sha256": sha256_file(arguments.weights_kp),
            "line_weights_sha256": sha256_file(arguments.weights_line),
            "start_frame": arguments.start_frame,
            "sample_count": arguments.max_frames,
            "frame_stride": arguments.frame_stride,
            "device": arguments.device,
            "keypoint_threshold": arguments.kp_threshold,
            "line_threshold": arguments.line_threshold,
            "maximum_reprojection_error": (
                arguments.max_reprojection_error
            ),
            "pnl_refine": arguments.pnl_refine,
        },
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "frames_requested": arguments.max_frames,
                "frame_stride": arguments.frame_stride,
                "projections_published": len(projections),
                "failed_frame_indices": failures,
                "output": str(arguments.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
