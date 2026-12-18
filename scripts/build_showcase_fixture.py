"""Regenerate the synthetic public demo (requires dashboard deps and FFmpeg)."""
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from control_room_vision.contracts import (
    BoundingBox,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.persistence import write_track_frames

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/fixtures/showcase"
WIDTH, HEIGHT, FPS = 960, 540, 24
MATCH = "Synthetic fixture · no model inference"
CUT = 6 * FPS
PLAYERS = [(27, 15), (31, 38), (46, 27), (54, 47), (65, 17), (69, 36),
           (47, 12), (58, 28), (67, 48), (74, 20), (79, 35), (87, 43)]


def frame_at(i: int) -> tuple[np.ndarray, TrackFrame]:
    wide = i < CUT
    t = i / FPS
    bg = np.full((HEIGHT, WIDTH, 3), (23, 30, 27), dtype=np.uint8)

    def camera(x: float, y: float) -> tuple[int, int]:
        X = 480 + (x - 52.5) * (5.0 + 0.07 * y)
        Y = 85 + y * 6
        if not wide:
            X = 480 + (X - 610) * 2.1
            Y = 270 + (Y - 280) * 2.1
        return round(X), round(Y)

    def polygon(vertices, color):
        cv2.fillPoly(bg, [np.array([camera(*v) for v in vertices], dtype=np.int32)], color)

    def line(vertices, closed=False):
        pts = np.array([camera(*v) for v in vertices], dtype=np.int32)
        cv2.polylines(bg, [pts], closed, (177, 214, 194), 2, cv2.LINE_AA)

    for j in range(10):
        x = 10.5 * j
        polygon([(x, 0), (x + 10.5, 0), (x + 10.5, 68), (x, 68)],
                (57, 112 + 8 * (j % 2), 40))
    line([(0, 0), (105, 0), (105, 68), (0, 68)], True)
    line([(52.5, 0), (52.5, 68)])
    line([(52.5 + 9.15 * math.cos(a), 34 + 9.15 * math.sin(a))
          for a in np.linspace(0, math.tau, 64)], True)
    for x, dx in ((0, 1), (105, -1)):
        for depth, inset in ((16.5, 13.84), (5.5, 24.84)):
            line([(x, inset), (x + depth * dx, inset),
                  (x + depth * dx, 68 - inset), (x, 68 - inset)])
    objects = []
    for j, (x, y) in enumerate(PLAYERS + [(48, 28)]):
        ball = j == len(PLAYERS)
        x += (2.2 if not ball else 8) * math.sin(t * 0.54 + j * 0.6)
        y += (1.5 if not ball else 4) * math.cos(t * 0.45 + j * 0.8)
        ix, iy = camera(x, y)
        scale = 1 if wide else 2
        w, h = (5, 5) if ball else (6, 19)
        w, h = w * scale, h * scale
        if not (w < ix < WIDTH - w and h < iy < HEIGHT - w):
            continue
        cv2.ellipse(bg, (ix + 2, iy + 1), (w + 2, max(2, w // 2)), 0, 0, 360,
                    (35, 67, 33), -1, cv2.LINE_AA)
        color = (239, 254, 250) if ball else ((217, 220, 53) if j < 6 else (117, 135, 249))
        if ball:
            cv2.circle(bg, (ix, iy - 2), w - 1, color, -1, cv2.LINE_AA)
        else:
            cv2.line(bg, (ix, iy - 2), (ix, iy - h + 5), color, w, cv2.LINE_AA)
            cv2.circle(bg, (ix, iy - h + 2), max(2, w // 2), (224, 218, 201), -1, cv2.LINE_AA)
        if i % 2 == 0:
            objects.append(TrackedObject(
                track_id=900000 if ball else j + 1,
                object_class=ObjectClass.BALL if ball else ObjectClass.PLAYER,
                team_id=None if ball else int(j >= 6),
                confidence=1.0, image_x=ix, image_y=iy,
                image_box=BoundingBox(x_min=ix-w, y_min=iy-h, x_max=ix+w, y_max=iy+w),
                pitch_x=x if wide else None, pitch_y=y if wide else None,
            ))
    cv2.rectangle(bg, (15, 15), (420, 46), (22, 34, 33), -1)
    cv2.putText(bg, "SYNTHETIC SAMPLE  /  " + ("WIDE CAMERA" if wide else "CROP"),
                (27, 36), cv2.FONT_HERSHEY_SIMPLEX, .56, (234, 240, 234), 1, cv2.LINE_AA)
    frame = TrackFrame(match_id=MATCH, frame_index=i, timestamp_s=t,
                       source_width=WIDTH, source_height=HEIGHT,
                       quality=FrameQuality(
                           perception=1.0, calibration=1.0 if wide else 0.0,
                           visibility=1.0 if wide else 0.35, usable=wide,
                           reasons=() if wide else ("Synthetic cut: no reliable pitch mapping",),
                       ), objects=tuple(objects))
    return bg, frame


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    with subprocess.Popen([
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "sample.mp4"),
    ], stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for i in range(12 * FPS):
            image, frame = frame_at(i)
            encoder.stdin.write(image.tobytes())
            if i % 2 == 0:
                frames.append(frame)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg could not encode the synthetic sample")
    write_track_frames(frames, OUT / "tracks.parquet")
    (OUT / "fixture-mapping.json").write_text(json.dumps({
        "status": "passed",
        "scope": "Synthetic wide-camera fixture only. No model benchmark or professional validation.",
    }, indent=2) + "\n")
    prefix = OUT.relative_to(ROOT).as_posix()
    (OUT / "validation-run.json").write_text(json.dumps({
        "run_id": "synthetic-camera-cut", "match_id": MATCH, "status": "completed",
        "selected_device": "synthetic", "frames_seen": len(frames),
        "frames_usable": sum(f.quality.usable for f in frames),
        "source_path": f"{prefix}/sample.mp4",
        "artifacts": {"tracks": f"{prefix}/tracks.parquet",
                      "pitch_localization": f"{prefix}/fixture-mapping.json"},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
