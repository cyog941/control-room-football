# Temporal Calibration Real-Video Benchmark

## Result

Temporal camera calibration increased internal geometry-candidate coverage from
1 of 30 frames (3.3%) to 6 of 30 frames (20.0%) in the seeded validation window.
Subsequent visual review showed that this sample's map was spatially wrong, so
these frames are no longer described as reliable tactical evidence.

- Direct pitch-keypoint frames: 1
- Motion-verified temporal frames: 5
- Published pitch-boundary violations: 0
- Maximum temporal age: 5 sampled frames
- Camera cuts: 0
- Device: Apple MPS
- Processing speed: 0.259 sampled frames per second

The five recovered frames contained 20 authoritative pitch positions each after the
final publication gate.

## Frozen inputs

- Rights-cleared source: MUVY `soccer_event_08_cam_01.mp4`
- Source SHA-256:
  `64ee149d9f77966d93f4289841bcba2de74a1bc93ccdef3baf41f28777c996f4`
- Start frame: 540
- Frame stride: 6
- Frames: 30
- Player model SHA-256:
  `75b09c377fbf9d0791d23f6cfb689f5aed6eaa43a6818bd1fb884cf7507fffaf`
- Pitch model SHA-256:
  `28f68f7c4056d6d9b137efd2e7ab5f3c494039380c63831649126ced25628b36`
- Ball model SHA-256:
  `678fbad05134f19c5094cb8d273812ec9c6691228180d46832551ecf99ed2912`

The ignored runtime evidence is stored at
`artifacts/real-video/temporal-calibration-seeded-mps/`.

## Zero-seed control window

The earlier frame-300 window remained at 0 of 30 usable frames. Its two
keypoint-derived homographies placed only 3 of 20 detected foot points inside the
pitch. Temporal flow carried the transform correctly, but the downstream projection
gate rejected it.

That control is important: temporal recovery cannot create a trustworthy camera map
when no trustworthy seed exists. The implementation now prevents a mathematically
valid but tactically invalid direct fit from replacing a prior trusted seed.

## Method

The direct image-to-pitch fit follows the landmark approach demonstrated in the
MIT-licensed [Roboflow Sports soccer example](https://github.com/roboflow/sports/blob/main/examples/soccer/main.py).
Control Room adds:

- dominant-hue playing-surface feature selection;
- sparse pyramidal Lucas-Kanade optical flow;
- RANSAC camera-motion estimation;
- five-frame temporal expiry;
- camera-cut invalidation;
- direct-versus-temporal provenance; and
- a final tracked-foot-point pitch-coverage gate.

No direct-calibration threshold or pitch-publication boundary was relaxed.

## Interpretation

This benchmark proves only short-term homography continuity. It does not prove
that the seed homography is semantically correct. The later SoccerNet Game State
benchmark introduced human-labelled pitch positions and now gates all tactical
claims in the Coach View.
