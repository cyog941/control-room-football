# Video-to-Tactical-State Methodology

## Purpose

Control Room converts historical football video into a normalized, quality-scored `TrackFrame` stream. This is the observation layer beneath the opponent-planning and live decision system; it is not itself a tactical recommendation engine.

## Coordinate lineage

1. OpenCV decodes frames in source order and derives timestamps from validated FPS metadata.
2. A replaceable perception backend returns visible objects and labelled pitch landmarks in image pixels.
3. Tracked-object position is anchored at the bottom centre of its bounding box.
4. RANSAC fits a homography from confident pitch landmarks to a canonical 105 m by 68 m pitch.
5. Calibration is rejected when fewer than four landmarks exist, landmarks are degenerate, median target-space error exceeds 1.5 m, or fewer than 65% of landmarks are inliers.
6. Rejected frames retain image-space evidence but cannot publish pitch coordinates or feed tactical metrics.
7. Accepted coordinates are smoothed per track with bounded exponential smoothing. State resets on camera cuts and expires after five missing frames.
8. Both raw and smoothed coordinates are persisted in the versioned `TrackFrame` payload.

## Visibility and uncertainty

Broadcast video does not show every player continuously. `visibility` is therefore explicit, and team-shape metrics require at least four visible outfield players. The MVP does not infer off-camera identities or coordinates. Tactical-camera footage or provider tracking should be used for full-pitch claims.

## Spatial features

The foundation currently publishes:

- Visible-player team width and length.
- Convex-hull compactness.
- Direction-aware defensive-line position.
- Synchronized top-down radar.

Voronoi, time-to-arrival pitch control, rest-defence state, overloads, and sustainable-xG features consume the same `TrackFrame` contract in subsequent plans.

## Camera cuts

Abrupt normalized luminance change identifies a likely camera cut. A cut clears temporal tracking state before the new frame is processed. The threshold is versioned and must be benchmarked on the selected demonstration footage.

## Dependencies and licences

- Control Room foundation code: project licence to be selected before public distribution.
- OpenCV, NumPy, Polars, Pydantic: used according to their respective licences.
- Roboflow Sports landmark ordering and football geometry: adapted with attribution from the MIT-licensed repository.
- Ultralytics YOLO: optional AGPL-3.0 research dependency. A proprietary deployment must use a compatible detector or an appropriate commercial licence.

No model weights or source videos are committed. Every real run must record the video provenance, model hashes, runtime device, thresholds, and dependency versions.

