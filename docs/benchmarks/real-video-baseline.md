# Real-Video Baseline

**Status:** Provisional research baseline, not a production accuracy claim.

**Run date:** 24 July 2026

**Hardware:** Apple M4 MacBook Air, 16 GB unified memory

**Device:** PyTorch MPS

**Footage:** MUVY v1.0, CC BY 4.0, DOI `10.5281/zenodo.13883315`

## What Was Proven

- All three external research models load and run locally on Apple MPS.
- The player model, ByteTrack, pitch-keypoint model, and dedicated sliced ball model run through the normalized Control Room contracts.
- A real 30-second temporal window was processed at five sampled frames per second while preserving original timestamps and frame numbers.
- Automatic two-team kit clustering assigned visible player tracks without an event-data provider.
- Dedicated ball inference found the visible ball at source frame 600 with confidence `0.859`.
- Voronoi and time-to-arrival control run in approximately `3.42 ms` per 20-player frame on CPU, independent of model inference.

## Frozen Detection Benchmark

The labelled sample is MUVY soccer event 01, camera 02, source frames 570–581. MUVY uses the generic class `person playing`; goalkeeper and referee predictions are therefore collapsed to that class before evaluation. All metrics use IoU `0.50`.

| Class | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ball | 12 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Field person | 47 | 83 | 3 | 0.362 | 0.940 | 0.522 |
| Overall | 59 | 83 | 3 | 0.415 | 0.952 | 0.578 |

The final 12-frame verification run took `40.65 s` (`0.295 fps`) because each frame includes player tracking, pitch inference, and overlapping sliced ball inference. This sample is too small and too temporally correlated to generalize. It is useful as a reproducible regression test.

## Calibration and Radar Finding

The wide MUVY event 08 camera 01 clip is filmed from behind the goal rather than from a standard broadcast sideline angle. On a 30-second, 150-frame sampled window, only `1/150` frames passed the current full publication gate. The pitch keypoint model often fitted visible landmarks, but too few projected player footpoints remained inside the canonical pitch.

This is a meaningful negative result:

- the pipeline now withholds out-of-bounds coordinates instead of crashing or snapping them to a touchline;
- low projection coverage makes the entire frame non-authoritative;
- the current pitch model cannot yet support a reliable radar on arbitrary user-generated camera angles.

The first frame of the same clip did pass all gates and produced a visible-area time-to-arrival and Voronoi estimate. Its extreme team share is not a tactical conclusion; it reflects limited visible calibrated players and unvalidated team clustering.

## Calibration-Aware Field Filter

The passing first frame now provides a frozen before/after check for field-only
publication. The source video and all three model checksums are identical.

| Measure | Before | After |
| --- | ---: | ---: |
| Published tracked objects | 11 | 7 |
| Objects with pitch coordinates | 7 | 7 |
| Mapped share | 63.6% | 100% |
| Out-of-field detections removed | 0 | 4 |
| Players used by pitch control | 6 | 6 |

The team-zero arrival-control share remained exactly
`0.08449765161216925`, and its Voronoi share remained
`0.014853529028889622`. The filter therefore removed one unmapped referee and
three unmapped player detections from the tracking and team-classification
surface without changing the six-player tactical calculation.

The filter is deliberately gated. It activates only when calibration and
projection coverage are already usable. On the separate 12-frame MUVY
detection sample, calibration did not pass, so the new filter removed zero
detections rather than using a weak map to claim that people were off the
field.

The machine-readable comparison is
[`field-of-play-filter.json`](field-of-play-filter.json).

## Interpretation

The dedicated small-ball path is promising on this frozen sample. Player
recall is high, but raw image-space precision is limited because the detector
also identifies people outside the field of play. The explicit field filter is
now implemented and verified on one calibrated frame. A larger, fully reviewed
label set remains necessary before reporting a general precision improvement.
Camera calibration—not player detection—is still the primary blocker to
trustworthy tactical radar coverage on MUVY-style handheld footage.

## Reproduce

```bash
PYTHONPATH=analytics/vision/src uv run python scripts/benchmark_muvy_detections.py \
  --video data/raw/video/muvy/soccer_event_01_cam_02.mp4 \
  --annotations data/raw/annotations/muvy/soccer_event_01_cam_02_detections.txt \
  --player-model models/football-player-detection-v9.pt \
  --pitch-model models/football-pitch-detection-v5.pt \
  --ball-model models/football-ball-detection-v2.pt \
  --first-frame 570 \
  --last-frame 581 \
  --device auto \
  --output artifacts/benchmarks/muvy-e01-c02-frames-570-581-v2.json
```
