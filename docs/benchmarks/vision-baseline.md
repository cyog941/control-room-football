# Vision Baseline

## Current result

The committed baseline is a **synthetic benchmark-contract validation**, not a claim about model accuracy. It proves that Control Room calculates and serializes the agreed comparison metrics reproducibly:

| Metric | Synthetic result |
|---|---:|
| Detection precision | 0.800 |
| Detection recall | 0.800 |
| Team classification accuracy | 0.875 |
| Identity switches | 1 |
| Median calibration error | 0.400 m |
| Coordinate jitter | 0.408 m |
| Usable-frame coverage | 0.800 |
| Processing throughput | 25.000 FPS |

Input: `data/fixtures/vision/benchmark-synthetic.json`  
Output: `docs/benchmarks/vision-baseline.json`

Reproduce:

```bash
make vision-cli ARGS="benchmark \
  --input data/fixtures/vision/benchmark-synthetic.json \
  --output docs/benchmarks/vision-baseline.json"
```

## Required real-video comparison

Before describing the system as matching or exceeding another tracker, evaluate a labelled, rights-cleared football clip with the same definitions:

1. Player and ball detection precision and recall at a documented IoU threshold.
2. Team classification accuracy on visible outfield players.
3. Identity switches over continuously visible ground-truth tracks.
4. Median image-to-pitch reprojection error in metres.
5. Coordinate jitter for stationary or manually stabilized landmarks.
6. Percentage of frames passing the published quality gate.
7. End-to-end processing FPS on named hardware.

Functional parity means producing detections, tracks, pitch coordinates, radar, and spatial output. Accuracy superiority requires a shared labelled dataset and cannot be inferred from a demonstration video.

