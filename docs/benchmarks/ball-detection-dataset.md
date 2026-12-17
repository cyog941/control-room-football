# Professional ball-detection dataset

## Purpose

The first professional 30-frame model benchmark showed that the existing
dedicated ball detector did not localize the annotated match ball once. The
first compact replacement then failed its chronological test after appearing
promising on adjacent validation frames. This document now preserves that
diagnosed stage-one boundary and defines its match-separated replacement.

This artifact prepares training data. It does not claim that the resulting
model is accurate.

## Stage-one outcome

The `SNGS-033` checkpoint selected on frames 500–599 reached 50.07% validation
mAP50 but only 0.0014% mAP50 on frames 600–750. The result and measured
distribution shift are recorded in
[`ball-detector-stage1.md`](ball-detector-stage1.md).

Those test frames are now development-visible. `SNGS-033` remains the external
product/spatial benchmark, but it cannot support another untouched
generalization claim.

## Why native-resolution tiles remain necessary

The annotated ball in SNGS-033 is commonly about eight pixels wide in a
1920 × 1080 broadcast frame. Resizing the full frame to 640 pixels would reduce
it to roughly three pixels. The exporter instead creates 640 × 640 crops from
the native source resolution:

- Every sampled frame is covered by the same deterministic six-tile grid.
- Positive and negative training examples therefore share camera regions,
  advertising, pitch markings, players, and spectator detail.
- The match ball keeps its native pixels instead of shrinking to roughly three
  pixels through full-frame resizing.

## Retired single-sequence boundary

| Split | Source frames | Frames | Exported tiles | Positive tiles |
|---|---:|---:|---:|---:|
| Train | 1–499 | 499 | 964 | 465 |
| Validation | 500–599 | 100 | 600 | 140 |
| Test | 600–750 | 151 | 906 | 223 |

The splits were inclusive and disjoint, but frames 500–530 retained nearly the
same camera regime as the end of training. This table documents the failed
stage-one experiment; it is not the current release protocol.

## Match-separated stage-two boundary

| Split | Complete sequences | Sampling | Tile policy |
|---|---|---:|---|
| Train | `SNGS-021`, `028`, `040`, `050`, `059`, `078` | every fifth frame | full six-tile grid |
| Validation | `SNGS-085` | every fifth frame | full six-tile grid |
| Test | `SNGS-094` | every fifth frame | full six-tile grid |

`SNGS-094` was reserved before training and remained sealed until the checkpoint
and threshold evidence were frozen. The training runner selected `best.pt`
using validation mAP50–95 only. A second validation-only pass over the full
`SNGS-085` frames froze the deployable confidence threshold by frame-level F1
at a 25-pixel centre-error boundary. The test runner verified hashes for the
manifest, checkpoint, and threshold evidence before opening the `test` split
and refused to overwrite its evidence file.

## Match-separated stage-two result

The one-shot SNGS-094 gate failed and was not integrated. At the immutable
validation-selected threshold, the full-frame result was 76.53% precision,
66.37% recall, and 71.09% F1 against required 80% precision and 70% recall.
The exact public-safe result, hashes, and `not_integrated` decision are recorded
in
[`ball-detector-match-separated-v2-evaluation.json`](ball-detector-match-separated-v2-evaluation.json).

After that result, SNGS-094 became development-visible. Diagnosis showed that a
correct lower-ranked candidate already existed in 100 of 113 annotated ball
frames, while the independent-frame policy selected only 75 correctly.
Representative false positives came from sideline staff and goal/net detail.
This evidence motivated a causal constant-velocity candidate tracker; it did
not retroactively convert the failed gate into a release.

## Preregistered stage-three boundary

The next experiment is frozen in
[`ball-detector-match-separated-v3-contract.json`](ball-detector-match-separated-v3-contract.json)
before SNGS-096 is downloaded or inspected:

| Split | Complete sequences | Sampling | Tile policy |
|---|---|---:|---|
| Train | `SNGS-021`–`027`, `028`, `040`, `050`, `059`, `078`, `085`, `094` | every fifth frame | full six-tile grid |
| Validation | `SNGS-095` | every fifth frame | full six-tile grid |
| Test | `SNGS-096` | every fifth frame | full six-tile grid |

The causal policy uses an independently validation-selected activation
threshold, a 0.03 continuation threshold, constant-velocity prediction, and a
120-pixel displacement boundary per five-frame sample. Its fixed settings pass
both development-visible matches. Only SNGS-095 may choose the new activation
threshold; only one hash-frozen run on SNGS-096 may authorize integration.

## Reproduction

The professional images and all derived tiles remain under ignored `data/`
paths and must not be committed.

```bash
make vision-cli ARGS="build-match-separated-ball-dataset \
  --source-root data/raw/soccernet/gamestate-2024 \
  --train-sequence SNGS-021 \
  --train-sequence SNGS-028 \
  --train-sequence SNGS-040 \
  --train-sequence SNGS-050 \
  --train-sequence SNGS-059 \
  --train-sequence SNGS-078 \
  --validation-sequence SNGS-085 \
  --test-sequence SNGS-094 \
  --output data/processed/ball-detection/match-separated-v2 \
  --tile-size 640 \
  --frame-stride 5"
```

The local output contains:

- `dataset.yaml`: explicit absolute paths for Ultralytics training.
- `manifest.json`: complete split-sequence assignments, counts, tile
  coordinates, source sequence/frame identities, and local file paths.
- `images/{train,validation,test}`: native-resolution JPEG tiles.
- `labels/{train,validation,test}`: YOLO-format ball boxes or empty negative
  labels.

The exporter refuses image dimensions that disagree with the professional
annotations. Its tests also prove:

- no sequence appears in more than one split;
- training receives the same full-frame grid as validation and test;
- frame sampling is deterministic;
- every manifest image and label path resolves locally; and
- the one-shot test contract rejects changed manifests or checkpoints.

Train without opening the held-out split:

```bash
uv run python scripts/train_ball_detector.py \
  --run-id yolo26n-p2-match-separated-v2 \
  --dataset data/processed/ball-detection/match-separated-v2/dataset.yaml \
  --manifest data/processed/ball-detection/match-separated-v2/manifest.json \
  --epochs 12 \
  --batch-size 8 \
  --device mps
```

After training, select and freeze the full-frame threshold on validation only:

```bash
uv run python scripts/calibrate_ball_detector.py \
  --run-id yolo26n-p2-match-separated-v2-threshold \
  --manifest data/processed/ball-detection/match-separated-v2/manifest.json \
  --training-evidence artifacts/ball-training/yolo26n-p2-match-separated-v2/training-evidence.json \
  --checkpoint artifacts/ball-training/yolo26n-p2-match-separated-v2/weights/best.pt \
  --labels data/raw/soccernet/gamestate-2024/SNGS-085/Labels-GameState.json \
  --frames-root data/raw/soccernet/gamestate-2024/SNGS-085/img1 \
  --output artifacts/ball-training/yolo26n-p2-match-separated-v2/threshold-evidence.json \
  --device mps
```

Record the resulting threshold-evidence SHA-256:

```bash
shasum -a 256 \
  artifacts/ball-training/yolo26n-p2-match-separated-v2/threshold-evidence.json
```

Only then run the one-shot held-out evaluation:

```bash
uv run python scripts/evaluate_ball_detector.py \
  --run-id yolo26n-p2-match-separated-v2-test \
  --dataset data/processed/ball-detection/match-separated-v2/dataset.yaml \
  --manifest data/processed/ball-detection/match-separated-v2/manifest.json \
  --training-evidence artifacts/ball-training/yolo26n-p2-match-separated-v2/training-evidence.json \
  --threshold-evidence artifacts/ball-training/yolo26n-p2-match-separated-v2/threshold-evidence.json \
  --threshold-evidence-sha256 <FROZEN_THRESHOLD_EVIDENCE_SHA256> \
  --checkpoint artifacts/ball-training/yolo26n-p2-match-separated-v2/weights/best.pt \
  --labels data/raw/soccernet/gamestate-2024/SNGS-094/Labels-GameState.json \
  --frames-root data/raw/soccernet/gamestate-2024/SNGS-094/img1 \
  --output artifacts/ball-training/yolo26n-p2-match-separated-v2/test-evidence.json \
  --device mps
```

The evidence separates Ultralytics tile mAP from the deployment-style
full-frame result. Test precision and recall use the already frozen validation
threshold; the test sequence never chooses its own operating point. Integration
requires at least 0.80 full-frame precision and 0.70 full-frame recall within
25 pixels. Those gates match the unchanged professional ball benchmark. The
same evidence records end-to-end milliseconds per full frame after batching
the six native-resolution tiles into one model call.

Only an evidence file with `status: passed` can release the checkpoint into
persisted product tracks:

```bash
uv run python scripts/release_ball_tracks.py \
  --test-evidence artifacts/ball-training/yolo26n-p2-match-separated-v2/test-evidence.json \
  --checkpoint artifacts/ball-training/yolo26n-p2-match-separated-v2/weights/best.pt \
  --video data/raw/video/soccernet/SNGS-033.mp4 \
  --input-tracks artifacts/real-video/soccernet-sngs033-spatial-window/tracks.parquet \
  --output artifacts/real-video/soccernet-sngs033-spatial-window/tracks-ball-v2.parquet \
  --device mps
```

The release command verifies the held-out evidence and checkpoint hash, runs
only the requested source-video frames, preserves every player/referee track,
and replaces the ball layer at the frozen threshold. A failed held-out gate
cannot produce released tracks.

### Historical v4 temporal-policy release

The v3 detector checkpoint was retained and a stricter causal temporal policy
was frozen before opening `SNGS-086` for qualification or `SNGS-087` for the
one-shot test. Qualification passed at 0.910 precision and 0.802 recall. The
untouched one-shot test then passed at 0.831 precision and 0.718 recall against
the unchanged 0.80/0.70 release gates.

The passing policy was integrated with:

```bash
uv run python scripts/release_ball_tracks.py \
  --test-evidence artifacts/ball-training/yolo26n-p2-match-separated-v3/v4-sngs087-test.json \
  --checkpoint artifacts/ball-training/yolo26n-p2-match-separated-v3/weights/best.pt \
  --video data/raw/video/soccernet/SNGS-033.mp4 \
  --input-tracks artifacts/real-video/soccernet-sngs033-spatial-window/tracks-team-refined.parquet \
  --output artifacts/real-video/soccernet-sngs033-spatial-window/tracks-ball-v4.parquet \
  --tile-size 640 \
  --device mps
```

On the development-visible 30-frame product replay, the released ball layer
passed at 1.00 precision and 0.70 recall with 2.14-pixel median and 4.11-pixel
95th-percentile center error. This product-window result is a bounded
integration check, not an additional held-out model claim. The sealed
qualification, test, and product-window records are:

- `ball-detector-match-separated-v4-qualification.json`
- `ball-detector-match-separated-v4-evaluation.json`
- `ball-model-spatial-window-v4.json`

## Full-rate spatial-policy results

The next experiments evaluated all 750 frames at the 25 fps deployment rate
and introduced causal pitch-boundary filtering:

- An image-only v5 search could not satisfy the precision and recall gates
  across development matches.
- The first pitch-aware v5 policy improved false-positive control but failed
  qualification at 80.67% precision and 68.51% recall.
- The widened-motion v6 policy passed SNGS-089 qualification at 90.61%
  precision and 76.76% recall, then failed the untouched SNGS-090 release test
  at 64.27% precision and 68.08% recall. It was not integrated.

The SNGS-090 diagnosis found a correct candidate in 96.05% of annotated ball
frames, but the detector's top-ranked candidate was correct in only 88.98%.
The limiting factor is therefore learned candidate ranking across difficult
match contexts, not another tracker-only threshold.

## Frozen broader-match v7 experiment

The v7 experiment was registered before SNGS-091, SNGS-092, or SNGS-093 was
downloaded:

| Purpose | Complete sequences | Access rule |
|---|---|---|
| Train | 21 development-visible matches | Football-specific fine-tuning |
| Validation and policy selection | `SNGS-091` | May select checkpoint and policy |
| Qualification | `SNGS-092` | No parameter selection; must pass before test access |
| One-shot release test | `SNGS-093` | Integration requires a passing unchanged run |

The training-only export contains 18,900 training tiles and 900 validation
tiles. Its machine-readable isolation audit verified 39,600 referenced files
and exactly zero test sequences, test samples, or physical test assets. See
[`ball-detector-v7-training-contract.json`](ball-detector-v7-training-contract.json)
and
[`ball-detector-v7-dataset-isolation.json`](ball-detector-v7-dataset-isolation.json).

Training stopped after 14 of 20 permitted epochs under the frozen seven-epoch
patience rule. Validation mAP50–95 selected epoch 7 at 0.2813, with 0.7699
precision and 0.5370 recall on the validation tiles. These were checkpoint
selection metrics, not full-frame or release metrics.

The full-rate pitch-aware selector evaluated 3,312 preregistered policies
across 11 declared sources. Thirty-six cleared at least 0.80 precision and
0.70 recall on every source. The robust winner froze a 0.05 activation
threshold, 0.001 continuation threshold, 120-pixel causal motion envelope,
two-frame gap, zero-metre pitch margin, and four-frame maximum homography age.

With that policy unchanged:

- SNGS-092 qualification passed at 0.9656 precision, 0.8819 recall, and
  0.9219 F1.
- Untouched SNGS-093 passed once at 0.9585 precision, 0.9054 recall, and
  0.9312 F1.
- The 30-frame Coach View integration window passed at 1.00 ball precision,
  0.90 ball recall, 0.90 tactical-state recall, and 0.8519 possession-team
  agreement.

V7 is now the released Coach View ball policy. The sealed evidence chain is:

- [`ball-detector-v7-training-result.json`](ball-detector-v7-training-result.json)
- [`ball-detector-v7-spatial-development.json`](ball-detector-v7-spatial-development.json)
- [`ball-detector-v7-spatial-policy-contract.json`](ball-detector-v7-spatial-policy-contract.json)
- [`ball-detector-v7-spatial-qualification.json`](ball-detector-v7-spatial-qualification.json)
- [`ball-detector-v7-spatial-evaluation.json`](ball-detector-v7-spatial-evaluation.json)
- [`ball-detector-v7-product-release.json`](ball-detector-v7-product-release.json)

Product publication uses `scripts/release_spatial_ball_tracks.py`, not the
older temporal-only release command. The spatial publisher verifies the
development, qualification, and test hashes; the unchanged checkpoint;
calibration lineage and coverage; the detector candidate cap; and the complete
temporal and pitch-boundary policy before replacing only the persisted ball
layer. Player and official tracks are preserved. The output is then calibrated
and scored before the replay manifest is promoted.

## Two-frame occlusion-recovery v1 result

The first post-v7 recovery experiment asked a narrower question: after two
directly observed, calibrated ball positions, can Control Room safely publish
one or two causal estimates while the ball is briefly occluded?

The policy was frozen before scoring:

- at most two forecast frames;
- maximum inferred ball speed of 45 m/s;
- reliability multiplied by 0.65 per forecast frame;
- current or prior homography no more than four frames old;
- forecasts never become history;
- a direct observation always replaces a possible forecast;
- camera cuts, unusable frames, missing calibration, invalid coordinates, and
  out-of-pitch forecasts fail closed.

The 13 development sources were fixed in
[`ball-occlusion-v1-development-contract.json`](ball-occlusion-v1-development-contract.json).
Each source binds the professional labels, source video, v7 detector candidate
cache, homographies, v7 checkpoint, and v7 policy contract by SHA-256. Player
and team positions use professional annotations in this gate so the result
isolates the released v7 ball layer and the new recovery step.

The release thresholds were not changed after observing results. Combined ball
precision/recall had to reach 0.90/0.75, forecast-only precision had to reach
0.80 within 25 pixels, forecast median/p95 image error had to remain at or
below 15/60 pixels, forecast median/p95 pitch error had to remain at or below
2/8 metres, tactical-state recall and possession agreement had to reach
0.70/0.80, possession agreement could regress by no more than 0.03, and
recovery runtime had to remain below 1 ms per frame.

### Detection and forecast metrics

| Sequence | Combined P | Combined R | Combined median px | Opportunities | Published | Matched | Forecast P | Forecast median px | Forecast p95 px | Forecast median m | Forecast p95 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SNGS-033` | 0.927 | 0.760 | 3.04 | 40 | 13 | 6 | 0.462 | 56.1 | 438.8 | 0.43 | 0.84 |
| `SNGS-085` | 0.914 | 0.910 | 1.04 | 59 | 38 | 10 | 0.263 | 71.5 | 257.1 | 0.83 | 1.50 |
| `SNGS-086` | 0.901 | 0.866 | 2.20 | 77 | 34 | 6 | 0.176 | 57.8 | 506.7 | 0.53 | 3.84 |
| `SNGS-087` | 0.847 | 0.873 | 1.74 | 67 | 35 | 8 | 0.229 | 35.1 | 295.5 | 2.06 | 5.58 |
| `SNGS-088` | 0.917 | 0.843 | 2.31 | 94 | 30 | 7 | 0.233 | 45.4 | 512.9 | 2.19 | 9.08 |
| `SNGS-089` | 0.896 | 0.861 | 2.65 | 85 | 36 | 8 | 0.222 | 74.8 | 542.8 | 1.34 | 2.36 |
| `SNGS-090` | 0.821 | 0.845 | 2.44 | 57 | 28 | 6 | 0.214 | 20.0 | 142.3 | 0.99 | 1.30 |
| `SNGS-091` | 0.933 | 0.933 | 1.88 | 38 | 17 | 6 | 0.353 | 22.2 | 58.1 | 0.54 | 4.82 |
| `SNGS-092` | 0.932 | 0.897 | 1.79 | 63 | 33 | 10 | 0.303 | 59.3 | 516.3 | 1.05 | 6.46 |
| `SNGS-093` | 0.938 | 0.907 | 1.42 | 51 | 14 | 1 | 0.071 | 149.2 | 618.9 | 0.13 | 0.13 |
| `SNGS-094` | 0.825 | 0.851 | 2.34 | 69 | 39 | 10 | 0.256 | 52.3 | 363.5 | 0.60 | 2.18 |
| `SNGS-095` | 0.906 | 0.943 | 1.45 | 30 | 18 | 6 | 0.333 | 5.5 | 63.4 | 0.76 | 1.32 |
| `SNGS-096` | 0.965 | 0.952 | 0.92 | 14 | 3 | 0 | 0.000 | 85.3 | 100.4 | n/a | n/a |

### Recovered tactical metrics and runtime

| Sequence | State recall | Possession agreement | Attack MAE | Stability MAE | Sustainable MAE | Possession regression | Recovery ms/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SNGS-033` | 0.739 | 0.963 | 0.0017 | 0.0101 | 0.0057 | 0.0000 | 0.0037 |
| `SNGS-085` | 0.930 | 0.918 | 0.0035 | 0.0091 | 0.0058 | 0.0101 | 0.0056 |
| `SNGS-086` | 0.922 | 0.899 | 0.0040 | 0.0095 | 0.0077 | 0.0107 | 0.0081 |
| `SNGS-087` | 0.878 | 0.885 | 0.0047 | 0.0094 | 0.0087 | 0.0063 | 0.0087 |
| `SNGS-088` | 0.962 | 0.920 | 0.0041 | 0.0104 | 0.0076 | 0.0149 | 0.0081 |
| `SNGS-089` | 0.796 | 0.826 | 0.0055 | 0.0217 | 0.0134 | 0.0116 | 0.0097 |
| `SNGS-090` | 0.919 | 1.000 | 0.0036 | 0.0066 | 0.0051 | 0.0000 | 0.0092 |
| `SNGS-091` | 0.872 | 0.821 | 0.0031 | 0.0029 | 0.0029 | 0.0016 | 0.0098 |
| `SNGS-092` | 0.913 | 0.874 | 0.0034 | 0.0136 | 0.0090 | 0.0081 | 0.0085 |
| `SNGS-093` | 0.899 | 0.997 | 0.0029 | 0.0006 | 0.0023 | 0.0000 | 0.0088 |
| `SNGS-094` | 0.904 | 0.912 | 0.0036 | 0.0068 | 0.0065 | 0.0141 | 0.0103 |
| `SNGS-095` | 0.984 | 0.973 | 0.0020 | 0.0000 | 0.0008 | 0.0000 | 0.0083 |
| `SNGS-096` | 0.638 | 0.932 | 0.0070 | 0.0000 | 0.0052 | 0.0000 | 0.0082 |

V1 failed all 13 development sequences. Forecast-only precision ranged from
0.000 to 0.462, below the fixed 0.80 gate. Median image error exceeded 15
pixels on 12 sequences, while the matched pitch-space errors were often much
smaller. This isolates the main failure: constant velocity in pitch space can
remain tactically plausible, but projecting through changing broadcast-camera
homographies can place the visible estimate far from the ball.

The complete per-source evidence, all observed and recovered spatial metrics,
exact reason codes, runtime, and derived-track hashes are in
[`ball-occlusion-v1-development.json`](ball-occlusion-v1-development.json).
No policy contract was created. `SNGS-097` remains qualification-only and
`SNGS-098` remains untouched test-only; neither asset has been downloaded or
inspected. The UI treatment for forecast evidence remains implemented and
tested, but no estimated ball is eligible for production publication from this
failed policy.

## Confidence-gated reacquisition v8 development

The v1 failure analysis exposed a separate tracker behavior: when the active
motion envelope rejected every continuation candidate, the tracker protected
the old path until its gap expired even if the detector produced a new
high-confidence ball elsewhere on the pitch. V8 adds one optional, causal
rule: after normal continuation fails, a candidate may be reacquired
immediately only if it clears a separately frozen confidence threshold.

This is detector-backed evidence, not a synthetic forecast. The released v7
behavior remains unchanged when the optional threshold is absent.

The development contract bound the unchanged v7 checkpoint, spatial policy,
13 labelled sequences, candidate caches, and homographies by SHA-256. It
searched exactly ten reacquisition thresholds from 0.05 through 0.50 while
holding every other detector, tracking, and calibration parameter fixed.

Nine of ten candidates cleared at least 0.80 precision and 0.70 recall on
every development sequence. The robust selection objective maximized
worst-sequence F1 and selected a 0.075 threshold. Under that policy:

- worst-sequence precision was 0.8609 on `SNGS-090`;
- worst-sequence recall was 0.7400 on `SNGS-033`;
- `SNGS-096` reached 0.9676 precision and 0.9657 recall;
- every source cleared both fixed development gates.

The immutable inputs and full ten-policy results are in
[`ball-reacquisition-v8-development-contract.json`](ball-reacquisition-v8-development-contract.json)
and
[`ball-reacquisition-v8-development.json`](ball-reacquisition-v8-development.json).
The selected threshold and unchanged model/calibration lineage are frozen in
[`ball-reacquisition-v8-spatial-policy-contract.json`](ball-reacquisition-v8-spatial-policy-contract.json).
This is development evidence only. The initially reserved `SNGS-097` and
`SNGS-098` identifiers do not exist in the official validation archive, whose
inventory ends at `SNGS-096`; the failed acquisition created no local assets.
Without inspecting replacement footage, the corrected frozen contract assigns
available and still-unseen `SNGS-079` to qualification and `SNGS-084` to the
one-shot test. The model, selected 0.075 threshold, calibration lineage, and
0.80/0.70 gates are unchanged. `SNGS-079` must pass before `SNGS-084` may be
accessed.

The unchanged policy passed the one authorized `SNGS-079` qualification run
at 0.9716 precision, 0.9139 recall, and 0.9419 F1 across all 750 frames.
Calibration published 149 of 150 sampled projections for 99.3% coverage, and
end-to-end MPS inference averaged 71.6 ms per frame. The complete result is in
[`ball-reacquisition-v8-qualification.json`](ball-reacquisition-v8-qualification.json).
Its human-readable policy-mode label was corrected after generation to include
`with_confident_reacquisition`; the temporal configuration and all measured
values were already correct and were not rerun or changed. The corrected file
must be hash-frozen before `SNGS-084` access.

The corrected qualification evidence was frozen at
`67c702496b4800afdaacbe82ea55b69263da8cbe69c08247549824061f43b51c`.
The unchanged policy then passed the one-shot `SNGS-084` test at 0.8760
precision, 0.9476 recall, and 0.9104 F1, with 92.7% calibration coverage and
71.4 ms end-to-end MPS inference per frame. The immutable result is in
[`ball-reacquisition-v8-evaluation.json`](ball-reacquisition-v8-evaluation.json).

Passing sealed model gates did not automatically replace the product layer.
On the 30-frame Coach View regression window, v8 increased model spatial-state
recall from 0.9000 to 0.9333 and possession agreement from 0.8519 to 0.8571,
but ball precision fell from 1.0000 to 0.8571, ball recall fell from 0.9000 to
0.8000, and p95 image error increased from 4.66 to 78.63 pixels. The final
non-regression gate therefore recorded v8 as `validated_not_promoted` and kept
v7 as the active Coach View policy. See
[`ball-reacquisition-v8-product-decision.json`](ball-reacquisition-v8-product-decision.json).

## What is ours

Control Room is not claiming to have invented the underlying object-detection
architecture. The compact network uses Ultralytics YOLO26n and generic
pretrained initialization. The product-specific work owned by this repository
is the native-resolution football dataset construction, match-isolated split
protocol, P2 small-object configuration, football-specific fine-tuned
checkpoints, causal tracking, pitch-aware filtering, immutable release gates,
and the tactical decision layer that consumes the resulting spatial evidence.

## Current limitations

- Sequence-level isolation inside one research dataset is stronger than
  frame-level isolation but does not establish performance across all
  competitions, camera systems, weather, or ball designs.
- Every-fifth-frame sampling reduces adjacent redundancy but remains correlated
  within each training sequence.
- Full-frame temporal tracking and ball-flight continuity are evaluated after
  tile-level detection, not learned by this detector. The causal policy is
  live-safe and does not use future frames.
- The SoccerNet source, derived crops, caches, and trained weights remain local
  under the research dataset and model licensing terms.
