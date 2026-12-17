# Spatial Model-to-Reference Evaluation

## Outcome

Control Room now measures whether model-derived player, team, ball, and pitch
state reproduces the same transparent tactical indices calculated from
professional annotations on identical frames.

The first meaningful 30-frame window **fails** the publication gate. This is the
correct product behavior: Coach View withholds the sustainable-state trend
until the model, rather than only the football logic, has passed.

The evaluation is not xG and does not claim generalized match performance.

## Why this window

The earlier source frames 625–636 contain no valid annotated possession states,
so their machine report is `insufficient_reference`. Source frames 680–709
contain 30 of 30 annotated ball-linked possession states and therefore provide
the first window capable of exercising the complete gate.

## Explicit gate

A model window passes only when it has:

- at least 25 professional-reference possession states;
- at least 70% recall of those states;
- at least 80% agreement on the visible possession team;
- attacking-potential mean absolute error no greater than 0.15;
- defensive-stability mean absolute error no greater than 0.15; and
- sustainable-threat mean absolute error no greater than 0.15.

Metric error is calculated only where both sources identify the same possession
team. This avoids comparing the attacking state of one team with the defensive
state of the other.

## Component results

### Camera mapping

The built-in pitch-keypoint path produced zero usable maps on this wide
broadcast view. The isolated PnLCalib research comparator then produced 30 of
30 neutral ground homographies:

- 386 of 446 matched people mapped;
- 86.5% mapping coverage;
- 0.38-metre median pitch error;
- 2.04-metre 95th-percentile pitch error; and
- professional mapping gate: `passed`.

PnLCalib remains outside Control Room because of its GPL license. The repository
contains only a runtime adapter that imports a user-supplied checkout and writes
the existing provider-neutral homography contract.

### Team separation

The original torso median was contaminated by grass inside narrow player
boxes. It achieved 81.0% accuracy and failed. Masking pitch-coloured pixels
before extracting the kit descriptor produced:

- 417 of 421 classified matches;
- 99.0% classification coverage;
- 100% permutation-invariant accuracy; and
- professional team gate: `passed`.

This is a bounded result on one clip, but it is a measured improvement on the
same detections rather than a changed benchmark.

### Ball detection

The dedicated sliced ball detector published a candidate on 15 of 30 frames,
but none was the annotated ball:

- image-matched ball frames: 0;
- precision: 0%;
- recall: 0%;
- median image-centre error: 456 pixels; and
- 95th-percentile image-centre error: 918 pixels.

The prior 50% “ball presence” count was therefore misleading. The new ball gate
requires image localization, not merely an object labelled `ball`.

### Tactical-state agreement

After the team fix:

- professional-reference states: 30;
- model states: 5;
- jointly observed states: 5;
- reference-state recall: 16.7%;
- possession-team agreement: 80.0%;
- attacking-potential MAE: 0.034;
- defensive-stability MAE: 0.258;
- sustainable-threat MAE: 0.119; and
- spatial model gate: `failed`.

The spatial failure is now attributable primarily to the invalid ball
detections and the resulting incomplete or incorrect visible rest-defence
state. Coach View explicitly reports that model-to-reference validation has not
passed.

Machine-readable evidence:

- [`spatial-model-current-window.json`](spatial-model-current-window.json)
- [`spatial-model-first-evaluation.json`](spatial-model-first-evaluation.json)
- [`ball-model-spatial-window.json`](ball-model-spatial-window.json)

## Reproduction

Process the model window:

```bash
make vision-cli ARGS="validate \
  --video data/raw/video/soccernet/SNGS-033.mp4 \
  --output artifacts/real-video/soccernet-sngs033-spatial-window \
  --player-model models/football-player-detection-v9.pt \
  --pitch-model models/football-pitch-detection-v5.pt \
  --ball-model models/football-ball-detection-v2.pt \
  --match-id SNGS-033 \
  --classify-teams \
  --device mps \
  --start-frame 680 \
  --max-frames 30"
```

Export isolated PnLCalib calibration from an external checkout:

```bash
uv run --project analytics/vision python \
  scripts/export_pnlcalib_homographies.py \
  --checkout /path/to/PnLCalib \
  --video data/raw/video/soccernet/SNGS-033.mp4 \
  --weights-kp /path/to/SV_kp \
  --weights-line /path/to/SV_lines \
  --start-frame 680 \
  --max-frames 30 \
  --device mps \
  --output artifacts/real-video/soccernet-sngs033-spatial-window/homographies.json
```

Then apply calibration, reclassify teams, and run the three professional gates:

```bash
make vision-cli ARGS="apply-homographies \
  --tracks artifacts/real-video/soccernet-sngs033-spatial-window/tracks.parquet \
  --homographies artifacts/real-video/soccernet-sngs033-spatial-window/homographies.json \
  --output artifacts/real-video/soccernet-sngs033-spatial-window/tracks-calibrated.parquet"

make vision-cli ARGS="reclassify-teams \
  --video data/raw/video/soccernet/SNGS-033.mp4 \
  --tracks artifacts/real-video/soccernet-sngs033-spatial-window/tracks-calibrated.parquet \
  --output artifacts/real-video/soccernet-sngs033-spatial-window/tracks-team-refined.parquet"

make vision-cli ARGS="benchmark-ball \
  --tracks artifacts/real-video/soccernet-sngs033-spatial-window/tracks-team-refined.parquet \
  --labels data/raw/soccernet/gamestate-2024/SNGS-033/Labels-GameState.json \
  --output docs/benchmarks/ball-model-spatial-window.json"

make vision-cli ARGS="benchmark-spatial \
  --tracks artifacts/real-video/soccernet-sngs033-spatial-window/tracks-team-refined.parquet \
  --labels data/raw/soccernet/gamestate-2024/SNGS-033/Labels-GameState.json \
  --model-run-id soccernet-sngs033-spatial-window \
  --team-zero-label left \
  --team-zero-direction 1 \
  --output docs/benchmarks/spatial-model-first-evaluation.json"
```

## Next gate

The first compact model failed its later chronological test, so `SNGS-033` is
now a development-visible product benchmark rather than an untouched model
test. The replacement protocol is defined in
[the ball dataset contract](ball-detection-dataset.md): train and validation
use different complete sequences, and a third complete sequence is opened once
for final testing. Only a checkpoint that passes that boundary is integrated
here. This spatial benchmark is then rerun unchanged; its thresholds and
annotations must not be altered to make the model pass.
