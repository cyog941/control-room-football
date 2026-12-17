# Control Room technical walkthrough

Control Room is a provider-independent football decision system. Its video foundation converts historical match footage into quality-scored player and ball tracks, canonical pitch coordinates, spatial metrics, and a synchronized top-down radar. Its intelligence layer turns that tactical state into opponent-specific plans, sustainable xG opportunities, defensive-stability evidence, and coach-readable interventions.

## Current build status

The first real-video validation slice is implemented:

- Deterministic video decoding.
- Replaceable perception backend.
- Apple MPS runtime selection and reproducible validation manifests.
- Roboflow Sports-compatible player, pitch, and dedicated sliced ball inference.
- Camera-cut resets.
- Pitch homography with explicit quality gates.
- Automatic two-team kit-colour classification with track consensus.
- Stable raw and smoothed track coordinates.
- Explicit observed, short-forecast, and missing ball evidence provenance.
- Parquet track, team-shape, Voronoi, and time-to-arrival artifacts.
- Team-shape features.
- Top-down radar video.
- MUVY CC BY 4.0 asset provenance and selective ZIP extraction.
- A genuine frozen 12-frame player/ball benchmark.
- Selective acquisition of an official 30-second, 1080p SoccerNet Game State
  validation sequence without downloading the full 11 GB split.
- Ground-truth pitch-localization evaluation against SoccerNet v1.3 athlete
  positions.
- Permutation-safe team-classification evaluation against SoccerNet labels.
- Provider-neutral ground-homography import, allowing an external calibration
  model to be replaced without changing the tactical-state contract.
- A coach-first replay that explains the current threat or opportunity, suggested review, structural trade-off, and evidence strength in plain football language.
- Team-relative interpretation that updates without changing the underlying evidence.
- A synchronized source-video and tactical-pitch view with strict stale and degraded-evidence withholding.
- Clean, Tracking, and Tactical video modes with real detector boxes, track IDs, confidence, and calibration-gated field evidence.
- A closed-by-default Analyst Evidence layer for quality scores, counts, control, runtime, and provenance.
- A professional-validation trust gate: tracking remains visible, while tactical
  maps and coaching claims are withheld until pitch localization passes.
- A provider-separated StatsBomb Open Data adapter that preserves source IDs,
  normalizes event coordinates, and keeps provider fields outside the core
  event contract.
- Possession-level attacking-route, shot, xG, progression, and immediate
  transition-against evidence.
- Separate transparent estimates for attacking xG potential and defensive
  exposure, with observed outcomes retained as independent evidence.
- An opponent-specific sustainable-route frontier and a coach-readable
  pre-match reference view.
- An analyst-selected defensive-exposure ceiling that constrains the preferred
  attacking route without hiding excluded alternatives.
- Three ranked, analyst-selectable draft match-plan hypotheses that tie each
  route to its supporting sample and state the live evidence that would weaken
  it.
- A deterministic historical event replay with pause, play, single-event
  stepping, timeline seeking, monotonic envelopes, and reconnect-safe snapshots.
- A versioned WebSocket replay stream with ordered state and alert frames,
  completion and heartbeat messages, sequence de-duplication, and bounded
  reconnect backoff in the Coach View.
- Rolling 5-, 10-, and 15-minute possession, shot, and xG state separated by
  team.
- Live hypothesis monitoring that excludes the open possession and reports
  pending, supported, or weakened status with measured reasons.
- All eight planned evidence-backed alert families: transition exposure,
  sterile control, opponent route shift, press bypass, key-player involvement,
  defensive-block proxy, neutralization confirmation, and set-piece pattern.
  The queue preserves a maximum-three attention budget and stable
  tactical-condition identity across replay-clock boundaries.
- Durable Confirm, Dismiss, Pin, and analyst-note decisions verified against
  the active replay alert before they are saved.
- A coach-facing halftime brief assembled only from confirmed and pinned
  evidence snapshots, with dismissed reviews excluded and analyst notes
  preserved.
- A match-isolated logistic baseline for danger after possession loss, compared
  against the transparent heuristic with Brier, ROC-AUC, PR-AUC, and calibration
  error on the same held-out matches.

This is a **Historical video replay** build. It does not claim access to live Premier League data, full-pitch recovery from partial broadcast views, or superior CV accuracy without a shared labelled evaluation.

## Development

Requirements: `uv` and Python 3.12.

```bash
make build-vision
```

This runs all tests, Ruff, strict Pyright, and builds the source and wheel distributions.

Run the installed CLI from the repository root:

```bash
make vision-cli ARGS="--help"
```

Download the rights-cleared validation clip:

```bash
uv run python scripts/download_validation_assets.py \
  --asset muvy-soccer-event-08-camera-01
```

Validate a temporal window after obtaining the external research weights:

```bash
make vision-cli ARGS="validate \
  --video data/raw/video/muvy/soccer_event_08_cam_01.mp4 \
  --output artifacts/real-video/demo \
  --player-model models/football-player-detection-v9.pt \
  --pitch-model models/football-pitch-detection-v5.pt \
  --ball-model models/football-ball-detection-v2.pt \
  --classify-teams \
  --device auto \
  --start-frame 300 \
  --frame-stride 6 \
  --max-frames 150"
```

Outputs:

- `tracks.parquet`
- `metrics.parquet`
- `pitch-control.parquet`
- `radar.avi`
- `report.json`
- `validation-run.json`

Run the local Coach View:

```bash
CONTROL_ROOM_REPOSITORY_ROOT="$PWD" \
CONTROL_ROOM_ARTIFACTS_ROOT="$PWD/artifacts" \
PYTHONPATH="apps/api:analytics/vision/src" \
uv run --frozen --all-packages --extra dashboard --no-dev \
  uvicorn control_room_api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

Build and smoke-test the production container:

```bash
scripts/verify_container.sh
```

The verifier builds the exact repository `Dockerfile`, starts the image on an
ephemeral localhost port, checks the versioned `/api/health` response, and
confirms the Coach View is served. The activation-ready GitHub Actions template
is stored at `config/ci/container.workflow.yml`. Copy it to
`.github/workflows/container.yml` using a GitHub credential with workflow
permission to run the same gate on every push to `main` and on pull requests.

The source camera opens in **Tracking** mode. It displays only persisted
measured detections from the selected replay. **Clean** removes the canvas
overlay without changing playback. **Tactical** publishes only objects with
authoritative pitch coordinates and withholds the overlay when pitch alignment
is unreliable. No mode infers player identity or off-camera position.

The current frozen MUVY sample achieved ball precision/recall `1.00/1.00` and field-person precision/recall `0.362/0.940` at IoU 0.50. The sample contains only 12 correlated frames and is a regression baseline, not a generalized accuracy claim. See [the real-video report](benchmarks/real-video-baseline.md).

When pitch calibration passes, a field-of-play gate now removes detections
whose projected footpoint is outside the 105×68-metre pitch before team
classification and publication. On the frozen passing MUVY frame it removed
four unmapped objects while leaving all six pitch-control players and both
control shares unchanged. See the
[field-filter evidence](benchmarks/field-of-play-filter.json).

The current SoccerNet professional-footage window produced 164/164 publishable
pitch-coordinate matches with 0.30-metre median error and 0.67-metre
95th-percentile error. Its team layer classified 152/152 labelled matches with
98.0% permutation-invariant accuracy. All 12 frames now produce a validated
visible-area control state for the Coach View. These are bounded results on one
correlated window, not generalized accuracy claims. See [the professional
benchmark](benchmarks/soccernet-gamestate.md).

The full 750-frame professional annotation sequence also validates the
transparent football logic that pairs attacking potential with defensive-state
stability. It produced 111 conservative possession states; one team had 96
valid states and a stable trend, while the other had only 15 and was correctly
withheld. This is rule validation on ground truth, not vision-model accuracy or
xG. See [the spatial tactical reference](benchmarks/spatial-tactical-reference.md).

The original 30-frame model-to-reference spatial gate passed professional pitch
mapping and achieved 100% team accuracy after grass-masked kit classification,
but failed because its ball layer had 0% precision and recall. The released v4
ball policy replaces that failed layer with 1.00 precision, 0.70 recall,
2.14-pixel median center error, and 4.11-pixel 95th-percentile error on the same
development-visible window. See [the product-window ball
benchmark](benchmarks/ball-model-spatial-window-v4.json).

A per-frame projection-coverage gate now withholds four corrupt camera mappings
instead of publishing concentrated, misleading radar positions. Image-space
tracking remains visible on those frames, but tactical pitch coordinates do
not. See [the external-homography safety
record](benchmarks/external-homography-quality-gate.json).

Five unstable frames can now be recovered causally from verified pitch motion
and continuing-player geometry, including one in-bounds but physically
implausible mapping. On the professional replay, this restored 446/446 mapped
person matches with 0.36-metre median error and raised the complete
model-to-reference spatial gate to a pass: 0.70 state recall, 81.0%
possession-team agreement, and 0.029 sustainable-threat MAE. See [the temporal-recovery
record](benchmarks/external-homography-temporal-recovery.json).

The first compact P2 ball model exposed why frame-level separation inside one
30-second sequence was insufficient: validation mAP50 reached 50.07%, then
collapsed to 0.0014% on the later camera regime. That failed result is retained
in [the stage-one evaluation](benchmarks/ball-detector-stage1.md).

The 14-match v3 checkpoint initially missed its held-out precision gate. Error
analysis showed that causal ball-path continuity could reject isolated false
positives without retraining. A stricter v4 policy was therefore preregistered,
qualified on a fresh match, and evaluated once on untouched `SNGS-087`. It
passed the unchanged release gates at 0.831 precision and 0.718 recall and is
retained as the historical fallback. Dataset, checkpoint, qualification, and
test hashes remain auditable while licensed images, crops, and weights stay
local. See [the sealed v4 release
record](benchmarks/ball-detector-match-separated-v4-evaluation.json) and
[the ball dataset contract](benchmarks/ball-detection-dataset.md).

The pitch-aware v7 layer is now the released Coach View policy. A prior v6
policy passed qualification but failed its untouched full-rate test, isolating
candidate ranking across unfamiliar match contexts as the bottleneck. V7
broadened football-specific training to 21 matches while keeping SNGS-092
qualification and SNGS-093 one-shot test assets physically outside training
and policy selection. See the
[v7 frozen contract](benchmarks/ball-detector-v7-training-contract.json)
and [dataset isolation
evidence](benchmarks/ball-detector-v7-dataset-isolation.json).
Training completed under the frozen early-stop rule and selected epoch 7 at
0.281 mAP50–95 on SNGS-091 validation tiles. A pitch-aware causal policy then
passed all 11 declared development/validation sources, SNGS-092 qualification
at 0.966 precision and 0.882 recall, and untouched SNGS-093 at 0.959 precision
and 0.905 recall. The development-visible Coach View window now reaches 1.00
ball precision, 0.90 ball recall, and 0.90 tactical-state recall. See the
[one-shot release result](benchmarks/ball-detector-v7-spatial-evaluation.json)
and [product promotion record](benchmarks/ball-detector-v7-product-release.json).

A separate two-frame causal occlusion experiment tested whether v7 could
publish a short estimated ball position after two directly observed,
pitch-mapped frames. The estimate was bounded to two frames, 45 m/s, and
reliability decay of 0.65 per frame. Coach View can distinguish this evidence
with a dashed amber marker and a monitor-only review state, but the recovery
policy is **not released**. It failed all 13 development sequences before
qualification: forecast precision ranged from 0.000 to 0.462 against the fixed
0.80 requirement. Broadcast-camera reprojection was the dominant failure even
when recovered pitch-space tactical metrics remained stable. No policy
contract was issued, and `SNGS-097` qualification plus `SNGS-098` test remain
sealed. See the frozen [development
contract](benchmarks/ball-occlusion-v1-development-contract.json) and
[failed development evidence](benchmarks/ball-occlusion-v1-development.json).

The follow-up v8 development experiment addresses confident detector evidence
that appears outside the protected motion envelope. The tracker can now
optionally reacquire that evidence immediately without publishing a synthetic
ball. A fixed ten-threshold search over 13 declared development sequences
produced nine policies that cleared 0.80 precision and 0.70 recall on every
sequence. The robust selector froze a 0.075 reacquisition threshold.
The initially reserved `SNGS-097` and `SNGS-098` identifiers were not present
in the official validation archive, so no assets were downloaded. A corrected
contract preserves every selected parameter and assigns available, still
unseen `SNGS-079` to qualification and `SNGS-084` to the one-shot test.
The unchanged policy passed `SNGS-079` qualification at 0.9716 precision,
0.9139 recall, and 0.9419 F1, with 99.3% calibration coverage. It then passed
the untouched `SNGS-084` test at 0.8760 precision, 0.9476 recall, and 0.9104
F1.

V8 is validated but is not the Coach View default. On the existing 30-frame
product window it increased spatial-state recall from 0.90 to 0.933, but ball
precision fell from 1.00 to 0.857, ball recall fell from 0.90 to 0.80, and p95
image error increased from 4.66 to 78.63 pixels. The final non-regression gate
therefore kept the released v7 artifacts active. See the
[v8 product decision](benchmarks/ball-reacquisition-v8-product-decision.json).

## Opponent intelligence

Download a match from the official StatsBomb Open Data repository:

```bash
uv run python scripts/download_statsbomb_open.py \
  --competition-id 2 \
  --season-id 44 \
  --match-id 3749448
```

Create the provider-neutral event, possession, sustainable-potential, and route
frontier artifacts:

```bash
make vision-cli ARGS="analyze-events \
  --provider statsbomb-open \
  --input data/raw/statsbomb/events/3749448.json \
  --match-id 3749448 \
  --match-date 2004-04-09 \
  --focus-team Arsenal \
  --opponent Liverpool \
  --output artifacts/intelligence/arsenal-liverpool-2004"
```

Aggregate several matches into one opponent profile:

```bash
make vision-cli ARGS="profile-opponent \
  --provider statsbomb-open \
  --opponent Liverpool \
  --match-source 3749253@2003-10-04=data/raw/statsbomb/events/3749253.json \
  --output artifacts/intelligence/liverpool-pre-arsenal-2004-profile"
```

The profile manifest records every match ID, match date, file checksum,
contributing team, event count, and possession count. The UI exposes match and
team coverage beside the aggregate route frontier. It will only pair a profile
with a later replay that is not one of the profile's source matches.

The Coach View discovers the resulting `intelligence-run.json` automatically
and presents the route frontier separately from the synchronized video
evidence. Its draft hypothesis changes with the analyst-selected risk ceiling
and remains explicitly subject to analyst review. The current output is a
descriptive research baseline, not a causal tactical recommendation. See [the opponent-intelligence
baseline](benchmarks/opponent-intelligence-baseline.md).

StatsBomb Open Data is used under its repository terms. Any publication or
sharing of analysis based on the data must identify StatsBomb as the source and
follow the attribution requirements in the official repository.

## Model evaluation

Evaluate chronological match sources without allowing one match to cross data
splits:

```bash
make vision-cli ARGS="evaluate-danger \
  --provider statsbomb-open \
  --match-source MATCH_ID_1=data/raw/statsbomb/events/MATCH_ID_1.json \
  --match-source MATCH_ID_2=data/raw/statsbomb/events/MATCH_ID_2.json \
  --match-source MATCH_ID_3=data/raw/statsbomb/events/MATCH_ID_3.json \
  --validation-matches 1 \
  --test-matches 1 \
  --output artifacts/models/danger/model-report.json"
```

The current 12-match chronological evaluation retained the logistic baseline
using validation Brier score. On the untouched two-match test sample it
achieved ROC-AUC `0.658`, PR-AUC `0.238`, Brier score `0.113`, and calibration
error `0.007`. At a fixed 10% alert budget it recalled `23.2%` of dangerous
outcomes, compared with `12.5%` for the heuristic. See [the danger-model baseline
report](benchmarks/danger-model-baseline.md).

## Pseudo-live replay

The local Coach View also discovers a replayable single-match intelligence run.
It replays the normalized event artifact independently from the video-validation
clip, maintains rolling match state, and tests the selected pre-match route
hypothesis using only completed possessions published through the current
sequence.

The monitor is explicitly an accelerated historical replay. It does not claim
a licensed live feed. Event-to-video seeking is enabled only when a same-match
three-anchor clock fit passes the explicit identity, rate, and residual gates.
The current separate SoccerNet clip remains unsynchronized by design. See [the
pseudo-live replay baseline](benchmarks/pseudo-live-replay.md) and [the
replay-alignment contract](benchmarks/replay-alignment.md).
See [the tactical alert baseline](benchmarks/tactical-alert-baseline.md)
for alert evidence, queue, and analyst-decision behavior.

Run every tactical alert family against the chronological replay pair:

```bash
make vision-cli ARGS="evaluate-alerts \
  --replay-manifest artifacts/intelligence/arsenal-liverpool-2004/intelligence-run.json \
  --profile-manifest artifacts/intelligence/liverpool-pre-arsenal-2004-profile/intelligence-run.json \
  --sample-every-events 25 \
  --output docs/benchmarks/tactical-alert-cross-match.json"
```
See [the halftime brief baseline](benchmarks/halftime-brief.md) for the
approved-evidence contract and browser validation.
See [the replay-stream baseline](benchmarks/replay-stream.md) for the
WebSocket contract, interruption recovery, and local latency benchmark.

The optional Ultralytics research dependency is AGPL-3.0. Review [the methodology](methodology/real-video-validation.md) before distributing or adapting the project for proprietary use.
