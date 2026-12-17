# Spatial Tactical Reference

## Outcome

Control Room can now evaluate its paired attacking-potential and defensive-
stability rules across an entire professional annotation sequence. The output
is reproducible, machine-readable evidence of how the rules behave when player
and ball positions are known.

This is **not model output**, **not model accuracy**, and **not xG**. It uses
SoccerNet Game State v1.3 ground-truth annotations to validate the football
logic before asking the vision models to reproduce it.

## Reference replay

- Sequence: `SNGS-033`
- Source: 30 seconds, 750 frames, 1920×1080, 25 fps
- Annotated frames evaluated: 750
- Frames with an in-pitch annotated ball: 417
- Conservative possession states published: 111
- Team-zero mapping: SoccerNet `right`
- Team-zero attacking direction: toward decreasing pitch x

The mapping and direction are explicit inputs. Control Room does not guess
which kit is Arsenal or infer an attacking direction from a cluster ID.

## Transparent tactical indices

For each usable possession frame, the attacking-potential index combines:

- territorial progress: 35%;
- control of the next 25 metres in a 36-metre-wide corridor: 45%; and
- visible penalty-area occupancy: 20%.

Defensive-state stability combines:

- visible rest defenders at least three metres behind the ball: 60%; and
- visible control of the possession team's own half: 40%.

Sustainable threat is attacking potential multiplied by defensive stability.
It rewards attacking conditions that preserve protection behind the ball,
matching the product goal of maximizing threat without destabilizing the team.

The state is withheld unless the ball is on the pitch, the nearest visible
player is within four metres, and at least four players from each team are
visible. The trend is withheld until one team has at least 25 valid possession
states spanning two seconds.

## Observed result

Team zero produced 15 valid possession states, so its trend was correctly
withheld. Team one produced 96 states from 24.32 to 29.40 seconds:

- state: `stable`;
- earlier attacking potential: `0.37596`;
- recent attacking potential: `0.36366`;
- change: `-0.01229`;
- earlier defensive stability: `0.88619`;
- recent defensive stability: `0.88360`;
- change: `-0.00259`; and
- recent sustainable threat: `0.32132`.

The result does not claim that this team played well or badly. It proves that
the same bounded inputs produce a stable, inspectable tactical classification
across a real professional sequence, while insufficient evidence is withheld.

Machine-readable evidence is committed at
[`spatial-tactical-reference.json`](spatial-tactical-reference.json).

## Reproduction

```bash
make vision-cli ARGS="evaluate-spatial-reference \
  --labels data/raw/soccernet/gamestate-2024/SNGS-033/Labels-GameState.json \
  --fps 25 \
  --source-width 1920 \
  --source-height 1080 \
  --team-zero-label right \
  --team-zero-direction -1 \
  --output docs/benchmarks/spatial-tactical-reference.json"
```

## Product boundary and next gate

The current possession rule is a nearest-visible-player proxy. The indices do
not model shot quality, player identity, pressure direction, off-camera
recovery, or true tactical intent.

The next vision gate is to calculate the same metrics from model-derived
tracking on these same 750 frames and compare coverage and trend agreement
against this reference. Coach View should publish the trend only after that
model-derived evidence has sufficient ball, team, and calibrated-pitch
coverage. Until then, it must display an unavailable state rather than a
plausible but unsupported tactical recommendation.

The first model-to-reference gate is now implemented and intentionally fails
on ball localization and state recall. See the
[spatial model evaluation](spatial-model-evaluation.md).
