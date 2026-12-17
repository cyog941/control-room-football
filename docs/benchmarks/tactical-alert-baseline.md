# Tactical alert baseline

## Purpose

This milestone turns rolling replay evidence into a small analyst-controlled
review queue. It does not issue autonomous coaching instructions. Every alert
must be traceable to a measured change and supporting possessions.

## Alert contract

Each published alert includes:

- alert type and stable tactical-condition identifier;
- football-language title, summary, and suggested review;
- priority and confidence;
- triggering metric;
- baseline and current value;
- sample size;
- supporting possession identifiers;
- known evidence limitations;
- replay sequence where the alert was created.

An identifier represents the measured tactical condition, not a clock window.
Its scope is the match, opponent, route, player, or pre-match hypothesis
required to distinguish the condition. The latest evidence is recomputed as the
replay advances, while Confirm, Dismiss, and Pin decisions remain attached to
that condition throughout the match.

## Current rules

### Transition exposure

Triggers when the active route hypothesis has reached its minimum live sample
and observed danger after loss exceeds the plan's explicit review threshold.
It uses completed route possessions only.

### Sterile control

Triggers when the focus team has at least five completed possessions in the
trailing 10-minute window without producing a shot. The baseline is a
transparent `0.010` shot xG per possession review threshold.

### Opponent progression-route shift

Compares the opponent's completed non-set-piece possessions in the trailing
10 minutes with its earlier match sample. It requires at least five possessions
in each sample, a route taking at least 50% of the recent sample, at least three
supporting possessions, and a share increase of at least 25 percentage points.

### Set-piece pattern shift

Compares the opponent's set-piece possession share in the trailing 10 minutes
with its earlier match sample. It requires at least five possessions in each
sample, at least two recent set-piece possessions, and a share increase of at
least 20 percentage points. The rule identifies a restart-usage change; it does
not claim to recognize delivery shape or a rehearsed movement.

### Press bypass

Compares the opponent's share of pressured possessions that still progress at
least 35 metres or reach the final third or box. It requires at least five
possessions in both the recent and earlier samples, at least two recent bypass
possessions, and an increase of at least 20 percentage points. It is an
event-data proxy and does not claim to measure pressing distance or cover.

### Neutralization confirmation

Confirms a sustained recent sample of at least six opponent possessions when
xG remains at or below `0.020` per possession, box-entry share remains at or
below 20%, and no more than one shot is recorded. This is a low-priority
confirmation of measured suppression, not a claim that every off-ball threat
has been neutralized.

### Key-player involvement shift

Compares named opponent-player action share in a trailing 10-minute window with
the earlier sample from the same half. It requires at least eight attributed
actions in both samples, at least three minutes of earlier context, and a
15-percentage-point change. Player IDs and names are preserved by the
provider-neutral event contract. The rule does not infer off-ball influence and
does not yet model substitutions or role changes.

### Defensive-block change proxy

Compares the median x-coordinate of opponent pressures, duels, interceptions,
and recoveries made while the focus team has possession. It requires at least
ten located defensive actions in both samples, at least three minutes of
earlier context, and a 12-metre change. Comparisons never cross halves. The
result is explicitly a defensive-action-location proxy, not a recovered
formation or full defensive line.

These are all eight planned MVP alert families. Together they cover
attacking productivity, defensive transition stability, opponent route change,
press effectiveness, opponent threat suppression, and restart usage without
exceeding the three-item attention budget.

## Chronological cross-match evaluation

The pre-match plan and target replay are now separated by both match identity
and date:

- profile source: Liverpool 1–2 Arsenal, 4 October 2003, match `3749253`;
- unseen replay: Arsenal 4–2 Liverpool, 9 April 2004, match `3749448`;
- profile cutoff: 4 October 2003;
- sampled replay: 3,032 events, evaluated every 25 events plus the final event;
- selected pre-match route: box access under the 20% exposure ceiling.

The evaluator refuses to run if the replay match appears in the profile or if
the profile cutoff is not earlier than the replay date. The Coach View applies
the same boundary when selecting its local profile and replay pair.

Six alert families fired in the later replay. Their first sampled evidence was:

| Alert | Minute | Earlier value | Current value | Sample |
| --- | ---: | ---: | ---: | ---: |
| Sterile control | 6.01 | 0.010 review limit | 0.000 xG/possession | 5 possessions |
| Key-player involvement | 14.41 | 3.0% | 18.3% | 115 actions |
| Neutralization | 15.13 | 0.020 limit | 0.000 xG/possession | 11 possessions |
| Defensive-action zone | 17.46 | 47.8 m | 30.7 m | 10 actions |
| Progression route | 18.01 | 33.3% | 60.0% | 5 possessions |
| Press bypass | 73.47 | 23.6% | 50.0% | 10 possessions |

Transition exposure and set-piece shift remained silent. Silence is not treated
as failure: the selected box-access hypothesis did not breach its transition
limit, and no 10-minute Liverpool restart sample met the set-piece threshold.
The set-piece rule's positive path was separately observed in the earlier match
at minute 36.41, when six Liverpool free-kick possessions accounted for 54.5%
of the recent sample versus a 28.6% earlier share.

This is firing-behavior evidence, not analyst precision. The six firing
families produced 125 positive sampled scans, but only nine distinct tactical
conditions: one each for sterile control, press bypass, neutralization,
key-player involvement, and defensive-block change, plus four distinct
progression routes. The earlier clock-window identity produced 48 records for
the same replay. Condition identity therefore removes 39 duplicate review
records while retaining route-specific changes.

The machine-readable result is
[`tactical-alert-cross-match.json`](tactical-alert-cross-match.json).

### Reproduction

```bash
make vision-cli ARGS="evaluate-alerts \
  --replay-manifest artifacts/intelligence/arsenal-liverpool-2004/intelligence-run.json \
  --profile-manifest artifacts/intelligence/liverpool-pre-arsenal-2004-profile/intelligence-run.json \
  --sample-every-events 25 \
  --output docs/benchmarks/tactical-alert-cross-match.json"
```

## Attention policy

- At most three alert types are active.
- Higher priority and confidence are ranked first.
- Repeated alert types are deduplicated.
- Stable condition identity prevents clock boundaries from creating new
  reviews.
- Dismissed items are removed from the coach queue.
- Pinned items appear first.

## Analyst decisions

Confirm, Dismiss, and Pin actions are accepted only when the alert can be
recomputed as active at the requested replay sequence. An optional analyst note
is stored with the decision.

Decisions are written atomically to a replay-scoped JSON artifact under the
local artifacts root. Recreating the API application against the same artifacts
root reloads the saved decisions. Read-time compatibility maps earlier
clock-bucket IDs to their tactical condition and keeps the latest decision,
evidence snapshot, and analyst note.

## Browser validation

At event 1,501 of the 3,032-event Arsenal–Liverpool replay:

1. The match state reconstructed time `45:53`.
2. Arsenal had produced no shot and `0.00` xG in the trailing 10 minutes.
3. The sterile-control rule published one active review.
4. The alert exposed ten completed supporting possessions.
5. The queue displayed the measured `0.000` current value and `0.010` review
   threshold.
6. The alert was pinned with the note:
   `Recheck the left-side spacing at the next stoppage.`
7. The pinned state and note were reloaded from the decision API.
8. The 756-pixel browser viewport had no horizontal overflow, console warning,
   or console error.

At event 601 and match time `18:00`:

1. Liverpool's circulation-route share had risen from 33% in the earlier
   sample to 60% across five recent non-set-piece possessions.
2. The route-shift review exposed possessions 21, 24, and 32.
3. Confirming it added a `What changed` item to the halftime brief.
4. The existing sterile-control review remained separate under
   `Possible responses`.
5. The 1,280-pixel browser viewport had no horizontal overflow, console
   warning, or console error.

The set-piece rule remained silent in this replay because no sampled window met
its threshold. Its positive behavior is covered by both a deterministic fixture
and the separate 2003 historical match described above.

At event 2,426 and match time `73:28`:

1. Liverpool's press-bypass share had risen from 24% in the earlier sample to
   50% across ten recent possessions.
2. Five supporting possessions were exposed for staff review.
3. Liverpool's recent threat simultaneously remained below the neutralization
   limit at `0.000` xG per possession with two box entries across ten
   possessions.
4. Confirming the press-bypass review placed it under `Primary risk`.
5. Pinning the neutralization review placed it under `What is working`.
6. The 756-pixel browser viewport had no horizontal overflow, console warning,
   or console error.

At event 476 and match time `14:24`:

1. Emile Heskey's share of Liverpool's recorded actions had risen from 3% in
   the earlier same-half sample to 18% across 115 recent attributed actions.
2. Six supporting possessions were available for review.
3. The player alert remained separate from the concurrent sterile-control
   review.

At event 576 and match time `17:27`:

1. Liverpool's median defensive-action x-coordinate had moved from 47.8 metres
   to 30.7 metres across ten recent located actions.
2. The interface called this a defensive-action-zone proxy and asked staff to
   verify whether block height or only action locations had changed.
3. The alert queue held exactly three reviews, preserving the attention budget.
4. Confirming the player and block reviews placed both under `What changed` in
   the six-item analyst-approved halftime brief.
5. The 756-pixel browser viewport had no horizontal overflow, console warning,
   or console error.

## Limitations

- Current alert thresholds are transparent research rules, not club-validated
  tactical laws.
- Event data cannot observe complete off-ball movement, pressing distances, or
  rest-defence structure.
- Cooldown behavior is implemented in the alert core but is not yet connected
  to the stateless replay API. Stable condition identity already prevents
  replay-clock boundaries from generating duplicate coach decisions.
- The eight families are transparent research rules and have not been
  calibrated from club analyst feedback.
- Analyst roles, authentication, and multi-user decision reconciliation are not
  part of this local MVP slice.

## Next validation gate

1. Have a football analyst label the nine distinct replay conditions as useful
   or false positive and assess the 125 positive scans for onset and recovery
   timing.
2. Synchronize compatible event and professional-video timelines.
3. Benchmark source-ingestion-to-alert latency when a live adapter exists.
