# Opponent-intelligence baseline

## Purpose

This benchmark proves the first complete event-data path from an official open
source to a coach-readable opponent-specific route frontier. It does not prove
generalized predictive accuracy or tactical causality.

## Source

- Provider: StatsBomb Open Data.
- Match: Arsenal 4–2 Liverpool, 9 April 2004.
- Match ID: `3749448`.
- Competition and season IDs: `2` and `44`.
- Source event checksum:
  `4aacf0c58e5468a159a5520e56b9772d8d617a961ee6199f695e8ff1ae01c04e`.
- Parsed events: 3,032.
- Parsed possessions: 198.
- Focus-team possessions: 95.

The repository download script verifies that the requested match belongs to
the selected competition and season before saving the event file. It also
records the exact official source URLs, timestamp, attribution statement, and
SHA-256 checksum.

## Provider boundary

The StatsBomb adapter converts the provider's 120 by 80 coordinate system to a
105 by 68 metre pitch and emits provider-neutral `NormalizedEvent` records.
Provider parsing is isolated from possession construction, tactical estimates,
frontier aggregation, and API publication.

This makes the analytical layer replaceable: club event feeds, future tracking
feeds, and video-derived events can target the same core contracts without
embedding StatsBomb-specific field names in tactical logic.

## Current route output

| Route | Possessions | Estimated xG potential | Estimated defensive exposure | Observed shot rate | Observed danger after loss |
|---|---:|---:|---:|---:|---:|
| Box access | 21 | 0.080 | 17.6% | 38.1% | 4.8% |
| Set piece | 8 | 0.052 | 14.6% | 25.0% | 0.0% |
| Final-third attack | 10 | 0.012 | 10.7% | 0.0% | 30.0% |
| Circulation | 14 | 0.002 | 7.6% | 0.0% | 35.7% |
| Direct progression | 15 | 0.009 | 14.8% | 0.0% | 20.0% |

The current Pareto comparison marks direct progression below the efficient
frontier because other observed routes provide higher estimated attacking
potential at equal or lower estimated defensive exposure.

## Two-match aggregation validation

The multi-match path was validated on both open Arsenal–Liverpool fixtures from
the 2003/04 competition sample:

- Match IDs: `3749448` and `3749253`.
- Events: 6,369.
- All-team possessions parsed: 425.
- Arsenal possessions against Liverpool contributing to the route profile:
  132.
- Contributing teams: Arsenal.

The aggregate profile contains 33 box-access, 22 set-piece, 16 final-third,
30 circulation, and 31 direct-progression possessions. Box access remains the
highest-potential route under a 20% exposure ceiling at 0.079 estimated xG
potential and 17.3% estimated exposure. Its observed danger-after-loss rate is
15.2%, compared with 4.8% in the first match alone.

This validates multi-match ingestion, filtering, coverage reporting, and
aggregation behavior. Two fixtures involving the same attacking team are still
too narrow for a generalized Liverpool profile.

## Interpretation policy

The interface keeps four quantities visibly distinct:

1. Estimated xG potential per possession.
2. Estimated defensive exposure probability.
3. Observed shot and xG outcomes.
4. Observed danger after possession loss.

The priority route is the route with the highest attacking-potential estimate
among the non-dominated routes inside the analyst-selected defensive-exposure
ceiling. That is a transparent ranking rule, not an instruction to a coach.
The system displays every route, mutes routes outside the limit, and does not
select the club's acceptable risk limit.

## Draft hypothesis policy

The three highest-potential efficient routes inside the selected risk ceiling
become deterministic draft hypotheses, not autonomous instructions. The
analyst selects one `Plan to monitor`; only that route is then tested by the
snapshot API, alert engine, decision verification, and WebSocket replay. Each
draft contains:

1. The route and analyst-selected defensive-exposure ceiling.
2. The sampled possession count.
3. Separate estimated attacking potential and defensive exposure.
4. Separate observed shot and danger-after-loss rates.
5. A minimum live review sample of five possessions.
6. Explicit conditions that would weaken the plan.

The first falsifier thresholds are deliberately transparent. Danger after loss
must not rise more than ten percentage points above the opponent-sample
baseline, and shot rate must remain at or above 60% of the sample baseline.
These values prove plan-to-live continuity and review behavior. They are not
football-universal thresholds and must be validated with analysts before use.

At the current two-match aggregate, a 20% ceiling offers box access, set pieces,
and final-third attack. Box access is selected initially because it has the
highest estimated attacking potential. Tightening the ceiling to 15% offers
set pieces, final-third attack, and circulation instead. The interface updates
the available routes, evidence, falsifier, live monitor, stream, and alert
verification together so an old hypothesis cannot remain active under a new
risk setting.

## Multi-hypothesis browser validation

The local Coach View was validated at the 20% risk ceiling:

1. `Plan to monitor` exposed three native selector options with route, estimated
   xG potential, and defensive exposure.
2. Selecting set pieces changed the pre-match statement and live monitor to
   the same set-piece hypothesis.
3. Starting replay streamed ordered events while preserving the selected
   set-piece plan.
4. The selector remained 585 pixels wide inside a 756-pixel viewport with no
   horizontal overflow.
5. The browser console contained no warnings or errors.

## Limitations

- The current attacking and defensive probabilities are transparent heuristics
  designed to prove contracts, features, and product behavior.
- The estimates are not calibrated predictive models.
- One match is too small and too context-dependent for a club-level opponent
  profile.
- The route output is descriptive and does not establish that choosing a route
  caused its observed outcome.
- Event data cannot recover complete off-ball structure, rest-defence shape, or
  every pressure interaction.
- The 2004 match is a reproducible open-data validation sample, not a current
  Liverpool scouting report.

## Next validation gate

Before the route frontier can support real opposition analysis, the build must:

1. Expand beyond the current two-match opponent sample and add contextual
   filters.
2. Evaluate route estimates on match-isolated development, calibration, and
   held-out samples.
3. Compare the current route heuristic with learned attacking-potential
   baselines.
4. Fuse reliable spatial video or tracking features for rest-defence and
   off-ball structure.
5. Test and tune falsifier thresholds with a football analyst.
6. Record analyst approvals, overrides, and disagreements during pseudo-live
   replay.
