# Pseudo-live replay baseline

## Purpose

This milestone proves plan-to-live continuity without claiming access to a
licensed live feed. A frozen normalized match artifact can be replayed in
deterministic order, reconstructed into rolling match state, and compared with
an opponent-specific pre-match hypothesis.

## Replay evidence

- Replay source: Arsenal 4–2 Liverpool, 9 April 2004.
- StatsBomb Open Data match ID: `3749448`.
- Normalized events: 3,032.
- Opponent profile: two Arsenal–Liverpool matches.
- Replay modes: play, pause, next event, and timeline seek.
- Envelope sequence: zero-based and deterministic for the frozen event order.
- Snapshot windows: match to date, trailing 5 minutes, trailing 10 minutes, and
  trailing 15 minutes.

The event-page API accepts an `after_sequence` cursor. Requesting the same
snapshot sequence returns the same validated match state, allowing a client to
reconnect without inventing or skipping evidence.

## Hypothesis monitoring

The monitor rebuilds possession evidence using only events published through
the requested sequence. The currently open possession is excluded because its
shot and transition outcomes are not yet known.

Completed possessions matching the selected pre-match route are compared with
the draft falsifier thresholds:

- minimum live sample;
- minimum observed shot rate;
- maximum observed danger-after-loss rate.

The published status is one of:

- `pending`: the minimum sample has not been reached;
- `supported`: both review thresholds remain satisfied;
- `weakened`: at least one threshold is breached.

The state is evidence for analyst review, not an automatic tactical order.
The active route is selected from up to three efficient pre-match hypotheses.
The same route identifier is carried through HTTP snapshots, alerts, verified
analyst decisions, and the WebSocket stream.

## Browser validation

The local Coach View was exercised against the complete replay artifact:

1. Play advanced the event sequence.
2. Pause kept the sequence unchanged.
3. Next Event advanced exactly one sequence.
4. Seeking to event 1,501 reconstructed match time `45:53`.
5. At that sequence, eight completed box-access possessions met the minimum
   review sample.
6. The hypothesis was marked `weakened` because the live shot rate was below
   its transparent review threshold.
7. Rolling team shot and xG evidence remained visible beside the review reason.

## Limitations

- Replay pacing is accelerated in the browser and is not wall-clock match time.
- The event replay is not synchronized with the separate video-validation
  sequence.
- The current route and falsifier thresholds are transparent research
  heuristics, not club-validated tactical laws.
- Event data cannot provide complete off-ball structure or every rest-defence
  interaction.
- HTTP snapshots remain available for exact seeking and recovery. Accelerated
  playback now uses the versioned WebSocket replay stream.

## Next validation gate

1. Synchronize the event replay to compatible source-video evidence.
2. Benchmark source-ingestion-to-alert latency when a live adapter exists.
3. Validate replay behavior on another opponent and match state.
