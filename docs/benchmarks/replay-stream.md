# Replay stream baseline

## Purpose

The replay stream replaces repeated playback polling with one ordered
WebSocket flow. It uses the same deterministic event artifact, rolling state,
match-plan assessment, and bounded alert rules as the snapshot API.

This is accelerated historical replay delivery. It is not a licensed live
match feed.

## Contract

The endpoint is:

`/api/replays/{replay_id}/stream`

Every message includes:

- schema version;
- message kind;
- match and replay identifiers;
- monotonic sequence;
- match timestamp;
- server timestamp;
- typed payload.

The current message kinds are:

- `replay.frame`, containing the normalized event, rolling state, hypothesis
  status, and active tactical alerts;
- `replay.completed`, containing the final event count;
- `replay.heartbeat`, preserving an observable connection after completion.

Clients reconnect with `after_sequence`. Frames at or below the last applied
sequence are ignored, making reconnect delivery idempotent. Exact seeking,
single-event stepping, and initial recovery continue to use HTTP snapshots.

## Browser recovery validation

The local Coach View was started, paused, and resumed against the
Arsenal-Liverpool historical replay. During active playback the API process was
stopped deliberately:

1. The interface changed from `Streaming replay` to
   `Reconnecting evidence`.
2. The last applied event remained visible.
3. Play stayed active and Pause remained available.
4. After the API restarted, the client reconnected from its last sequence.
5. Ordered playback resumed without user action.
6. The browser console contained no warnings or errors.
7. The 1,280-pixel viewport had no horizontal overflow.

Reconnect delays use bounded exponential backoff from 500 milliseconds to
eight seconds.

## Local latency benchmark

The optimized stream was measured on the development machine over 20 frames
starting after replay sequence 1,500, with a five-event display stride and no
artificial interval:

| Measurement | Result |
|---|---:|
| Frames delivered | 20 |
| Sequence range | 1,501 to 1,596 |
| Strictly ordered | Yes |
| Total compute and delivery | 94.61 ms |
| Mean per frame | 4.73 ms |
| Delivery latency p50 | 0.28 ms |
| Delivery latency p95 | 0.47 ms |

Shared live state, possession summaries, hypothesis assessment, and alert
inputs are computed once per frame. The server yields after every send so
messages are flushed immediately even when the artificial interval is zero.

These numbers measure local replay computation and transport. They do not
include provider ingestion, internet transport, video inference, or a club
analyst's decision time.

## Next validation gate

1. Synchronize compatible event and video timelines.
2. Measure source-ingestion-to-alert latency with a real feed adapter.
3. Validate sustained alert-episode behavior across a complete replay.
