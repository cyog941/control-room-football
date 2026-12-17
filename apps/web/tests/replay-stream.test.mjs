import assert from "node:assert/strict";
import test from "node:test";

import {
  reconnectDelay,
  reduceReplayStream,
  replayStreamUrl,
} from "../replay-stream.mjs";

test("replay stream URL resumes after the last applied sequence", () => {
  const url = replayStreamUrl({
    location: { protocol: "http:", host: "127.0.0.1:8000" },
    runId: "arsenal-liverpool",
    profileRunId: "liverpool-profile",
    afterSequence: 1500,
    maxExposure: 0.2,
    hypothesisRoute: "set_piece",
    stride: 5,
    intervalMs: 500,
  });

  assert.equal(url.protocol, "ws:");
  assert.equal(
    url.pathname,
    "/api/replays/arsenal-liverpool/stream",
  );
  assert.equal(url.searchParams.get("after_sequence"), "1500");
  assert.equal(url.searchParams.get("profile_run_id"), "liverpool-profile");
  assert.equal(url.searchParams.get("route"), "set_piece");
  assert.equal(url.searchParams.get("stride"), "5");
  assert.equal(url.searchParams.get("interval_ms"), "500");
});

test("stream reducer accepts only newer replay frames", () => {
  const frame = {
    kind: "replay.frame",
    sequence: 12,
    payload: {
      state: { sequence: 12 },
      hypothesis_status: { sequence: 12 },
      alerts: [],
    },
  };

  assert.deepEqual(reduceReplayStream(11, frame), {
    action: "frame",
    sequence: 12,
    snapshot: frame.payload.state,
    monitored: frame.payload.hypothesis_status,
    alerts: [],
  });
  assert.deepEqual(reduceReplayStream(12, frame), {
    action: "ignored",
    sequence: 12,
  });
});

test("stream reducer separates completion and heartbeat messages", () => {
  assert.deepEqual(
    reduceReplayStream(12, {
      kind: "replay.completed",
      sequence: 20,
      payload: { event_count: 20 },
    }),
    { action: "completed", sequence: 12, eventCount: 20 },
  );
  assert.deepEqual(
    reduceReplayStream(12, {
      kind: "replay.heartbeat",
      sequence: 21,
      payload: { after_sequence: 19 },
    }),
    { action: "heartbeat", sequence: 12 },
  );
});

test("reconnect delay backs off without becoming operationally slow", () => {
  assert.deepEqual(
    [0, 1, 2, 3, 4, 5].map(reconnectDelay),
    [500, 1000, 2000, 4000, 8000, 8000],
  );
});
