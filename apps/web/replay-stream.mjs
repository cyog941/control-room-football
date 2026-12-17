export function replayStreamUrl({
  location,
  runId,
  profileRunId,
  afterSequence,
  maxExposure,
  hypothesisRoute,
  stride = 5,
  intervalMs = 500,
}) {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const url = new URL(
    `/api/replays/${encodeURIComponent(runId)}/stream`,
    `${protocol}//${location.host}`,
  );
  url.searchParams.set("profile_run_id", profileRunId);
  url.searchParams.set("after_sequence", String(afterSequence));
  url.searchParams.set("max_exposure", Number(maxExposure).toFixed(2));
  if (hypothesisRoute) {
    url.searchParams.set("route", hypothesisRoute);
  }
  url.searchParams.set("stride", String(stride));
  url.searchParams.set("interval_ms", String(intervalMs));
  return url;
}

export function reduceReplayStream(lastSequence, envelope) {
  if (envelope?.kind === "replay.completed") {
    return {
      action: "completed",
      sequence: lastSequence,
      eventCount: Number(envelope.payload?.event_count ?? 0),
    };
  }
  if (envelope?.kind === "replay.heartbeat") {
    return { action: "heartbeat", sequence: lastSequence };
  }
  const sequence = Number(envelope?.sequence);
  if (
    envelope?.kind !== "replay.frame" ||
    !Number.isInteger(sequence) ||
    sequence <= lastSequence
  ) {
    return { action: "ignored", sequence: lastSequence };
  }
  return {
    action: "frame",
    sequence,
    snapshot: envelope.payload?.state,
    monitored: envelope.payload?.hypothesis_status,
    alerts: envelope.payload?.alerts ?? [],
  };
}

export function reconnectDelay(attempt) {
  const exponent = Math.max(0, Math.floor(Number(attempt) || 0));
  return Math.min(8_000, 500 * 2 ** exponent);
}
