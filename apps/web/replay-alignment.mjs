function finiteNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function validatedAt(alignment, eventTimestamp) {
  if (
    alignment?.status !== "validated" ||
    alignment?.synchronized !== true
  ) {
    return false;
  }
  const timestamp = finiteNumber(eventTimestamp);
  const start = finiteNumber(alignment.event_start_s);
  const end = finiteNumber(alignment.event_end_s);
  return (
    timestamp !== null &&
    start !== null &&
    end !== null &&
    timestamp >= start &&
    timestamp <= end
  );
}

export function eventTimestampToVideo(alignment, eventTimestamp) {
  if (!validatedAt(alignment, eventTimestamp)) return null;
  const rate = finiteNumber(alignment.video_to_event_rate);
  const offset = finiteNumber(alignment.event_offset_s);
  const timestamp = finiteNumber(eventTimestamp);
  if (rate === null || rate <= 0 || offset === null || timestamp === null) {
    return null;
  }
  const videoTimestamp = (timestamp - offset) / rate;
  return videoTimestamp >= 0 ? videoTimestamp : null;
}

export function alignmentDisclosure(alignment, eventTimestamp) {
  if (alignment?.status === "validated" && alignment?.synchronized === true) {
    if (validatedAt(alignment, eventTimestamp)) {
      return {
        label: "Synchronized historical evidence",
        detail:
          "Video timing is validated within this anchored segment. This is not a live match feed.",
        state: "validated",
      };
    }
    return {
      label: "Outside synchronized segment",
      detail:
        "This event falls outside the validated video anchors, so the video has not been moved.",
      state: "withheld",
    };
  }
  const fallback =
    "No validated time alignment exists for these evidence sources.";
  const reason =
    typeof alignment?.reason === "string" && alignment.reason.trim()
      ? alignment.reason.trim()
      : fallback;
  const sentence = reason.endsWith(".") ? reason : `${reason}.`;
  return {
    label: "Separate evidence sources",
    detail: `${sentence} Neither source is a live match feed.`,
    state: "separate",
  };
}
