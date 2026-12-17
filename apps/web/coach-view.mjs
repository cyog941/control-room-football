const statePresentation = {
  threat: { label: "Threat", className: "threat" },
  opportunity: { label: "Opportunity", className: "opportunity" },
  balanced: { label: "Balanced", className: "balanced" },
  no_reliable_view: { label: "No reliable view", className: "withheld" },
};

const evidencePresentation = {
  strong: "Strong evidence",
  limited: "Limited evidence",
  insufficient: "Insufficient evidence",
};


export function formatTime(seconds) {
  const safe = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  const minutes = Math.floor(safe / 60);
  const remaining = safe - minutes * 60;
  return `${String(minutes).padStart(2, "0")}:${remaining.toFixed(2).padStart(5, "0")}`;
}


export function nearestByTime(rows, timestamp, maxDistance = Number.POSITIVE_INFINITY) {
  if (!Array.isArray(rows) || rows.length === 0) return null;
  const safeTimestamp = Number.isFinite(timestamp) ? timestamp : 0;
  let nearest = rows[0];
  let distance = Math.abs(Number(rows[0].timestamp_s) - safeTimestamp);
  for (const row of rows) {
    const candidate = Math.abs(Number(row.timestamp_s) - safeTimestamp);
    if (candidate < distance) {
      nearest = row;
      distance = candidate;
    }
  }
  return distance <= maxDistance ? nearest : null;
}


export function selectDefaultReplay(runs) {
  if (!Array.isArray(runs) || runs.length === 0) return null;
  return (
    runs.find(
      (run) =>
        run?.status === "completed" &&
        Number(run?.frames_usable) > 0 &&
        run?.mapping_validation === "passed" &&
        run?.team_validation === "passed" &&
        run?.spatial_validation === "passed",
    ) ??
    runs.find((run) => run?.status === "completed") ??
    runs[0]
  );
}


export function coachReplayOptions(runs) {
  if (!Array.isArray(runs) || runs.length === 0) return [];
  const validatedTracking = runs.filter(
    (run) =>
      run?.status === "completed" &&
      run?.mapping_validation === "passed" &&
      run?.team_validation === "passed",
  );
  return validatedTracking.length > 0 ? validatedTracking : runs;
}


export function replayOptionLabel(run, index) {
  const matchId =
    typeof run?.match_id === "string" && run.match_id.trim()
      ? run.match_id.trim()
      : `Validation replay ${index + 1}`;
  if (run?.spatial_validation === "passed") {
    return `${matchId} · Tactical evidence validated`;
  }
  if (run?.spatial_validation === "failed") {
    return `${matchId} · Tactical evidence withheld`;
  }
  if (
    run?.mapping_validation === "passed" &&
    run?.team_validation === "passed"
  ) {
    return `${matchId} · Tracking validated`;
  }
  if (run?.mapping_validation === "passed") {
    return `${matchId} · Pitch mapping validated`;
  }
  return `${matchId} · Research validation pending`;
}


export function calibrationEvidenceLabel(quality) {
  if (quality?.calibration_source === "pitch_keypoints") {
    return "Direct pitch fit";
  }
  if (quality?.calibration_source === "temporal_flow") {
    const age = Math.max(1, Number(quality.calibration_age_frames) || 1);
    const unit = age === 1 ? "frame" : "frames";
    return `Motion-verified · ${age} ${unit} from direct fit`;
  }
  if (quality?.calibration_source === "external_homography") {
    return "Professional ground homography";
  }
  return "Camera map unavailable";
}


export function mappingValidationLabel(
  status,
  teamStatus = "unvalidated",
  spatialStatus = "unvalidated",
) {
  if (status === "passed" && teamStatus === "passed") {
    if (spatialStatus === "passed") {
      return "Spatial evidence validated · SoccerNet";
    }
    if (spatialStatus === "failed") {
      return "Pitch + teams validated · spatial benchmark failed";
    }
    return "Pitch + teams validated · spatial benchmark required";
  }
  if (status === "passed") return "Pitch validated · team benchmark required";
  if (status === "failed") return "Professional mapping benchmark failed";
  return "Professional mapping benchmark required";
}


export function coachViewModel(insight) {
  const presentation =
    statePresentation[insight?.state] ?? statePresentation.no_reliable_view;
  const monitorOnly = insight?.review_mode === "monitor";
  const withheld =
    insight?.state === "no_reliable_view" ||
    insight?.review_mode === "withheld";
  const actionable = !withheld && !monitorOnly;
  const reviewVisible = actionable || monitorOnly;
  return {
    stateLabel: presentation.label,
    stateClass: presentation.className,
    headline: insight?.headline ?? "No replay evidence loaded",
    explanation:
      insight?.explanation ?? "Select a replay to review the current situation.",
    suggestedReview:
      reviewVisible && insight?.suggested_review
        ? insight.suggested_review
        : "No tactical review published",
    tradeoff:
      reviewVisible && insight?.tradeoff
        ? insight.tradeoff
        : "No structural trade-off published",
    evidenceLabel:
      evidencePresentation[insight?.evidence_strength] ??
      evidencePresentation.insufficient,
    actionable,
    monitorOnly,
    reviewVisible,
    reviewLabel: monitorOnly ? "Monitor" : "Suggested review",
  };
}
