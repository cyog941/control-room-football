import { routeLabel } from "./opponent-intelligence.mjs";


function finiteNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : 0;
}

function formatClock(timestamp) {
  const seconds = Math.max(0, Math.floor(finiteNumber(timestamp)));
  const minute = Math.floor(seconds / 60);
  return `${String(minute).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

function threatLabel(metrics) {
  const shots = Math.max(0, Math.round(finiteNumber(metrics?.shot_count)));
  const shotLabel = shots === 1 ? "shot" : "shots";
  return `${shots} ${shotLabel} · ${finiteNumber(metrics?.shot_xg).toFixed(2)} xG`;
}

function pendingReview(remaining) {
  if (remaining === 1) {
    return "One more completed possession is required before judging the plan.";
  }
  if (remaining === 2) {
    return "Two more completed possessions are required before judging the plan.";
  }
  return `${remaining} more completed possessions are required before judging the plan.`;
}

function sentenceCase(value) {
  if (!value) return "The live evidence requires analyst review.";
  if (value === "danger after loss above the review threshold") {
    return "Danger after loss is above the review threshold.";
  }
  if (value === "shot rate below the review threshold") {
    return "Shot rate is below the review threshold.";
  }
  return `${value.charAt(0).toUpperCase()}${value.slice(1)}.`;
}

export function liveReplayView(snapshot, monitored, focusTeamName) {
  const assessment = monitored.assessment;
  const liveCount = Math.max(
    0,
    Math.round(finiteNumber(assessment.live_possession_count)),
  );
  const minimum = Math.max(
    1,
    Math.round(finiteNumber(assessment.minimum_live_possessions)),
  );
  const remaining = Math.max(0, minimum - liveCount);
  const status = assessment.status;
  const statusLabel = {
    pending: "Testing the plan",
    supported: "Plan holding in live sample",
    weakened: "Review the plan",
  }[status] ?? "Evidence unavailable";
  const review =
    status === "pending"
      ? pendingReview(remaining)
      : status === "supported"
        ? "The route remains inside both live review thresholds."
        : sentenceCase(assessment.reasons?.[0]);
  const route = routeLabel(monitored.hypothesis.route)
    .toLowerCase()
    .replaceAll(" ", "-");

  return {
    clock: formatClock(snapshot.timestamp_s),
    possession: `${snapshot.current_possession_team_name} in possession`,
    statusLabel,
    statusClass: status,
    statement: monitored.hypothesis.statement,
    progress:
      liveCount < minimum
        ? `${liveCount} of ${minimum} ${route} possessions observed`
        : `${liveCount} ${route} possessions observed · minimum review sample met`,
    review,
    windows: (snapshot.windows ?? []).map((window) => {
      const ourMetrics = (window.teams ?? []).find(
        (team) => team.team_name === focusTeamName,
      );
      const opponentMetrics = (window.teams ?? []).find(
        (team) => team.team_name !== focusTeamName,
      );
      return {
        label: `Last ${window.minutes} min`,
        ourThreat: threatLabel(ourMetrics),
        opponentThreat: threatLabel(opponentMetrics),
      };
    }),
  };
}
