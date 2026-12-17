const routeLabels = {
  box_access: "Box access",
  circulation: "Circulation",
  direct_progression: "Direct progression",
  final_third_attack: "Final-third attack",
  set_piece: "Set piece",
};

function finiteNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : 0;
}

function percentage(value) {
  return `${Math.round(finiteNumber(value) * 100)}%`;
}

export function routeLabel(route) {
  return routeLabels[route] ?? "Unknown route";
}

export function hypothesisViewModel(hypothesis) {
  const sampleSize = Math.max(
    0,
    Math.round(finiteNumber(hypothesis.evidence.sample_size)),
  );
  const liveSample = Math.max(
    0,
    Math.round(finiteNumber(hypothesis.falsifier.minimum_live_possessions)),
  );
  const route = routeLabel(hypothesis.route)
    .toLowerCase()
    .replaceAll(" ", "-");

  return {
    available: true,
    statusLabel: "Draft · analyst review required",
    statement: hypothesis.statement,
    evidence:
      `${sampleSize} sampled possessions · ` +
      `${finiteNumber(hypothesis.evidence.estimated_xg_potential).toFixed(3)} estimated xG potential · ` +
      `${percentage(hypothesis.evidence.estimated_defensive_exposure)} exposure`,
    falsifier:
      `After ${liveSample} live ${route} possessions, review the plan if ` +
      `danger after loss exceeds ${percentage(hypothesis.falsifier.maximum_danger_after_loss_rate)} ` +
      `or shot rate falls below ${percentage(hypothesis.falsifier.minimum_shot_rate)}.`,
  };
}

export function hypothesisOptionLabel(hypothesis) {
  return (
    `${routeLabel(hypothesis.route)} · ` +
    `${finiteNumber(hypothesis.evidence?.estimated_xg_potential).toFixed(3)} xG potential · ` +
    `${percentage(hypothesis.evidence?.estimated_defensive_exposure)} exposure`
  );
}

export function opponentSampleLabel(run) {
  if (run.mode !== "opponent_profile") {
    return `${run.focus_team} against ${run.opponent}`;
  }
  const matchCount = Math.max(0, Math.round(finiteNumber(run.match_count)));
  const teams = Array.isArray(run.contributing_teams)
    ? run.contributing_teams.join(", ")
    : "Opponent";
  return `${matchCount} matches · ${teams} sample · against ${run.opponent}`;
}

function matchDateValue(value) {
  if (typeof value !== "string") return null;
  const parsed = Date.parse(`${value}T00:00:00Z`);
  return Number.isFinite(parsed) ? parsed : null;
}

export function selectLeakageSafeReplayPair(runs) {
  if (!Array.isArray(runs)) return null;
  const profiles = runs
    .filter((run) => run?.mode === "opponent_profile")
    .map((profile) => ({
      profile,
      cutoff: matchDateValue(profile.latest_source_match_date),
    }))
    .filter((item) => item.cutoff != null)
    .sort((left, right) => right.cutoff - left.cutoff);
  const replays = runs.filter(
    (run) =>
      run?.mode === "event_data_analysis" &&
      matchDateValue(run.match_date) != null,
  );

  for (const { profile, cutoff } of profiles) {
    const sourceMatchIds = new Set(
      Array.isArray(profile.match_ids) ? profile.match_ids : [],
    );
    const eligible = replays
      .filter((replay) => {
        const replayDate = matchDateValue(replay.match_date);
        return (
          replay.opponent === profile.opponent &&
          !sourceMatchIds.has(replay.match_id) &&
          replayDate > cutoff
        );
      })
      .sort(
        (left, right) =>
          matchDateValue(left.match_date) - matchDateValue(right.match_date),
      );
    if (eligible.length) {
      return { profile, replay: eligible[0] };
    }
  }
  return null;
}

export function frontierViewModel(rows, options = {}) {
  if (!Array.isArray(rows) || rows.length === 0) {
    return {
      available: false,
      priorityRoute: "No route evidence",
      estimatedXgPotential: "Withheld",
      defensiveExposure: "Withheld",
      observedEvidence: "No opponent-specific sample is available.",
    };
  }

  const maxExposure = Number.isFinite(options.maxExposure)
    ? options.maxExposure
    : Number.POSITIVE_INFINITY;
  const candidates = rows.filter(
    (row) =>
      row.on_frontier &&
      finiteNumber(row.mean_defensive_exposure_probability) <= maxExposure,
  );
  const priority = (candidates.length ? candidates : rows)
    .slice()
    .sort(
      (left, right) =>
        finiteNumber(right.mean_estimated_xg_potential) -
        finiteNumber(left.mean_estimated_xg_potential),
    )[0];

  return {
    available: true,
    priorityRoute: routeLabel(priority.route),
    estimatedXgPotential: finiteNumber(
      priority.mean_estimated_xg_potential,
    ).toFixed(3),
    defensiveExposure: percentage(
      priority.mean_defensive_exposure_probability,
    ),
    observedEvidence:
      `${percentage(priority.observed_shot_rate)} shot rate · ` +
      `${percentage(priority.observed_danger_after_loss_rate)} danger after loss · ` +
      `n=${Math.max(0, Math.round(finiteNumber(priority.sample_size)))}`,
    priority,
  };
}

export function plotRoutePoint(profile, scale) {
  const plotWidth = Math.max(0, scale.width - scale.padding * 2);
  const plotHeight = Math.max(0, scale.height - scale.padding * 2);
  const exposure = Math.max(
    0,
    Math.min(
      1,
      finiteNumber(profile.mean_defensive_exposure_probability) /
        scale.maxExposure,
    ),
  );
  const potential = Math.max(
    0,
    Math.min(
      1,
      finiteNumber(profile.mean_estimated_xg_potential) /
        scale.maxPotential,
    ),
  );
  return {
    x: Math.round(scale.padding + exposure * plotWidth),
    y: Math.round(scale.height - scale.padding - potential * plotHeight),
  };
}
