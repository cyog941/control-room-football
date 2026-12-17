const stateViews = {
  sustainable_opportunity: {
    value: "Sustainable attacking window",
    tone: "opportunity",
  },
  structural_risk: {
    value: "Attacking structure at risk",
    tone: "threat",
  },
  recovery: {
    value: "Defensive structure recovering",
    tone: "balanced",
  },
  stable: {
    value: "Structure holding",
    tone: "balanced",
  },
};

function percentage(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${Math.round(numeric * 100)}%` : "—";
}

const unavailableDetails = {
  pitch_mapping_not_validated:
    "Professional pitch-mapping validation has not passed",
  team_separation_not_validated:
    "Professional team-separation validation has not passed",
  spatial_model_not_validated:
    "Model-to-reference spatial validation has not passed",
};

export function spatialTrendView(payload) {
  const valid = Math.max(0, Number(payload?.valid_state_count) || 0);
  const required = Math.max(1, Number(payload?.required_state_count) || 25);
  if (payload?.status !== "available" || !payload?.trend) {
    const validationDetail = unavailableDetails[payload?.reason];
    return {
      value: "Withheld",
      detail:
        validationDetail ??
        `${valid} of ${required} ball-linked states · ` +
          "more video evidence required",
      tone: "withheld",
    };
  }
  const trend = payload.trend;
  const state = stateViews[trend.state] ?? {
    value: "Measured spatial trend",
    tone: "balanced",
  };
  return {
    ...state,
    detail:
      `Attack ${percentage(trend.recent_attack_potential)} · ` +
      `stability ${percentage(trend.recent_defensive_stability)} · ` +
      `combined ${percentage(trend.recent_sustainable_threat)}`,
  };
}
