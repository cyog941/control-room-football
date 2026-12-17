const typeLabels = {
  progression_route_shift: "Progression route shift",
  press_bypass: "Press bypass",
  sterile_control: "Sterile control",
  transition_exposure: "Transition exposure",
  key_player_involvement_shift: "Key-player involvement",
  defensive_block_change: "Defensive-block change",
  neutralization_confirmation: "Neutralization",
  set_piece_pattern_shift: "Set-piece pattern",
};

function finiteNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : 0;
}

function evidenceLabel(alert) {
  if (alert.triggering_metric === "10m_shot_xg_per_possession") {
    return (
      `${finiteNumber(alert.current_value).toFixed(3)} xG per possession · ` +
      `${finiteNumber(alert.baseline).toFixed(3)} review threshold · ` +
      `n=${Math.max(0, Math.round(finiteNumber(alert.sample_size)))}`
    );
  }
  if (alert.triggering_metric.endsWith("_xg_per_possession")) {
    return (
      `${finiteNumber(alert.current_value).toFixed(3)} xG per possession · ` +
      `${finiteNumber(alert.baseline).toFixed(3)} limit · ` +
      `n=${Math.max(0, Math.round(finiteNumber(alert.sample_size)))}`
    );
  }
  if (alert.triggering_metric.endsWith("_x_m")) {
    return (
      `${finiteNumber(alert.current_value).toFixed(1)} m recent median · ` +
      `${finiteNumber(alert.baseline).toFixed(1)} m earlier median · ` +
      `n=${Math.max(0, Math.round(finiteNumber(alert.sample_size)))}`
    );
  }
  if (alert.triggering_metric.endsWith("_share")) {
    return (
      `${Math.round(finiteNumber(alert.current_value) * 100)}% recent · ` +
      `${Math.round(finiteNumber(alert.baseline) * 100)}% earlier · ` +
      `n=${Math.max(0, Math.round(finiteNumber(alert.sample_size)))}`
    );
  }
  if (alert.triggering_metric.endsWith("_rate")) {
    return (
      `${Math.round(finiteNumber(alert.current_value) * 100)}% current · ` +
      `${Math.round(finiteNumber(alert.baseline) * 100)}% review threshold · ` +
      `n=${Math.max(0, Math.round(finiteNumber(alert.sample_size)))}`
    );
  }
  return (
    `${finiteNumber(alert.current_value).toFixed(3)} current · ` +
    `${finiteNumber(alert.baseline).toFixed(3)} review threshold · ` +
    `n=${Math.max(0, Math.round(finiteNumber(alert.sample_size)))}`
  );
}

export function alertQueueView(alerts, decisions) {
  const decisionByAlert = new Map(
    (decisions ?? []).map((decision) => [decision.alert_id, decision]),
  );
  const items = (alerts ?? [])
    .filter(
      (alert) => decisionByAlert.get(alert.alert_id)?.status !== "dismissed",
    )
    .map((alert) => {
      const decision = decisionByAlert.get(alert.alert_id);
      const statusLabel = {
        confirmed: "Confirmed",
        pinned: "Pinned",
      }[decision?.status] ?? "Needs review";
      return {
        alertId: alert.alert_id,
        typeLabel: typeLabels[alert.alert_type] ?? "Tactical review",
        statusLabel,
        statusClass: decision?.status ?? "active",
        title: alert.title,
        summary: alert.summary,
        reviewAction: alert.review_action,
        evidence: evidenceLabel(alert),
        supportingPossessions:
          `Possessions ${(alert.supporting_possession_ids ?? []).join(", ")}`,
        limitations: alert.limitations,
        note: decision?.note ?? "",
        priority: finiteNumber(alert.priority),
      };
    })
    .sort((left, right) => {
      const leftPinned = left.statusClass === "pinned" ? 1 : 0;
      const rightPinned = right.statusClass === "pinned" ? 1 : 0;
      return rightPinned - leftPinned || right.priority - left.priority;
    });

  return {
    visible: true,
    countLabel:
      items.length === 0
        ? "No active reviews"
        : `${items.length} active review${items.length === 1 ? "" : "s"}`,
    emptyMessage:
      items.length === 0
        ? "No measured change currently requires staff review."
        : "",
    items,
  };
}
