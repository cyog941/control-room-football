function countLabel(count, singular, plural) {
  return `${count} ${count === 1 ? singular : plural}`;
}

function itemView(item) {
  const possessions = Array.isArray(item.supporting_possession_ids)
    ? item.supporting_possession_ids
    : [];
  const confidence = Math.round(Number(item.confidence ?? 0) * 100);
  return {
    alertId: item.alert_id,
    title: item.title,
    summary: item.summary,
    reviewAction: item.review_action,
    decisionLabel:
      item.decision_status === "pinned" ? "Pinned" : "Confirmed",
    evidence:
      `${countLabel(
        possessions.length,
        "supporting possession",
        "supporting possessions",
      )} · ${confidence}% confidence`,
    possessionLabel:
      possessions.length > 0
        ? `Possessions ${possessions.join(", ")}`
        : "No supporting possession identifiers",
    limitations: item.limitations,
    note: item.note ?? "",
  };
}

export function halftimeBriefView(brief) {
  const approved = Math.max(
    0,
    Number(brief?.approved_evidence_count ?? 0),
  );
  const dismissed = Math.max(
    0,
    Number(brief?.dismissed_evidence_count ?? 0),
  );
  const sections = (brief?.sections ?? []).map((section) => ({
    sectionId: section.section_id,
    title: section.title,
    items: (section.items ?? []).map(itemView),
  }));
  const disclosure =
    dismissed > 0
      ? `Analyst-approved evidence only · ${countLabel(
        dismissed,
        "dismissed review",
        "dismissed reviews",
      )} excluded`
      : "Analyst-approved evidence only";

  return {
    available: true,
    summaryLabel:
      approved === 0
        ? "No approved evidence"
        : countLabel(approved, "approved review", "approved reviews"),
    disclosure,
    emptyMessage:
      approved === 0
        ? "Confirm or pin an alert to include it in the halftime brief."
        : "",
    sections,
    limitations: brief?.limitations ?? "",
  };
}
