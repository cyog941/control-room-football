function decimal(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : "Unavailable";
}

function percentage(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "Unavailable";
}

export function modelEvidenceView(report) {
  const logistic = report.logistic_test ?? {};
  const heuristic = report.heuristic_test ?? {};
  const testMatches = Array.isArray(report.test_match_ids)
    ? report.test_match_ids.length
    : 0;
  const sampleSize = Number(logistic.sample_size) || 0;
  return {
    selectedLabel:
      report.selected_model === "logistic"
        ? "Logistic baseline retained"
        : "Transparent heuristic retained",
    coverage:
      `${testMatches} test ${testMatches === 1 ? "match" : "matches"} · ` +
      `${sampleSize} possessions`,
    selection:
      report.selection_basis === "validation_brier_score"
        ? "Selected on validation Brier score"
        : "Selection basis unavailable",
    rows: [
      {
        metric: "Brier score",
        logistic: decimal(logistic.brier_score),
        heuristic: decimal(heuristic.brier_score),
        preference: "Lower is better",
      },
      {
        metric: "ROC-AUC",
        logistic: decimal(logistic.roc_auc),
        heuristic: decimal(heuristic.roc_auc),
        preference: "Higher is better",
      },
      {
        metric: "PR-AUC",
        logistic: decimal(logistic.pr_auc),
        heuristic: decimal(heuristic.pr_auc),
        preference: "Higher is better",
      },
      {
        metric: "Calibration error",
        logistic: decimal(logistic.calibration_error),
        heuristic: decimal(heuristic.calibration_error),
        preference: "Lower is better",
      },
      {
        metric: "Recall at 10% alert budget",
        logistic: percentage(logistic.recall_at_10pct_alert_budget),
        heuristic: percentage(heuristic.recall_at_10pct_alert_budget),
        preference: "Higher is better",
      },
    ],
    reliability: Array.isArray(logistic.reliability_bins)
      ? logistic.reliability_bins.map((bin) => ({
          predicted: percentage(bin.mean_probability),
          observed: percentage(bin.observed_rate),
          sample: `n=${Number(bin.sample_size) || 0}`,
        }))
      : [],
  };
}
