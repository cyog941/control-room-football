import assert from "node:assert/strict";
import test from "node:test";

import * as evidence from "../model-evidence.mjs";


test("model evidence compares held-out probabilities without tactical prose", () => {
  assert.equal(typeof evidence.modelEvidenceView, "function");

  const view = evidence.modelEvidenceView({
    selected_model: "logistic",
    selection_basis: "validation_brier_score",
    train_match_ids: ["m1", "m2"],
    validation_match_ids: ["m3"],
    test_match_ids: ["m4", "m5"],
    logistic_test: {
      sample_size: 414,
      brier_score: 0.1126,
      roc_auc: 0.6579,
      pr_auc: 0.2382,
      calibration_error: 0.0069,
      recall_at_10pct_alert_budget: 0.2321,
      reliability_bins: [
        {
          mean_probability: 0.067,
          observed_rate: 0.066,
          sample_size: 137,
        },
      ],
    },
    heuristic_test: {
      sample_size: 414,
      brier_score: 0.1255,
      roc_auc: 0.4673,
      pr_auc: 0.134,
      calibration_error: 0.0774,
      recall_at_10pct_alert_budget: 0.125,
      reliability_bins: [],
    },
  });

  assert.equal(view.selectedLabel, "Logistic baseline retained");
  assert.equal(view.coverage, "2 test matches · 414 possessions");
  assert.deepEqual(view.rows[0], {
    metric: "Brier score",
    logistic: "0.113",
    heuristic: "0.126",
    preference: "Lower is better",
  });
  assert.deepEqual(view.rows[4], {
    metric: "Recall at 10% alert budget",
    logistic: "23.2%",
    heuristic: "12.5%",
    preference: "Higher is better",
  });
  assert.deepEqual(view.reliability[0], {
    predicted: "6.7%",
    observed: "6.6%",
    sample: "n=137",
  });
});
