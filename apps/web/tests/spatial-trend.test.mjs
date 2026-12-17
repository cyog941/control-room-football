import assert from "node:assert/strict";
import test from "node:test";

import { spatialTrendView } from "../spatial-trend.mjs";

test("unavailable spatial trend names the evidence shortfall", () => {
  const view = spatialTrendView({
    status: "unavailable",
    valid_state_count: 1,
    required_state_count: 25,
    trend: null,
  });

  assert.deepEqual(view, {
    value: "Withheld",
    detail: "1 of 25 ball-linked states · more video evidence required",
    tone: "withheld",
  });
});

test("failed spatial validation is not presented as a sample-size issue", () => {
  const view = spatialTrendView({
    status: "unavailable",
    reason: "spatial_model_not_validated",
    valid_state_count: 0,
    required_state_count: 25,
    trend: null,
  });

  assert.deepEqual(view, {
    value: "Withheld",
    detail: "Model-to-reference spatial validation has not passed",
    tone: "withheld",
  });
});

test("available spatial trend pairs attacking threat with structure", () => {
  const view = spatialTrendView({
    status: "available",
    valid_state_count: 30,
    required_state_count: 25,
    trend: {
      state: "sustainable_opportunity",
      recent_attack_potential: 0.52,
      recent_defensive_stability: 0.81,
      recent_sustainable_threat: 0.42,
    },
  });

  assert.deepEqual(view, {
    value: "Sustainable attacking window",
    detail: "Attack 52% · stability 81% · combined 42%",
    tone: "opportunity",
  });
});
