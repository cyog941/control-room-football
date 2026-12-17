import assert from "node:assert/strict";
import test from "node:test";

import * as intelligence from "../opponent-intelligence.mjs";

const {
  frontierViewModel,
  plotRoutePoint,
  routeLabel,
  selectLeakageSafeReplayPair,
} = intelligence;


test("hypothesis view explains the plan and the evidence that would weaken it", () => {
  assert.equal(typeof intelligence.hypothesisViewModel, "function");

  const view = intelligence.hypothesisViewModel({
    status: "draft",
    route: "set_piece",
    statement:
      "Set-piece possessions should offer the strongest sustainable attacking return.",
    evidence: {
      sample_size: 8,
      estimated_xg_potential: 0.05,
      estimated_defensive_exposure: 0.14,
    },
    falsifier: {
      minimum_live_possessions: 5,
      maximum_danger_after_loss_rate: 0.15,
      minimum_shot_rate: 0.15,
    },
  });

  assert.deepEqual(view, {
    available: true,
    statusLabel: "Draft · analyst review required",
    statement:
      "Set-piece possessions should offer the strongest sustainable attacking return.",
    evidence:
      "8 sampled possessions · 0.050 estimated xG potential · 14% exposure",
    falsifier:
      "After 5 live set-piece possessions, review the plan if danger after loss exceeds 15% or shot rate falls below 15%.",
  });
});


test("hypothesis options expose route, threat, and defensive exposure", () => {
  assert.equal(typeof intelligence.hypothesisOptionLabel, "function");
  assert.equal(
    intelligence.hypothesisOptionLabel({
      route: "box_access",
      evidence: {
        estimated_xg_potential: 0.079,
        estimated_defensive_exposure: 0.17,
      },
    }),
    "Box access · 0.079 xG potential · 17% exposure",
  );
});


test("route labels use concise football language", () => {
  assert.equal(routeLabel("box_access"), "Box access");
  assert.equal(routeLabel("direct_progression"), "Direct progression");
  assert.equal(routeLabel("unknown"), "Unknown route");
});

test("opponent sample label exposes multi-match coverage", () => {
  assert.equal(typeof intelligence.opponentSampleLabel, "function");
  assert.equal(
    intelligence.opponentSampleLabel({
      mode: "opponent_profile",
      match_count: 2,
      contributing_teams: ["Arsenal"],
      opponent: "Liverpool",
    }),
    "2 matches · Arsenal sample · against Liverpool",
  );
  assert.equal(
    intelligence.opponentSampleLabel({
      mode: "event_data_analysis",
      focus_team: "Arsenal",
      opponent: "Liverpool",
    }),
    "Arsenal against Liverpool",
  );
});

test("replay selection uses only a chronologically earlier non-overlapping profile", () => {
  assert.equal(typeof selectLeakageSafeReplayPair, "function");
  const selected = selectLeakageSafeReplayPair([
    {
      run_id: "profile-with-target",
      mode: "opponent_profile",
      opponent: "Liverpool",
      match_ids: ["earlier", "target"],
      latest_source_match_date: "2004-04-09",
    },
    {
      run_id: "profile-before-target",
      mode: "opponent_profile",
      opponent: "Liverpool",
      match_ids: ["earlier"],
      latest_source_match_date: "2003-10-04",
    },
    {
      run_id: "target-replay",
      mode: "event_data_analysis",
      match_id: "target",
      match_date: "2004-04-09",
      opponent: "Liverpool",
    },
  ]);

  assert.equal(selected.profile.run_id, "profile-before-target");
  assert.equal(selected.replay.run_id, "target-replay");
});

test("replay selection withholds profiles built after the replay", () => {
  const selected = selectLeakageSafeReplayPair([
    {
      run_id: "future-profile",
      mode: "opponent_profile",
      opponent: "Liverpool",
      match_ids: ["future"],
      latest_source_match_date: "2005-01-01",
    },
    {
      run_id: "target-replay",
      mode: "event_data_analysis",
      match_id: "target",
      match_date: "2004-04-09",
      opponent: "Liverpool",
    },
  ]);

  assert.equal(selected, null);
});


test("frontier view selects the strongest efficient route without hiding risk", () => {
  const view = frontierViewModel([
    {
      route: "box_access",
      on_frontier: true,
      sample_size: 21,
      mean_estimated_xg_potential: 0.08,
      mean_defensive_exposure_probability: 0.18,
      observed_shot_rate: 0.38,
      observed_danger_after_loss_rate: 0.05,
    },
    {
      route: "direct_progression",
      on_frontier: false,
      sample_size: 15,
      mean_estimated_xg_potential: 0.01,
      mean_defensive_exposure_probability: 0.2,
      observed_shot_rate: 0,
      observed_danger_after_loss_rate: 0.2,
    },
  ]);

  assert.equal(view.available, true);
  assert.equal(view.priorityRoute, "Box access");
  assert.equal(view.estimatedXgPotential, "0.080");
  assert.equal(view.defensiveExposure, "18%");
  assert.equal(view.observedEvidence, "38% shot rate · 5% danger after loss · n=21");
});

test("risk ceiling selects the strongest efficient route inside the limit", () => {
  const view = frontierViewModel(
    [
      {
        route: "box_access",
        on_frontier: true,
        sample_size: 21,
        mean_estimated_xg_potential: 0.08,
        mean_defensive_exposure_probability: 0.18,
        observed_shot_rate: 0.38,
        observed_danger_after_loss_rate: 0.05,
      },
      {
        route: "set_piece",
        on_frontier: true,
        sample_size: 8,
        mean_estimated_xg_potential: 0.052,
        mean_defensive_exposure_probability: 0.15,
        observed_shot_rate: 0.25,
        observed_danger_after_loss_rate: 0,
      },
      {
        route: "direct_progression",
        on_frontier: false,
        sample_size: 15,
        mean_estimated_xg_potential: 0.06,
        mean_defensive_exposure_probability: 0.14,
        observed_shot_rate: 0.2,
        observed_danger_after_loss_rate: 0.2,
      },
    ],
    { maxExposure: 0.15 },
  );

  assert.equal(view.available, true);
  assert.equal(view.priorityRoute, "Set piece");
  assert.equal(view.estimatedXgPotential, "0.052");
  assert.equal(view.defensiveExposure, "15%");
});


test("route plot keeps risk horizontal and attacking potential vertical", () => {
  const point = plotRoutePoint(
    {
      mean_estimated_xg_potential: 0.05,
      mean_defensive_exposure_probability: 0.2,
    },
    {
      width: 500,
      height: 280,
      padding: 40,
      maxPotential: 0.1,
      maxExposure: 0.4,
    },
  );

  assert.equal(point.x, 250);
  assert.equal(point.y, 140);
});
