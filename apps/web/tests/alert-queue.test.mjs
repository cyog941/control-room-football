import assert from "node:assert/strict";
import test from "node:test";

import { alertQueueView } from "../alert-queue.mjs";


test("alert queue hides dismissed evidence and keeps pinned review first", () => {
  const alerts = [
    {
      alert_id: "sterile:1",
      alert_type: "sterile_control",
      title: "Possession is not becoming threat",
      summary: "Six completed possessions produced no shot.",
      review_action: "Review whether circulation is moving the opponent.",
      priority: 60,
      confidence: 0.74,
      triggering_metric: "10m_shot_xg_per_possession",
      baseline: 0.01,
      current_value: 0,
      sample_size: 6,
      supporting_possession_ids: [10, 11, 12, 13, 14, 15],
      limitations: "Event-data shot output only.",
    },
    {
      alert_id: "transition:1",
      alert_type: "transition_exposure",
      title: "Transition exposure is above the plan limit",
      summary: "Danger after loss moved beyond the plan threshold.",
      review_action: "Review protection behind the attack.",
      priority: 90,
      confidence: 0.8,
      triggering_metric: "danger_after_loss_rate",
      baseline: 0.25,
      current_value: 0.4,
      sample_size: 5,
      supporting_possession_ids: [20, 21, 22, 23, 24],
      limitations: "Completed event-data possessions only.",
    },
  ];
  const decisions = [
    {
      alert_id: "sterile:1",
      status: "pinned",
      note: "Watch the left side.",
    },
    {
      alert_id: "transition:1",
      status: "dismissed",
      note: "",
    },
  ];

  const view = alertQueueView(alerts, decisions);

  assert.equal(view.visible, true);
  assert.equal(view.countLabel, "1 active review");
  assert.equal(view.items[0].alertId, "sterile:1");
  assert.equal(view.items[0].statusLabel, "Pinned");
  assert.equal(view.items[0].typeLabel, "Sterile control");
  assert.equal(
    view.items[0].evidence,
    "0.000 xG per possession · 0.010 review threshold · n=6",
  );
  assert.equal(view.items[0].note, "Watch the left side.");
});


test("empty alert queue communicates that no intervention is needed", () => {
  const view = alertQueueView([], []);

  assert.equal(view.visible, true);
  assert.equal(view.countLabel, "No active reviews");
  assert.equal(view.items.length, 0);
  assert.equal(
    view.emptyMessage,
    "No measured change currently requires staff review.",
  );
});


test("route-share evidence is expressed as a percentage", () => {
  const view = alertQueueView(
    [
      {
        alert_id: "route:1",
        alert_type: "progression_route_shift",
        title: "Opponent route changed",
        summary: "Circulation gained share.",
        review_action: "Review the supporting possessions.",
        priority: 80,
        confidence: 0.8,
        triggering_metric: "circulation_route_share",
        baseline: 1 / 3,
        current_value: 0.6,
        sample_size: 5,
        supporting_possession_ids: [21, 24, 32],
        limitations: "Event-data route proxy.",
      },
    ],
    [],
  );

  assert.equal(
    view.items[0].evidence,
    "60% recent · 33% earlier · n=5",
  );
});


test("neutralization evidence names xG per possession and its limit", () => {
  const view = alertQueueView(
    [
      {
        alert_id: "neutralization:1",
        alert_type: "neutralization_confirmation",
        title: "Opponent threat remains contained",
        summary: "Recent possessions stayed below the chance-quality limit.",
        review_action: "Keep the current defensive distances.",
        priority: 40,
        confidence: 0.75,
        triggering_metric: "opponent_xg_per_possession",
        baseline: 0.02,
        current_value: 0.008,
        sample_size: 6,
        supporting_possession_ids: [21, 22, 23, 24, 25, 26],
        limitations: "Completed event-data possessions only.",
      },
    ],
    [],
  );

  assert.equal(
    view.items[0].evidence,
    "0.008 xG per possession · 0.020 limit · n=6",
  );
});


test("defensive-action location evidence is expressed in metres", () => {
  const view = alertQueueView(
    [
      {
        alert_id: "block:1",
        alert_type: "defensive_block_change",
        title: "Opponent defensive-action zone has shifted",
        summary: "The median action location moved.",
        review_action: "Review whether the block height changed.",
        priority: 65,
        confidence: 0.75,
        triggering_metric: "opponent_defensive_action_x_m",
        baseline: 70,
        current_value: 50,
        sample_size: 6,
        supporting_possession_ids: [7, 8, 9, 10, 11, 12],
        limitations: "Same-half event-location proxy only.",
      },
    ],
    [],
  );

  assert.equal(
    view.items[0].evidence,
    "50.0 m recent median · 70.0 m earlier median · n=6",
  );
});
