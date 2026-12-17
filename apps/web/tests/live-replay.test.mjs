import assert from "node:assert/strict";
import test from "node:test";

import { liveReplayView } from "../live-replay.mjs";


test("live replay view keeps plan status and rolling threat readable", () => {
  const view = liveReplayView(
    {
      timestamp_s: 750.4,
      current_possession_team_name: "Arsenal",
      windows: [
        {
          minutes: 5,
          teams: [
            {
              team_name: "Arsenal",
              shot_count: 2,
              shot_xg: 0.3,
            },
            {
              team_name: "Liverpool",
              shot_count: 1,
              shot_xg: 0.1,
            },
          ],
        },
      ],
    },
    {
      hypothesis: {
        route: "set_piece",
        statement: "Set pieces can preserve threat inside the selected risk ceiling.",
      },
      assessment: {
        status: "pending",
        live_possession_count: 3,
        minimum_live_possessions: 5,
        reasons: ["minimum live sample not reached"],
      },
    },
    "Arsenal",
  );

  assert.equal(view.clock, "12:30");
  assert.equal(view.possession, "Arsenal in possession");
  assert.equal(view.statusLabel, "Testing the plan");
  assert.equal(view.statusClass, "pending");
  assert.equal(
    view.progress,
    "3 of 5 set-piece possessions observed",
  );
  assert.equal(
    view.review,
    "Two more completed possessions are required before judging the plan.",
  );
  assert.deepEqual(view.windows, [
    {
      label: "Last 5 min",
      ourThreat: "2 shots · 0.30 xG",
      opponentThreat: "1 shot · 0.10 xG",
    },
  ]);
});


test("weakened live hypothesis names the measured review reason", () => {
  const view = liveReplayView(
    {
      timestamp_s: 1_200,
      current_possession_team_name: "Liverpool",
      windows: [],
    },
    {
      hypothesis: {
        route: "box_access",
        statement: "Box access is the priority route.",
      },
      assessment: {
        status: "weakened",
        live_possession_count: 6,
        minimum_live_possessions: 5,
        reasons: ["danger after loss above the review threshold"],
      },
    },
    "Arsenal",
  );

  assert.equal(view.statusLabel, "Review the plan");
  assert.equal(view.statusClass, "weakened");
  assert.equal(
    view.progress,
    "6 box-access possessions observed · minimum review sample met",
  );
  assert.equal(
    view.review,
    "Danger after loss is above the review threshold.",
  );
  assert.equal(view.possession, "Liverpool in possession");
});
