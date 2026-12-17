import assert from "node:assert/strict";
import test from "node:test";

import { halftimeBriefView } from "../halftime-brief.mjs";

test("halftime brief presents approved evidence and dismissed disclosure", () => {
  const view = halftimeBriefView({
    approved_evidence_count: 1,
    dismissed_evidence_count: 1,
    sections: [
      {
        section_id: "possible_responses",
        title: "Possible responses",
        items: [
          {
            alert_id: "sterile:1",
            title: "Possession is not becoming threat",
            summary: "Five possessions have not produced a shot.",
            review_action: "Review occupation between the lines.",
            confidence: 0.8,
            supporting_possession_ids: [10, 11, 12, 13, 14],
            limitations: "Event-data evidence only.",
            decision_status: "confirmed",
            note: "Increase occupation between the lines.",
          },
        ],
      },
    ],
    limitations: "Historical event-replay brief.",
  });

  assert.equal(view.available, true);
  assert.equal(view.summaryLabel, "1 approved review");
  assert.equal(
    view.disclosure,
    "Analyst-approved evidence only · 1 dismissed review excluded",
  );
  assert.equal(view.sections[0].title, "Possible responses");
  assert.equal(view.sections[0].items[0].decisionLabel, "Confirmed");
  assert.equal(
    view.sections[0].items[0].evidence,
    "5 supporting possessions · 80% confidence",
  );
  assert.equal(
    view.sections[0].items[0].note,
    "Increase occupation between the lines.",
  );
});

test("halftime brief explains how to create the first approved item", () => {
  const view = halftimeBriefView({
    approved_evidence_count: 0,
    dismissed_evidence_count: 0,
    sections: [],
    limitations: "Historical event-replay brief.",
  });

  assert.equal(view.available, true);
  assert.equal(view.summaryLabel, "No approved evidence");
  assert.equal(
    view.emptyMessage,
    "Confirm or pin an alert to include it in the halftime brief.",
  );
  assert.equal(view.sections.length, 0);
});
