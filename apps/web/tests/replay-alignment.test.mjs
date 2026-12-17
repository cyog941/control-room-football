import assert from "node:assert/strict";
import test from "node:test";

import {
  alignmentDisclosure,
  eventTimestampToVideo,
} from "../replay-alignment.mjs";

const validated = {
  status: "validated",
  synchronized: true,
  video_to_event_rate: 1,
  event_offset_s: -10,
  event_start_s: 0,
  event_end_s: 600,
  maximum_residual_s: 0.08,
};

test("validated alignment maps event clock into source-video time", () => {
  assert.equal(eventTimestampToVideo(validated, 300), 310);
  assert.equal(eventTimestampToVideo(validated, 700), null);
});

test("unvalidated evidence never produces a video seek", () => {
  assert.equal(
    eventTimestampToVideo(
      {
        ...validated,
        status: "unavailable",
        synchronized: false,
      },
      300,
    ),
    null,
  );
});

test("alignment disclosure distinguishes synchronized and separate evidence", () => {
  assert.deepEqual(alignmentDisclosure(validated, 300), {
    label: "Synchronized historical evidence",
    detail:
      "Video timing is validated within this anchored segment. This is not a live match feed.",
    state: "validated",
  });
  assert.deepEqual(alignmentDisclosure(validated, 700), {
    label: "Outside synchronized segment",
    detail:
      "This event falls outside the validated video anchors, so the video has not been moved.",
    state: "withheld",
  });
  assert.deepEqual(
    alignmentDisclosure(
      {
        status: "unavailable",
        synchronized: false,
        reason: "No validated time alignment exists for these evidence sources.",
      },
      300,
    ),
    {
      label: "Separate evidence sources",
      detail:
        "No validated time alignment exists for these evidence sources. Neither source is a live match feed.",
      state: "separate",
    },
  );
});
