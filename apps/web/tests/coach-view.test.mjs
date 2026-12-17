import assert from "node:assert/strict";
import test from "node:test";

import {
  calibrationEvidenceLabel,
  coachReplayOptions,
  coachViewModel,
  formatTime,
  mappingValidationLabel,
  nearestByTime,
  replayOptionLabel,
  selectDefaultReplay,
} from "../coach-view.mjs";


test("formatTime produces stable match time for valid and invalid input", () => {
  assert.equal(formatTime(61.25), "01:01.25");
  assert.equal(formatTime(Number.NaN), "00:00.00");
  assert.equal(formatTime(-8), "00:00.00");
});


test("nearestByTime returns the closest timestamp without inventing a row", () => {
  const rows = [
    { timestamp_s: 1, frame_index: 1 },
    { timestamp_s: 2, frame_index: 2 },
    { timestamp_s: 3, frame_index: 3 },
  ];

  assert.equal(nearestByTime(rows, 2.4).frame_index, 2);
  assert.equal(nearestByTime([], 2.4), null);
});


test("nearestByTime withholds stale evidence beyond the allowed distance", () => {
  const rows = [{ timestamp_s: 1, frame_index: 1 }];

  assert.equal(nearestByTime(rows, 3, 0.5), null);
  assert.equal(nearestByTime(rows, 1.4, 0.5).frame_index, 1);
});


test("default replay prefers the newest fully validated coach view", () => {
  const newestResearchRun = {
    run_id: "research",
    status: "completed",
    frames_usable: 0,
    mapping_validation: "passed",
    team_validation: "passed",
    spatial_validation: "failed",
  };
  const coachReadyRun = {
    run_id: "coach-ready",
    status: "completed",
    frames_usable: 30,
    mapping_validation: "passed",
    team_validation: "passed",
    spatial_validation: "passed",
  };

  assert.equal(
    selectDefaultReplay([newestResearchRun, coachReadyRun]).run_id,
    "coach-ready",
  );
  assert.equal(selectDefaultReplay([newestResearchRun]).run_id, "research");
  assert.equal(selectDefaultReplay([]), null);
});


test("coach replay options hide development-only runs when validated tracking exists", () => {
  const fullReplay = {
    run_id: "full-replay",
    status: "completed",
    mapping_validation: "passed",
    team_validation: "passed",
    spatial_validation: "failed",
  };
  const tacticalReplay = {
    run_id: "tactical-replay",
    status: "completed",
    mapping_validation: "passed",
    team_validation: "passed",
    spatial_validation: "passed",
  };
  const developmentRun = {
    run_id: "smoke-run",
    status: "completed",
    mapping_validation: "unvalidated",
    team_validation: "unvalidated",
    spatial_validation: "unvalidated",
  };

  assert.deepEqual(
    coachReplayOptions([fullReplay, tacticalReplay, developmentRun]),
    [fullReplay, tacticalReplay],
  );
  assert.deepEqual(coachReplayOptions([developmentRun]), [developmentRun]);
  assert.deepEqual(coachReplayOptions(null), []);
});


test("replay labels lead with match identity and coach-facing trust state", () => {
  assert.equal(
    replayOptionLabel(
      {
        match_id: "SNGS-033",
        spatial_validation: "passed",
        mapping_validation: "passed",
        team_validation: "passed",
      },
      0,
    ),
    "SNGS-033 · Tactical evidence validated",
  );
  assert.equal(
    replayOptionLabel(
      {
        match_id: "SNGS-033",
        spatial_validation: "failed",
        mapping_validation: "passed",
        team_validation: "passed",
      },
      1,
    ),
    "SNGS-033 · Tactical evidence withheld",
  );
  assert.equal(
    replayOptionLabel(
      {
        match_id: null,
        spatial_validation: "unvalidated",
        mapping_validation: "passed",
        team_validation: "passed",
      },
      2,
    ),
    "Validation replay 3 · Tracking validated",
  );
});


test("threat insight becomes an actionable coach view", () => {
  const view = coachViewModel({
    state: "threat",
    headline: "Opponent can reach the visible space first",
    explanation: "The opponent has the stronger visible-area arrival advantage.",
    suggested_review: "Review team compactness before increasing pressure.",
    tradeoff: "More pressure may reduce protection behind the first line.",
    evidence_strength: "limited",
  });

  assert.equal(view.stateLabel, "Threat");
  assert.equal(view.stateClass, "threat");
  assert.equal(view.actionable, true);
  assert.equal(view.evidenceLabel, "Limited evidence");
  assert.equal(
    view.suggestedReview,
    "Review team compactness before increasing pressure.",
  );
});


test("no reliable view removes the review and trade-off", () => {
  const view = coachViewModel({
    state: "no_reliable_view",
    headline: "No reliable tactical view for this moment",
    explanation: "Not enough visible team information is available.",
    suggested_review: null,
    tradeoff: null,
    evidence_strength: "insufficient",
  });

  assert.equal(view.stateLabel, "No reliable view");
  assert.equal(view.stateClass, "withheld");
  assert.equal(view.actionable, false);
  assert.equal(view.suggestedReview, "No tactical review published");
  assert.equal(view.tradeoff, "No structural trade-off published");
  assert.equal(view.evidenceLabel, "Insufficient evidence");
});


test("monitor review is visible but not presented as an action", () => {
  const view = coachViewModel({
    state: "opportunity",
    review_mode: "monitor",
    headline: "Our team can reach the visible space first",
    explanation: "The ball position is estimated.",
    suggested_review:
      "Monitor the next direct ball observation before changing the structure.",
    tradeoff:
      "The ball position is estimated for this moment and may change on reacquisition.",
    evidence_strength: "limited",
  });

  assert.equal(view.actionable, false);
  assert.equal(view.monitorOnly, true);
  assert.equal(view.reviewLabel, "Monitor");
  assert.equal(
    view.suggestedReview,
    "Monitor the next direct ball observation before changing the structure.",
  );
});


test("opportunity and balanced states retain plain football labels", () => {
  const opportunity = coachViewModel({
    state: "opportunity",
    headline: "Our team can reach the visible space first",
    explanation: "Our team has the stronger visible-area arrival advantage.",
    suggested_review: "Review the next progression.",
    tradeoff: "Protect the space behind the ball.",
    evidence_strength: "strong",
  });
  const balanced = coachViewModel({
    state: "balanced",
    headline: "Neither team controls the visible space clearly",
    explanation: "Arrival times are balanced.",
    suggested_review: "Hold the current structure.",
    tradeoff: "Forcing the action may create transition risk.",
    evidence_strength: "limited",
  });

  assert.equal(opportunity.stateLabel, "Opportunity");
  assert.equal(opportunity.evidenceLabel, "Strong evidence");
  assert.equal(balanced.stateLabel, "Balanced");
  assert.equal(balanced.stateClass, "balanced");
});


test("calibration evidence translates provenance into plain analyst language", () => {
  assert.equal(
    calibrationEvidenceLabel({
      calibration_source: "pitch_keypoints",
      calibration_age_frames: 0,
    }),
    "Direct pitch fit",
  );
  assert.equal(
    calibrationEvidenceLabel({
      calibration_source: "temporal_flow",
      calibration_age_frames: 3,
    }),
    "Motion-verified · 3 frames from direct fit",
  );
  assert.equal(
    calibrationEvidenceLabel({
      calibration_source: "temporal_flow",
      calibration_age_frames: 1,
    }),
    "Motion-verified · 1 frame from direct fit",
  );
  assert.equal(
    calibrationEvidenceLabel({
      calibration_source: "external_homography",
      calibration_age_frames: 0,
    }),
    "Professional ground homography",
  );
  assert.equal(calibrationEvidenceLabel(null), "Camera map unavailable");
});


test("mapping validation uses explicit professional benchmark language", () => {
  assert.equal(
    mappingValidationLabel("passed", "passed", "passed"),
    "Spatial evidence validated · SoccerNet",
  );
  assert.equal(
    mappingValidationLabel("passed", "passed", "failed"),
    "Pitch + teams validated · spatial benchmark failed",
  );
  assert.equal(
    mappingValidationLabel("passed", "passed", "unvalidated"),
    "Pitch + teams validated · spatial benchmark required",
  );
  assert.equal(
    mappingValidationLabel("passed", "unvalidated"),
    "Pitch validated · team benchmark required",
  );
  assert.equal(
    mappingValidationLabel("failed"),
    "Professional mapping benchmark failed",
  );
  assert.equal(
    mappingValidationLabel("unvalidated"),
    "Professional mapping benchmark required",
  );
});
