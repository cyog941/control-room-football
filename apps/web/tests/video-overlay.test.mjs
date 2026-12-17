import assert from "node:assert/strict";
import test from "node:test";

import {
  containRect,
  initialEvidenceTime,
  mapImageBox,
  overlayLabel,
  overlayObjects,
  overlayPresentation,
  overlayStatus,
  placeOverlayLabel,
} from "../video-overlay.mjs";


test("initialEvidenceTime opens a replay at measured evidence without needless seeking", () => {
  const frames = [
    { timestamp_s: 10.01, quality: { usable: false } },
    { timestamp_s: 10.81, quality: { usable: true } },
  ];

  assert.equal(initialEvidenceTime(frames, 0, 0.75), 10.81);
  assert.equal(initialEvidenceTime(frames, 10.2, 0.75), 10.2);
  assert.equal(initialEvidenceTime([], 4, 0.75), 4);
});


test("containRect centers a wide source without cropping", () => {
  assert.deepEqual(containRect(1280, 720, 1000, 1000), {
    x: 0,
    y: 218.75,
    width: 1000,
    height: 562.5,
    scale: 0.78125,
  });
});


test("containRect centers a tall source and rejects invalid dimensions", () => {
  assert.deepEqual(containRect(720, 1280, 1000, 500), {
    x: 359.375,
    y: 0,
    width: 281.25,
    height: 500,
    scale: 0.390625,
  });
  assert.deepEqual(containRect(0, 720, 1000, 500), {
    x: 0,
    y: 0,
    width: 0,
    height: 0,
    scale: 0,
  });
});


test("mapImageBox scales every edge into the contained video rectangle", () => {
  assert.deepEqual(
    mapImageBox(
      { x_min: 128, y_min: 72, x_max: 256, y_max: 144 },
      { width: 1280, height: 720 },
      { width: 640, height: 640 },
    ),
    { x: 64, y: 176, width: 64, height: 36 },
  );
  assert.equal(
    mapImageBox(null, { width: 1280, height: 720 }, { width: 640, height: 640 }),
    null,
  );
});


test("placeOverlayLabel avoids existing labels and viewport overflow", () => {
  const first = placeOverlayLabel(
    { x: 50, y: 50 },
    80,
    20,
    { width: 200, height: 100 },
    [],
  );
  const second = placeOverlayLabel(
    { x: 50, y: 50 },
    80,
    20,
    { width: 200, height: 100 },
    [first],
  );
  const rightEdge = placeOverlayLabel(
    { x: 195, y: 50 },
    30,
    20,
    { width: 200, height: 100 },
    [],
  );

  assert.deepEqual(first, { x: 50, y: 30, width: 80, height: 20 });
  assert.deepEqual(second, { x: 50, y: 52, width: 80, height: 20 });
  assert.equal(rightEdge.x, 168);
});


test("overlayObjects applies clean, tracking, and tactical evidence policy", () => {
  const frame = {
    objects: [
      {
        track_id: 7,
        object_class: "player",
        image_box: { x_min: 10, y_min: 10, x_max: 20, y_max: 30 },
        pitch_x: 50,
        pitch_y: 30,
      },
      {
        track_id: 8,
        object_class: "player",
        image_box: null,
        pitch_x: null,
        pitch_y: null,
      },
    ],
  };

  assert.deepEqual(overlayObjects(frame, "clean"), []);
  assert.deepEqual(overlayObjects(frame, "tracking"), frame.objects);
  assert.deepEqual(overlayObjects(frame, "tactical"), [frame.objects[0]]);
  assert.deepEqual(overlayObjects(null, "tracking"), []);
});


test("tactical overlay requires a passed professional mapping benchmark", () => {
  const frame = {
    objects: [
      {
        track_id: 7,
        object_class: "player",
        pitch_x: 50,
        pitch_y: 30,
      },
    ],
  };

  assert.deepEqual(overlayObjects(frame, "tracking", "failed"), frame.objects);
  assert.deepEqual(overlayObjects(frame, "tactical", "failed"), []);
  assert.deepEqual(overlayObjects(frame, "tactical", "unvalidated"), []);
  assert.deepEqual(overlayObjects(frame, "tactical", "passed"), frame.objects);
});


test("overlayStatus separates measured tracking from tactical reliability", () => {
  const limited = { quality: { usable: false }, objects: [{}, {}] };
  const usable = { quality: { usable: true }, objects: [{}] };

  assert.deepEqual(overlayStatus(limited, "tracking"), {
    source: "2 measured objects",
    banner: "Tracking evidence available",
    bannerClass: "measured",
  });
  assert.deepEqual(overlayStatus(limited, "tactical"), {
    source: "Pitch alignment unavailable",
    banner: "Tactical overlay withheld",
    bannerClass: "withheld",
  });
  assert.deepEqual(overlayStatus(usable, "tactical"), {
    source: "Evidence aligned",
    banner: "Tactical evidence available",
    bannerClass: "available",
  });
  assert.deepEqual(overlayStatus(usable, "clean"), {
    source: "Original footage",
    banner: null,
    bannerClass: "",
  });
  assert.deepEqual(overlayStatus(usable, "tactical", "failed"), {
    source: "Pitch map failed professional validation",
    banner: "Tactical overlay withheld",
    bannerClass: "withheld",
  });
});


test("overlayLabel describes evidence without inventing player identity", () => {
  const player = {
    track_id: 7,
    object_class: "player",
    team_id: 0,
    confidence: 0.914,
  };
  const opponent = { ...player, team_id: 1 };
  const ball = {
    track_id: 900000,
    object_class: "ball",
    team_id: null,
    confidence: 0.7,
  };

  assert.equal(overlayLabel(player, "tracking", 0), "P7 · 91%");
  assert.equal(overlayLabel(player, "tactical", 0), "Our · 7");
  assert.equal(overlayLabel(opponent, "tactical", 0), "Opp · 7");
  assert.equal(overlayLabel(ball, "tactical", 0), "Ball");
  assert.equal(overlayLabel(ball, "tracking", 0), "Ball · 70%");
  assert.equal(overlayLabel(player, "tracking", 0, true), "P7");
  assert.equal(overlayLabel(ball, "tracking", 0, true), "Ball");
});


test("forecast ball is labelled as a short estimate", () => {
  const ball = {
    object_class: "ball",
    evidence_source: "forecast",
    evidence_age_frames: 2,
    evidence_reliability: 0.4225,
  };

  assert.deepEqual(overlayPresentation(ball, 25), {
    estimated: true,
    label: "Estimated · 0.08s",
    lineDash: [5, 4],
    opacity: 0.62,
  });
  assert.equal(overlayLabel(ball, "tactical", 0), "Estimated · 0.08s");
});


test("observed and legacy balls retain measured presentation", () => {
  for (const ball of [
    { object_class: "ball", evidence_source: "observed" },
    { object_class: "ball" },
  ]) {
    assert.deepEqual(overlayPresentation(ball, 25), {
      estimated: false,
      label: null,
      lineDash: [],
      opacity: 1,
    });
    assert.equal(overlayLabel(ball, "tactical", 0), "Ball");
  }
});
