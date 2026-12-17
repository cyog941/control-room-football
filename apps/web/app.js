import {
  calibrationEvidenceLabel,
  coachReplayOptions,
  coachViewModel,
  formatTime,
  mappingValidationLabel,
  nearestByTime,
  replayOptionLabel,
  selectDefaultReplay,
} from "./coach-view.mjs?v=5";
import {
  containRect,
  initialEvidenceTime,
  mapImageBox,
  overlayLabel,
  overlayObjects,
  overlayPresentation,
  overlayStatus,
  placeOverlayLabel,
} from "./video-overlay.mjs?v=2";
import {
  frontierViewModel,
  hypothesisOptionLabel,
  hypothesisViewModel,
  opponentSampleLabel,
  plotRoutePoint,
  routeLabel,
  selectLeakageSafeReplayPair,
} from "./opponent-intelligence.mjs?v=2";
import { modelEvidenceView } from "./model-evidence.mjs?v=1";
import { liveReplayView } from "./live-replay.mjs?v=1";
import { alertQueueView } from "./alert-queue.mjs?v=4";
import { halftimeBriefView } from "./halftime-brief.mjs?v=1";
import {
  reconnectDelay,
  reduceReplayStream,
  replayStreamUrl,
} from "./replay-stream.mjs?v=2";
import {
  alignmentDisclosure,
  eventTimestampToVideo,
} from "./replay-alignment.mjs?v=1";
import { spatialTrendView } from "./spatial-trend.mjs?v=1";

const elements = {
  runSelect: document.querySelector("#run-select"),
  teamSelect: document.querySelector("#team-select"),
  directionSelect: document.querySelector("#direction-select"),
  video: document.querySelector("#source-video"),
  videoModes: document.querySelector(".video-modes"),
  videoModeInputs: document.querySelectorAll('input[name="video-mode"]'),
  videoOverlay: document.querySelector("#video-overlay"),
  overlayDisclosure: document.querySelector("#overlay-disclosure"),
  canvas: document.querySelector("#pitch"),
  pitchMessage: document.querySelector("#pitch-message"),
  timecode: document.querySelector("#timecode"),
  frameIndex: document.querySelector("#frame-index"),
  sourceStatus: document.querySelector("#source-status"),
  qualityBanner: document.querySelector("#quality-banner"),
  coachState: document.querySelector("#coach-state"),
  decisionHeadline: document.querySelector("#decision-headline"),
  decisionExplanation: document.querySelector("#decision-explanation"),
  reviewBlock: document.querySelector("#review-block"),
  reviewLabel: document.querySelector("#review-label"),
  tradeoffBlock: document.querySelector("#tradeoff-block"),
  suggestedReview: document.querySelector("#suggested-review"),
  tradeoff: document.querySelector("#tradeoff"),
  spatialState: document.querySelector("#spatial-state"),
  spatialTrendDetail: document.querySelector("#spatial-trend-detail"),
  evidenceStrength: document.querySelector("#evidence-strength"),
  qualityHeading: document.querySelector("#quality-heading"),
  gateReasons: document.querySelector("#gate-reasons"),
  calibrationProvenance: document.querySelector("#calibration-provenance"),
  perception: document.querySelector("#perception"),
  calibration: document.querySelector("#calibration"),
  visibility: document.querySelector("#visibility"),
  objectCounts: document.querySelector("#object-counts"),
  controlValue: document.querySelector("#control-value"),
  controlLabel: document.querySelector("#control-label"),
  runtime: document.querySelector("#runtime"),
  runStatus: document.querySelector("#run-status"),
  provenance: document.querySelector("#provenance-json"),
  opponentIntelligence: document.querySelector("#opponent-intelligence"),
  priorityRoute: document.querySelector("#priority-route"),
  frontierPotential: document.querySelector("#frontier-potential"),
  frontierExposure: document.querySelector("#frontier-exposure"),
  frontierObserved: document.querySelector("#frontier-observed"),
  frontierOpponent: document.querySelector("#frontier-opponent"),
  frontierExplanation: document.querySelector("#frontier-explanation"),
  frontierRisk: document.querySelector("#frontier-risk"),
  frontierChart: document.querySelector("#frontier-chart"),
  frontierRouteList: document.querySelector("#frontier-route-list"),
  frontierLimitation: document.querySelector("#frontier-limitation"),
  matchPlanHypothesis: document.querySelector("#match-plan-hypothesis"),
  hypothesisSelect: document.querySelector("#hypothesis-select"),
  hypothesisStatus: document.querySelector("#hypothesis-status"),
  hypothesisStatement: document.querySelector("#hypothesis-statement"),
  hypothesisEvidence: document.querySelector("#hypothesis-evidence"),
  hypothesisFalsifier: document.querySelector("#hypothesis-falsifier"),
  liveReplay: document.querySelector("#live-replay"),
  liveConnection: document.querySelector("#live-connection"),
  liveClock: document.querySelector("#live-clock"),
  liveStatus: document.querySelector("#live-status"),
  liveStatement: document.querySelector("#live-statement"),
  liveProgress: document.querySelector("#live-progress"),
  liveReview: document.querySelector("#live-review"),
  livePossession: document.querySelector("#live-possession"),
  liveWindows: document.querySelector("#live-windows"),
  livePlay: document.querySelector("#live-play"),
  livePause: document.querySelector("#live-pause"),
  liveStep: document.querySelector("#live-step"),
  liveTimeline: document.querySelector("#live-timeline"),
  liveSequence: document.querySelector("#live-sequence"),
  alignmentStatus: document.querySelector("#alignment-status"),
  alignmentDetail: document.querySelector("#alignment-detail"),
  alignmentDisclosure: document.querySelector(".live-disclosure"),
  liveAlertQueue: document.querySelector("#live-alert-queue"),
  liveAlertCount: document.querySelector("#live-alert-count"),
  liveAlertEmpty: document.querySelector("#live-alert-empty"),
  liveAlertList: document.querySelector("#live-alert-list"),
  halftimeBrief: document.querySelector("#halftime-brief"),
  halftimeSummary: document.querySelector("#halftime-summary"),
  halftimeDisclosure: document.querySelector("#halftime-disclosure"),
  halftimeEmpty: document.querySelector("#halftime-empty"),
  halftimeSections: document.querySelector("#halftime-sections"),
  halftimeLimitation: document.querySelector("#halftime-limitation"),
  modelEvidence: document.querySelector("#model-evidence"),
  modelSelected: document.querySelector("#model-selected"),
  modelSelectionBasis: document.querySelector("#model-selection-basis"),
  modelCoverage: document.querySelector("#model-coverage"),
  modelMetrics: document.querySelector("#model-metrics"),
  reliabilityBins: document.querySelector("#reliability-bins"),
};

let frames = [];
let controlRows = [];
let coachInsights = [];
let spatialTrend = null;
let selectedRun = null;
let intelligenceRun = null;
let frontierRows = [];
let hypothesisCandidates = [];
let activeHypothesisRoute = null;
let hypothesisRequestSequence = 0;
let liveReplayRun = null;
let liveSequence = 0;
let liveRequestSequence = 0;
let liveSocket = null;
let liveReconnectTimer = null;
let liveReconnectAttempt = 0;
let liveIntentPlaying = false;
let liveDecisions = [];
let liveHalftimeBrief = null;
let replayAlignment = null;
let liveTimestampS = 0;
const evidenceMaxDistanceSeconds = 0.75;
const chartScale = {
  width: 500,
  height: 300,
  padding: 48,
  maxPotential: 0.1,
  maxExposure: 0.4,
};

function cssColor(name, fallback) {
  const value = getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .trim();
  return value || fallback;
}

function selectedVideoMode() {
  return (
    document.querySelector('input[name="video-mode"]:checked')?.value ??
    "tracking"
  );
}

function currentFrame() {
  return nearestByTime(
    frames,
    elements.video.currentTime || 0,
    evidenceMaxDistanceSeconds,
  );
}

function resizeVideoOverlay() {
  const bounds = elements.videoOverlay.getBoundingClientRect();
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(bounds.width * pixelRatio));
  const height = Math.max(1, Math.round(bounds.height * pixelRatio));
  if (
    elements.videoOverlay.width !== width ||
    elements.videoOverlay.height !== height
  ) {
    elements.videoOverlay.width = width;
    elements.videoOverlay.height = height;
  }
  const context = elements.videoOverlay.getContext("2d");
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  return { context, width: bounds.width, height: bounds.height };
}

function overlayColor(object, mode) {
  if (
    object.object_class === "ball" &&
    object.evidence_source === "forecast"
  ) {
    return cssColor("--estimated-ball", "#ffc857");
  }
  if (object.object_class === "ball") return cssColor("--ball", "#f3f5f3");
  if (object.object_class === "referee") {
    return cssColor("--official", "#ffd166");
  }
  if (mode === "tactical" && object.team_id === 0) {
    return cssColor("--team-zero", "#42a5ff");
  }
  if (mode === "tactical" && object.team_id === 1) {
    return cssColor("--team-one", "#ff5c58");
  }
  return cssColor("--evidence", "#42a5ff");
}

function drawOverlayLabel(
  context,
  label,
  anchor,
  color,
  viewport,
  occupied,
) {
  context.save();
  context.globalAlpha = 1;
  context.setLineDash([]);
  context.font =
    '700 11px -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif';
  const paddingX = 6;
  const height = 20;
  const width = Math.ceil(context.measureText(label).width) + paddingX * 2;
  const placed = placeOverlayLabel(
    anchor,
    width,
    height,
    viewport,
    occupied,
  );
  context.fillStyle = cssColor("--ink-950", "#0b0d0c");
  context.fillRect(placed.x, placed.y, width, height);
  context.strokeStyle = color;
  context.lineWidth = 1;
  context.strokeRect(
    placed.x + 0.5,
    placed.y + 0.5,
    width - 1,
    height - 1,
  );
  context.fillStyle = cssColor("--ink-100", "#f3f5f3");
  context.textBaseline = "middle";
  context.fillText(
    label,
    placed.x + paddingX,
    placed.y + height / 2 + 0.5,
  );
  context.restore();
  occupied.push(placed);
}

function drawPositionMarker(
  context,
  object,
  source,
  viewport,
  color,
  presentation,
) {
  const videoRect = containRect(
    source.width,
    source.height,
    viewport.width,
    viewport.height,
  );
  const x = videoRect.x + Number(object.image_x) * videoRect.scale;
  const y = videoRect.y + Number(object.image_y) * videoRect.scale;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  context.save();
  context.globalAlpha = presentation.opacity;
  context.setLineDash(presentation.lineDash);
  context.beginPath();
  context.arc(x, y, object.object_class === "ball" ? 4 : 6, 0, Math.PI * 2);
  if (!presentation.estimated) {
    context.fillStyle = color;
    context.fill();
  }
  context.strokeStyle = presentation.estimated
    ? color
    : cssColor("--marker-outline", "#0b0d0c");
  context.lineWidth = presentation.estimated ? 2.5 : 2;
  context.stroke();
  context.restore();
  return { x, y };
}

function renderOverlayDisclosure(frame, mode, visibleObjects) {
  if (mode === "clean") {
    elements.overlayDisclosure.textContent = "Original match footage.";
    return;
  }
  if (!frame) {
    elements.overlayDisclosure.textContent =
      "No measured detections at this moment.";
    return;
  }
  if (mode === "tactical" && visibleObjects.length === 0) {
    elements.overlayDisclosure.textContent =
      "Tactical overlay withheld until pitch alignment is reliable.";
    return;
  }
  const hasBoxes = visibleObjects.some((object) => object.image_box);
  if (!hasBoxes) {
    elements.overlayDisclosure.textContent =
      "Position-only evidence. Reprocess this replay for detection boxes.";
    return;
  }
  elements.overlayDisclosure.textContent =
    "Measured detections; short estimated ball positions are explicitly marked.";
}

function drawVideoOverlay(frame) {
  const mode = selectedVideoMode();
  const { context, width, height } = resizeVideoOverlay();
  context.clearRect(0, 0, width, height);
  const mappingValidation = selectedRun?.mapping_validation ?? "unvalidated";
  const visibleObjects = overlayObjects(frame, mode, mappingValidation);
  renderOverlayDisclosure(frame, mode, visibleObjects);
  if (mode === "clean" || !frame) return;

  const source = {
    width: Number(frame.source_width) || elements.video.videoWidth,
    height: Number(frame.source_height) || elements.video.videoHeight,
  };
  const viewport = { width, height };
  const ourTeamId = Number(elements.teamSelect.value);
  const pendingLabels = [];
  for (const object of visibleObjects) {
    const presentation = overlayPresentation(object);
    const color = overlayColor(object, mode);
    const box = mapImageBox(object.image_box, source, viewport);
    let anchor;
    if (box) {
      context.save();
      context.globalAlpha = presentation.opacity;
      context.setLineDash(presentation.lineDash);
      context.strokeStyle = color;
      context.lineWidth = object.object_class === "ball" ? 2 : 2.5;
      context.strokeRect(
        box.x + 0.5,
        box.y + 0.5,
        Math.max(1, box.width - 1),
        Math.max(1, box.height - 1),
      );
      context.restore();
      if (presentation.estimated) {
        drawPositionMarker(
          context,
          object,
          source,
          viewport,
          color,
          presentation,
        );
      }
      anchor = { x: box.x, y: box.y };
    } else {
      anchor = drawPositionMarker(
        context,
        object,
        source,
        viewport,
        color,
        presentation,
      );
    }
    if (!anchor) continue;
    pendingLabels.push({
      anchor,
      color,
      label: overlayLabel(object, mode, ourTeamId, width < 520),
    });
  }
  const occupiedLabels = [];
  for (const item of pendingLabels) {
    drawOverlayLabel(
      context,
      item.label,
      item.anchor,
      item.color,
      viewport,
      occupiedLabels,
    );
  }
}

function renderSourceStatus(frame) {
  const status = overlayStatus(
    frame,
    selectedVideoMode(),
    selectedRun?.mapping_validation ?? "unvalidated",
  );
  elements.sourceStatus.textContent = status.source;
  elements.qualityBanner.hidden = status.banner == null;
  elements.qualityBanner.textContent = status.banner ?? "";
  elements.qualityBanner.className = status.bannerClass
    ? `quality-banner ${status.bannerClass}`
    : "quality-banner";
}

function drawPitchMarkings(context, width, height) {
  context.strokeStyle = cssColor("--pitch-line", "#d7e3d9");
  context.lineWidth = 3;
  context.strokeRect(2, 2, width - 4, height - 4);
  context.beginPath();
  context.moveTo(width / 2, 2);
  context.lineTo(width / 2, height - 2);
  context.stroke();
  context.beginPath();
  context.arc(width / 2, height / 2, (9.15 / 68) * height, 0, Math.PI * 2);
  context.stroke();
  context.beginPath();
  context.arc(width / 2, height / 2, 4, 0, Math.PI * 2);
  context.fillStyle = cssColor("--pitch-line", "#d7e3d9");
  context.fill();

  const penaltyWidth = (16.5 / 105) * width;
  const penaltyHeight = (40.32 / 68) * height;
  const penaltyTop = (height - penaltyHeight) / 2;
  context.strokeRect(2, penaltyTop, penaltyWidth, penaltyHeight);
  context.strokeRect(
    width - penaltyWidth - 2,
    penaltyTop,
    penaltyWidth,
    penaltyHeight,
  );
}

function drawPitch(frame) {
  const context = elements.canvas.getContext("2d");
  const width = elements.canvas.width;
  const height = elements.canvas.height;
  context.fillStyle = cssColor("--pitch", "#173b24");
  context.fillRect(0, 0, width, height);
  drawPitchMarkings(context, width, height);

  if (
    !frame?.quality?.usable ||
    selectedRun?.mapping_validation !== "passed"
  ) {
    return;
  }
  for (const object of frame.objects) {
    if (object.pitch_x == null || object.pitch_y == null) continue;
    const x = (object.pitch_x / 105) * width;
    const y = (object.pitch_y / 68) * height;
    let color = cssColor("--unknown", "#b8c0ba");
    let radius = 10;
    const presentation = overlayPresentation(object);
    if (object.object_class === "ball") {
      color = presentation.estimated
        ? cssColor("--estimated-ball", "#ffc857")
        : cssColor("--ball", "#f3f5f3");
      radius = 5;
    } else if (object.object_class === "referee") {
      color = cssColor("--official", "#ffd166");
    } else if (object.team_id === 0) {
      color = cssColor("--team-zero", "#42a5ff");
    } else if (object.team_id === 1) {
      color = cssColor("--team-one", "#ff5c58");
    }
    context.save();
    context.globalAlpha = presentation.opacity;
    context.setLineDash(presentation.lineDash);
    context.beginPath();
    context.arc(x, y, radius, 0, Math.PI * 2);
    if (!presentation.estimated) {
      context.fillStyle = color;
      context.fill();
    }
    context.strokeStyle = presentation.estimated
      ? color
      : cssColor("--marker-outline", "#0b0d0c");
    context.lineWidth = 3;
    context.stroke();
    context.restore();
  }
}

function renderDecision(insight) {
  const view = coachViewModel(insight);
  elements.coachState.textContent = view.stateLabel;
  elements.coachState.className = `decision-state ${view.stateClass}`;
  elements.decisionHeadline.textContent = view.headline;
  elements.decisionExplanation.textContent = view.explanation;
  elements.reviewLabel.textContent = view.reviewLabel;
  elements.suggestedReview.textContent = view.suggestedReview;
  elements.tradeoff.textContent = view.tradeoff;
  elements.reviewBlock.hidden = !view.reviewVisible;
  elements.reviewBlock.dataset.reviewMode = view.monitorOnly
    ? "monitor"
    : "act";
  elements.tradeoffBlock.hidden = !view.reviewVisible;
  elements.evidenceStrength.textContent = view.evidenceLabel;
  elements.evidenceStrength.className =
    `evidence-strength ${insight?.evidence_strength ?? "insufficient"}`;
}

function renderSpatialTrend(payload) {
  const view = spatialTrendView(payload);
  elements.spatialState.textContent = view.value;
  elements.spatialState.className = `spatial-state ${view.tone}`;
  elements.spatialTrendDetail.textContent = view.detail;
}

function renderAnalystEvidence(frame, control) {
  if (!frame) return;
  const mappingValidated = selectedRun?.mapping_validation === "passed";
  const usable = frame.quality.usable && mappingValidated;
  elements.qualityHeading.textContent = usable
    ? "Evidence available"
    : "Evidence withheld";
  elements.gateReasons.textContent =
    !mappingValidated
      ? mappingValidationLabel(
          selectedRun?.mapping_validation,
          selectedRun?.team_validation,
        )
      : frame.quality.reasons.join(" · ") ||
        "Player positions and pitch alignment passed";
  elements.calibrationProvenance.textContent =
    mappingValidated
      ? calibrationEvidenceLabel(frame.quality)
      : mappingValidationLabel(
          selectedRun?.mapping_validation,
          selectedRun?.team_validation,
        );
  elements.perception.value = frame.quality.perception;
  elements.calibration.value = frame.quality.calibration;
  elements.visibility.value = frame.quality.visibility;

  const counts = { players: 0, officials: 0, ball: 0 };
  for (const object of frame.objects) {
    if (
      object.object_class === "player" ||
      object.object_class === "goalkeeper"
    ) {
      counts.players += 1;
    }
    if (object.object_class === "referee") counts.officials += 1;
    if (object.object_class === "ball") counts.ball += 1;
  }
  elements.objectCounts.textContent =
    `${counts.players} · ${counts.officials} · ${counts.ball}`;

  if (
    mappingValidated &&
    control?.available &&
    control.team_zero_control_share != null
  ) {
    const teamZero = Math.round(control.team_zero_control_share * 100);
    const ourTeamIsZero = elements.teamSelect.value === "0";
    const ourShare = ourTeamIsZero ? teamZero : 100 - teamZero;
    elements.controlValue.textContent = `${ourShare}% / ${100 - ourShare}%`;
    elements.controlLabel.textContent =
      "Our team / opponent · visible-area estimate";
  } else {
    elements.controlValue.textContent = "Withheld";
    elements.controlLabel.textContent = "Requires both visible classified teams";
  }
}

function updateReplay() {
  const timestamp = elements.video.currentTime || 0;
  const frame = nearestByTime(frames, timestamp, evidenceMaxDistanceSeconds);
  const control = nearestByTime(
    controlRows,
    timestamp,
    evidenceMaxDistanceSeconds,
  );
  const insight = nearestByTime(
    coachInsights,
    timestamp,
    evidenceMaxDistanceSeconds,
  );
  elements.timecode.textContent = formatTime(timestamp);
  drawVideoOverlay(frame);
  renderSourceStatus(frame);
  drawPitch(frame);
  renderDecision(
    insight ?? {
      state: "no_reliable_view",
      headline: "No measured tactical evidence at this moment",
      explanation:
        "Move to a processed replay moment before using the tactical view.",
      suggested_review: null,
      tradeoff: null,
      evidence_strength: "insufficient",
    },
  );
  if (!frame) {
    elements.frameIndex.textContent = "No measured frame";
    elements.pitchMessage.hidden = false;
    elements.pitchMessage.textContent = "No measured tactical evidence at this moment";
    return;
  }

  elements.frameIndex.textContent = `Frame ${frame.frame_index}`;
  const usable =
    frame.quality.usable && selectedRun?.mapping_validation === "passed";
  elements.pitchMessage.hidden = usable;
  elements.pitchMessage.textContent = usable
    ? ""
    : "No reliable tactical view for this moment";
  renderAnalystEvidence(frame, control);
}

async function responseJson(response, message) {
  if (!response.ok) throw new Error(message);
  return response.json();
}

function svgElement(name, attributes = {}) {
  const element = document.createElementNS(
    "http://www.w3.org/2000/svg",
    name,
  );
  for (const [key, value] of Object.entries(attributes)) {
    element.setAttribute(key, String(value));
  }
  return element;
}

function renderFrontierChart(rows, priority, maxExposure) {
  elements.frontierChart.replaceChildren();
  const xAxis = svgElement("line", {
    x1: chartScale.padding,
    y1: chartScale.height - chartScale.padding,
    x2: chartScale.width - chartScale.padding,
    y2: chartScale.height - chartScale.padding,
    class: "frontier-axis",
  });
  const yAxis = svgElement("line", {
    x1: chartScale.padding,
    y1: chartScale.padding,
    x2: chartScale.padding,
    y2: chartScale.height - chartScale.padding,
    class: "frontier-axis",
  });
  elements.frontierChart.append(xAxis, yAxis);

  const ceilingX = plotRoutePoint(
    {
      mean_estimated_xg_potential: 0,
      mean_defensive_exposure_probability: maxExposure,
    },
    chartScale,
  ).x;
  const ceiling = svgElement("line", {
    x1: ceilingX,
    y1: chartScale.padding,
    x2: ceilingX,
    y2: chartScale.height - chartScale.padding,
    class: "frontier-ceiling",
  });
  const ceilingLabel = svgElement("text", {
    x: Math.min(chartScale.width - 108, ceilingX + 8),
    y: chartScale.padding + 14,
    class: "frontier-ceiling-label",
  });
  ceilingLabel.textContent = `${Math.round(maxExposure * 100)}% ceiling`;
  elements.frontierChart.append(ceiling, ceilingLabel);

  for (const row of rows) {
    const point = plotRoutePoint(row, chartScale);
    const isPriority = row === priority;
    const marker = svgElement("circle", {
      cx: point.x,
      cy: point.y,
      r: isPriority ? 9 : 6,
      class: [
        "frontier-point",
        row.on_frontier ? "efficient" : "dominated",
        Number(row.mean_defensive_exposure_probability) > maxExposure
          ? "outside-limit"
          : "",
        isPriority ? "priority" : "",
      ]
        .filter(Boolean)
        .join(" "),
    });
    const title = svgElement("title");
    title.textContent =
      `${routeLabel(row.route)}: ` +
      `${Number(row.mean_estimated_xg_potential).toFixed(3)} estimated xG potential, ` +
      `${Math.round(Number(row.mean_defensive_exposure_probability) * 100)}% exposure`;
    marker.append(title);
    elements.frontierChart.append(marker);

    if (isPriority) {
      const label = svgElement("text", {
        x: Math.min(chartScale.width - 106, point.x + 14),
        y: Math.max(28, point.y - 13),
        class: "frontier-point-label",
      });
      label.textContent = routeLabel(row.route);
      elements.frontierChart.append(label);
    }
  }
}

function renderOpponentIntelligence(run, rows) {
  const maxExposure = Number(elements.frontierRisk.value);
  const view = frontierViewModel(rows, { maxExposure });
  if (!view.available) {
    elements.opponentIntelligence.hidden = true;
    return;
  }
  elements.priorityRoute.textContent = view.priorityRoute;
  elements.frontierPotential.textContent = view.estimatedXgPotential;
  elements.frontierExposure.textContent = view.defensiveExposure;
  elements.frontierExplanation.textContent =
    `Highest estimated attacking potential among efficient routes at or below ` +
    `the analyst-selected ${Math.round(maxExposure * 100)}% defensive-exposure ceiling.`;
  elements.frontierObserved.textContent =
    `Observed evidence · ${view.observedEvidence}`;
  elements.frontierOpponent.textContent = opponentSampleLabel(run);
  elements.frontierLimitation.textContent =
    view.priority.limitations ??
    "Decision support only. The current route estimates are provisional.";
  renderFrontierChart(rows, view.priority, maxExposure);

  elements.frontierRouteList.replaceChildren();
  for (const row of rows) {
    const item = document.createElement("li");
    const label = document.createElement("span");
    const evidence = document.createElement("span");
    let status = row.on_frontier ? "Efficient frontier" : "Below frontier";
    if (Number(row.mean_defensive_exposure_probability) > maxExposure) {
      status = `${status} · outside selected limit`;
    }
    label.textContent = routeLabel(row.route);
    evidence.textContent =
      `${Number(row.mean_estimated_xg_potential).toFixed(3)} xG potential · ` +
      `${Math.round(Number(row.mean_defensive_exposure_probability) * 100)}% exposure · ` +
      status;
    item.append(label, evidence);
    elements.frontierRouteList.append(item);
  }
  elements.opponentIntelligence.hidden = false;
}

function renderHypothesis(hypothesis) {
  const view = hypothesisViewModel(hypothesis);
  elements.hypothesisStatus.textContent = view.statusLabel;
  elements.hypothesisStatement.textContent = view.statement;
  elements.hypothesisEvidence.textContent = view.evidence;
  elements.hypothesisFalsifier.textContent = view.falsifier;
  elements.matchPlanHypothesis.hidden = !view.available;
  elements.matchPlanHypothesis.removeAttribute("aria-busy");
}

async function loadHypotheses() {
  if (!intelligenceRun) return;
  const requestSequence = ++hypothesisRequestSequence;
  const maxExposure = Number(elements.frontierRisk.value);
  elements.matchPlanHypothesis.hidden = false;
  elements.matchPlanHypothesis.setAttribute("aria-busy", "true");
  elements.hypothesisStatus.textContent = "Updating evidence";
  elements.hypothesisStatement.textContent =
    "Rechecking the plan against the selected risk ceiling.";
  elements.hypothesisEvidence.textContent = "";
  elements.hypothesisFalsifier.textContent = "";
  try {
    const response = await fetch(
      `/api/intelligence/${encodeURIComponent(intelligenceRun.run_id)}/hypotheses?max_exposure=${maxExposure.toFixed(2)}&limit=3`,
    );
    const hypotheses = await responseJson(
      response,
      "No match-plan hypotheses fit this risk ceiling.",
    );
    if (requestSequence !== hypothesisRequestSequence) return;
    hypothesisCandidates = hypotheses;
    const selected =
      hypotheses.find(
        (hypothesis) => hypothesis.route === activeHypothesisRoute,
      ) ?? hypotheses[0];
    activeHypothesisRoute = selected?.route ?? null;
    elements.hypothesisSelect.replaceChildren();
    for (const hypothesis of hypotheses) {
      const option = document.createElement("option");
      option.value = hypothesis.route;
      option.textContent = hypothesisOptionLabel(hypothesis);
      option.selected = hypothesis.route === activeHypothesisRoute;
      elements.hypothesisSelect.append(option);
    }
    if (!selected) {
      throw new Error("No match-plan hypotheses fit this risk ceiling.");
    }
    renderHypothesis(selected);
  } catch {
    if (requestSequence !== hypothesisRequestSequence) return;
    elements.matchPlanHypothesis.hidden = true;
    elements.matchPlanHypothesis.removeAttribute("aria-busy");
  }
}

function alertButton(label, action, item) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.dataset.alertAction = action;
  button.dataset.alertId = item.alertId;
  button.disabled = item.statusClass === action;
  return button;
}

function renderAlertQueue(alerts, decisions) {
  const view = alertQueueView(alerts, decisions);
  elements.liveAlertCount.textContent = view.countLabel;
  elements.liveAlertEmpty.textContent = view.emptyMessage;
  elements.liveAlertEmpty.hidden = view.items.length > 0;
  elements.liveAlertList.replaceChildren();
  for (const item of view.items) {
    const article = document.createElement("article");
    article.className = "live-alert-item";
    article.dataset.alertId = item.alertId;

    const heading = document.createElement("div");
    heading.className = "alert-item-heading";
    const type = document.createElement("span");
    type.textContent = item.typeLabel;
    const status = document.createElement("span");
    status.className = `alert-decision-status ${item.statusClass}`;
    status.textContent = item.statusLabel;
    heading.append(type, status);

    const title = document.createElement("h4");
    title.textContent = item.title;
    const summary = document.createElement("p");
    summary.className = "alert-summary";
    summary.textContent = item.summary;
    const evidence = document.createElement("p");
    evidence.className = "alert-evidence";
    evidence.textContent = item.evidence;

    const review = document.createElement("div");
    review.className = "alert-review-action";
    const reviewLabel = document.createElement("p");
    reviewLabel.className = "detail-label";
    reviewLabel.textContent = "Suggested review";
    const reviewText = document.createElement("p");
    reviewText.textContent = item.reviewAction;
    review.append(reviewLabel, reviewText);

    const details = document.createElement("details");
    details.className = "alert-details";
    const detailsSummary = document.createElement("summary");
    detailsSummary.textContent = "Supporting evidence and note";
    const possessions = document.createElement("p");
    possessions.textContent = item.supportingPossessions;
    const limitations = document.createElement("p");
    limitations.textContent = item.limitations;
    const noteLabel = document.createElement("label");
    noteLabel.textContent = "Analyst note";
    const note = document.createElement("input");
    note.type = "text";
    note.maxLength = 500;
    note.value = item.note;
    note.placeholder = "Optional note for the staff record";
    note.dataset.alertNote = item.alertId;
    noteLabel.append(note);
    details.append(detailsSummary, possessions, limitations, noteLabel);

    const actions = document.createElement("div");
    actions.className = "alert-actions";
    actions.append(
      alertButton("Confirm", "confirmed", item),
      alertButton("Pin", "pinned", item),
      alertButton("Dismiss", "dismissed", item),
    );

    article.append(
      heading,
      title,
      summary,
      evidence,
      review,
      details,
      actions,
    );
    elements.liveAlertList.append(article);
  }
  elements.liveAlertQueue.hidden = !view.visible;
  elements.liveAlertQueue.removeAttribute("aria-busy");
}

function renderHalftimeBrief(brief) {
  const view = halftimeBriefView(brief);
  elements.halftimeSummary.textContent = view.summaryLabel;
  elements.halftimeDisclosure.textContent = view.disclosure;
  elements.halftimeEmpty.textContent = view.emptyMessage;
  elements.halftimeEmpty.hidden = view.sections.length > 0;
  elements.halftimeLimitation.textContent = view.limitations;
  elements.halftimeSections.replaceChildren();

  for (const section of view.sections) {
    const region = document.createElement("section");
    region.className = "halftime-section";
    const heading = document.createElement("h4");
    heading.textContent = section.title;
    const list = document.createElement("div");
    list.className = "halftime-items";
    for (const item of section.items) {
      const article = document.createElement("article");
      article.className = "halftime-item";
      const itemHeading = document.createElement("div");
      itemHeading.className = "halftime-item-heading";
      const title = document.createElement("h5");
      title.textContent = item.title;
      const status = document.createElement("span");
      status.textContent = item.decisionLabel;
      itemHeading.append(title, status);

      const summary = document.createElement("p");
      summary.className = "halftime-item-summary";
      summary.textContent = item.summary;
      const evidence = document.createElement("p");
      evidence.className = "halftime-item-evidence";
      evidence.textContent = item.evidence;

      const response = document.createElement("div");
      response.className = "halftime-response";
      const responseLabel = document.createElement("p");
      responseLabel.className = "detail-label";
      responseLabel.textContent = "Staff response to consider";
      const responseText = document.createElement("p");
      responseText.textContent = item.reviewAction;
      response.append(responseLabel, responseText);

      const details = document.createElement("details");
      details.className = "halftime-item-details";
      const detailsSummary = document.createElement("summary");
      detailsSummary.textContent = "Evidence record";
      const possessions = document.createElement("p");
      possessions.textContent = item.possessionLabel;
      const limitation = document.createElement("p");
      limitation.textContent = item.limitations;
      details.append(detailsSummary, possessions, limitation);
      if (item.note) {
        const note = document.createElement("p");
        note.className = "halftime-note";
        note.textContent = `Analyst note: ${item.note}`;
        details.append(note);
      }

      article.append(itemHeading, summary, evidence, response, details);
      list.append(article);
    }
    region.append(heading, list);
    elements.halftimeSections.append(region);
  }
  elements.halftimeBrief.hidden = !view.available;
}

function renderLiveState(snapshot, monitored, alerts, decisions, halftimeBrief) {
  const view = liveReplayView(
    snapshot,
    monitored,
    liveReplayRun.focus_team,
  );
  elements.liveClock.textContent = view.clock;
  elements.liveStatus.textContent = view.statusLabel;
  elements.liveStatus.className = `live-status ${view.statusClass}`;
  elements.liveStatement.textContent = view.statement;
  elements.liveProgress.textContent = view.progress;
  elements.liveReview.textContent = view.review;
  elements.livePossession.textContent = view.possession;
  elements.liveWindows.replaceChildren();
  for (const window of view.windows) {
    const row = document.createElement("div");
    const label = document.createElement("strong");
    const ours = document.createElement("span");
    const opponent = document.createElement("span");
    label.textContent = window.label;
    ours.textContent = `${liveReplayRun.focus_team} · ${window.ourThreat}`;
    opponent.textContent =
      `${liveReplayRun.opponent} · ${window.opponentThreat}`;
    row.append(label, ours, opponent);
    elements.liveWindows.append(row);
  }
  elements.liveTimeline.value = String(liveSequence);
  elements.liveSequence.textContent =
    `Event ${liveSequence + 1} of ${liveReplayRun.event_count}`;
  liveTimestampS = Number(snapshot.timestamp_s) || 0;
  renderReplayAlignment(liveTimestampS);
  syncVideoToReplay(liveTimestampS);
  renderAlertQueue(alerts, decisions);
  renderHalftimeBrief(halftimeBrief);
  elements.liveReplay.removeAttribute("aria-busy");
}

function renderReplayAlignment(eventTimestamp) {
  const view = alignmentDisclosure(replayAlignment, eventTimestamp);
  elements.alignmentStatus.textContent = view.label;
  elements.alignmentDetail.textContent = view.detail;
  elements.alignmentDisclosure.dataset.state = view.state;
}

function syncVideoToReplay(eventTimestamp) {
  const videoTimestamp = eventTimestampToVideo(
    replayAlignment,
    eventTimestamp,
  );
  if (videoTimestamp === null || !Number.isFinite(elements.video.duration)) {
    return;
  }
  if (
    videoTimestamp > elements.video.duration ||
    Math.abs(elements.video.currentTime - videoTimestamp) <= 0.25
  ) {
    return;
  }
  elements.video.currentTime = videoTimestamp;
}

async function loadReplayAlignment() {
  if (!selectedRun || !liveReplayRun) {
    replayAlignment = null;
    renderReplayAlignment(liveTimestampS);
    return;
  }
  try {
    const response = await fetch(
      `/api/replays/${encodeURIComponent(liveReplayRun.run_id)}/alignment` +
        `?video_run_id=${encodeURIComponent(selectedRun.run_id)}`,
    );
    replayAlignment = await responseJson(
      response,
      "Replay alignment is unavailable.",
    );
  } catch {
    replayAlignment = {
      status: "unavailable",
      synchronized: false,
      reason: "Replay alignment could not be verified.",
    };
  }
  renderReplayAlignment(liveTimestampS);
}

async function loadLiveState(sequence) {
  if (!liveReplayRun || !intelligenceRun) return;
  const boundedSequence = Math.max(
    0,
    Math.min(Number(liveReplayRun.event_count) - 1, Number(sequence)),
  );
  liveSequence = boundedSequence;
  const requestSequence = ++liveRequestSequence;
  const runId = encodeURIComponent(liveReplayRun.run_id);
  const profileId = encodeURIComponent(intelligenceRun.run_id);
  const maxExposure = Number(elements.frontierRisk.value).toFixed(2);
  const hypothesisRoute = activeHypothesisRoute
    ? `&route=${encodeURIComponent(activeHypothesisRoute)}`
    : "";
  elements.liveReplay.setAttribute("aria-busy", "true");
  try {
    const query =
      `profile_run_id=${profileId}&max_exposure=${maxExposure}` +
      `${hypothesisRoute}&sequence=${boundedSequence}`;
    const [
      snapshotResponse,
      monitoredResponse,
      alertsResponse,
      decisionsResponse,
      halftimeResponse,
    ] = await Promise.all([
      fetch(`/api/replays/${runId}/snapshot?sequence=${boundedSequence}`),
      fetch(`/api/replays/${runId}/hypothesis-status?${query}`),
      fetch(`/api/replays/${runId}/alerts?${query}`),
      fetch(`/api/replays/${runId}/decisions`),
      fetch(`/api/replays/${runId}/halftime`),
    ]);
    const snapshot = await responseJson(
      snapshotResponse,
      "The historical replay state is unavailable.",
    );
    const monitored = await responseJson(
      monitoredResponse,
      "The match-plan status is unavailable.",
    );
    const alerts = await responseJson(
      alertsResponse,
      "The tactical review queue is unavailable.",
    );
    const decisions = await responseJson(
      decisionsResponse,
      "Analyst decisions are unavailable.",
    );
    const halftimeBrief = await responseJson(
      halftimeResponse,
      "The halftime brief is unavailable.",
    );
    if (requestSequence !== liveRequestSequence) return;
    liveDecisions = decisions;
    liveHalftimeBrief = halftimeBrief;
    renderLiveState(
      snapshot,
      monitored,
      alerts,
      decisions,
      halftimeBrief,
    );
  } catch {
    if (requestSequence !== liveRequestSequence) return;
    stopLiveReplay();
    elements.liveStatus.textContent = "Live evidence unavailable";
    elements.liveStatus.className = "live-status withheld";
    elements.liveReview.textContent =
      "Check the event artifact before using this replay.";
    elements.liveReplay.removeAttribute("aria-busy");
  }
}

async function saveAlertDecision(alertId, status, note) {
  if (!liveReplayRun || !intelligenceRun) return;
  stopLiveReplay();
  elements.liveAlertQueue.setAttribute("aria-busy", "true");
  const runId = encodeURIComponent(liveReplayRun.run_id);
  const response = await fetch(
    `/api/replays/${runId}/alerts/${encodeURIComponent(alertId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        status,
        note,
        sequence: liveSequence,
        profile_run_id: intelligenceRun.run_id,
        max_exposure: Number(elements.frontierRisk.value),
        route: activeHypothesisRoute,
      }),
    },
  );
  await responseJson(response, "The analyst decision could not be saved.");
  await loadLiveState(liveSequence);
}

function closeLiveSocket() {
  if (liveReconnectTimer !== null) {
    window.clearTimeout(liveReconnectTimer);
    liveReconnectTimer = null;
  }
  if (liveSocket !== null) {
    liveSocket.onclose = null;
    liveSocket.close();
    liveSocket = null;
  }
}

function stopLiveReplay() {
  liveIntentPlaying = false;
  closeLiveSocket();
  elements.livePlay.disabled = false;
  elements.livePause.disabled = true;
  elements.liveConnection.textContent = "Historical event replay";
}

function scheduleLiveReconnect() {
  if (!liveIntentPlaying || liveReconnectTimer !== null) return;
  const delay = reconnectDelay(liveReconnectAttempt);
  liveReconnectAttempt += 1;
  elements.liveConnection.textContent = "Reconnecting evidence";
  liveReconnectTimer = window.setTimeout(() => {
    liveReconnectTimer = null;
    connectLiveStream();
  }, delay);
}

function connectLiveStream() {
  if (!liveIntentPlaying || !liveReplayRun || !intelligenceRun) return;
  closeLiveSocket();
  const url = replayStreamUrl({
    location: window.location,
    runId: liveReplayRun.run_id,
    profileRunId: intelligenceRun.run_id,
    afterSequence: liveSequence,
    maxExposure: Number(elements.frontierRisk.value),
    hypothesisRoute: activeHypothesisRoute,
    stride: 5,
    intervalMs: 500,
  });
  const socket = new WebSocket(url);
  liveSocket = socket;
  elements.liveConnection.textContent = "Connecting replay";

  socket.onopen = () => {
    if (socket !== liveSocket) return;
    liveReconnectAttempt = 0;
    elements.liveConnection.textContent = "Streaming replay";
  };
  socket.onmessage = (event) => {
    if (socket !== liveSocket) return;
    let envelope;
    try {
      envelope = JSON.parse(event.data);
    } catch {
      socket.close();
      return;
    }
    const update = reduceReplayStream(liveSequence, envelope);
    if (update.action === "frame") {
      liveSequence = update.sequence;
      renderLiveState(
        update.snapshot,
        update.monitored,
        update.alerts,
        liveDecisions,
        liveHalftimeBrief,
      );
      return;
    }
    if (update.action === "completed") {
      stopLiveReplay();
    }
  };
  socket.onerror = () => {
    socket.close();
  };
  socket.onclose = () => {
    if (socket !== liveSocket) return;
    liveSocket = null;
    scheduleLiveReconnect();
  };
}

function startLiveReplay() {
  if (!liveReplayRun || liveIntentPlaying) return;
  const maximum = Number(liveReplayRun.event_count) - 1;
  if (liveSequence >= maximum) return;
  liveIntentPlaying = true;
  liveReconnectAttempt = 0;
  elements.livePlay.disabled = true;
  elements.livePause.disabled = false;
  connectLiveStream();
}

async function initializeLiveReplay(replay) {
  liveReplayRun = replay;
  if (!liveReplayRun || Number(liveReplayRun.event_count) < 1) return;
  liveSequence = 0;
  elements.liveTimeline.max = String(
    Number(liveReplayRun.event_count) - 1,
  );
  elements.liveTimeline.value = "0";
  elements.liveReplay.hidden = false;
  await loadReplayAlignment();
  await loadLiveState(0);
}

async function loadOpponentIntelligence() {
  try {
    const runResponse = await fetch("/api/intelligence");
    const runs = await responseJson(
      runResponse,
      "Opponent intelligence is unavailable.",
    );
    if (!runs.length) return;
    const replayPair = selectLeakageSafeReplayPair(runs);
    if (!replayPair) return;
    intelligenceRun = replayPair.profile;
    const frontierResponse = await fetch(
      `/api/intelligence/${encodeURIComponent(intelligenceRun.run_id)}/frontier`,
    );
    frontierRows = await responseJson(
      frontierResponse,
      "Opponent route evidence is unavailable.",
    );
    renderOpponentIntelligence(intelligenceRun, frontierRows);
    await loadHypotheses();
    await initializeLiveReplay(replayPair.replay);
  } catch {
    elements.opponentIntelligence.hidden = true;
    elements.liveReplay.hidden = true;
  }
}

function renderModelEvidence(report) {
  const view = modelEvidenceView(report);
  elements.modelSelected.textContent = view.selectedLabel;
  elements.modelSelectionBasis.textContent = view.selection;
  elements.modelCoverage.textContent = view.coverage;
  elements.modelMetrics.replaceChildren();
  for (const row of view.rows) {
    const tableRow = document.createElement("tr");
    const rowHeader = document.createElement("th");
    rowHeader.scope = "row";
    rowHeader.textContent = row.metric;
    tableRow.append(rowHeader);
    for (const value of [row.logistic, row.heuristic, row.preference]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      tableRow.append(cell);
    }
    elements.modelMetrics.append(tableRow);
  }
  elements.reliabilityBins.replaceChildren();
  for (const bin of view.reliability) {
    const tableRow = document.createElement("tr");
    for (const value of [bin.predicted, bin.observed, bin.sample]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      tableRow.append(cell);
    }
    elements.reliabilityBins.append(tableRow);
  }
  elements.modelEvidence.hidden = false;
}

async function loadModelEvidence() {
  try {
    const response = await fetch("/api/models/current");
    const report = await responseJson(
      response,
      "Model evidence is unavailable.",
    );
    renderModelEvidence(report);
  } catch {
    elements.modelEvidence.hidden = true;
  }
}

async function loadInsights(runId) {
  const teamId = elements.teamSelect.value;
  const response = await fetch(
    `/api/runs/${encodeURIComponent(runId)}/coach-insights?our_team_id=${teamId}`,
  );
  coachInsights = await responseJson(
    response,
    "The coaching interpretation is unavailable for this replay.",
  );
}

async function loadSpatialTrend(runId) {
  const teamId = elements.teamSelect.value;
  const direction = elements.directionSelect.value;
  try {
    const response = await fetch(
      `/api/runs/${encodeURIComponent(runId)}/spatial-trend` +
        `?our_team_id=${teamId}&attacking_direction=${direction}`,
    );
    spatialTrend = await responseJson(
      response,
      "The sustainable spatial trend is unavailable for this replay.",
    );
  } catch {
    spatialTrend = {
      status: "unavailable",
      valid_state_count: 0,
      required_state_count: 25,
      trend: null,
    };
  }
  renderSpatialTrend(spatialTrend);
}

async function loadRun(runId) {
  document.body.classList.add("loading");
  elements.videoModes.disabled = true;
  elements.pitchMessage.hidden = false;
  elements.pitchMessage.textContent = "Loading tactical view";
  const [runResponse, frameResponse, controlResponse] = await Promise.all([
    fetch(`/api/runs/${encodeURIComponent(runId)}`),
    fetch(`/api/runs/${encodeURIComponent(runId)}/frames`),
    fetch(`/api/runs/${encodeURIComponent(runId)}/control`),
  ]);
  selectedRun = await responseJson(
    runResponse,
    "The selected replay could not be loaded.",
  );
  frames = await responseJson(
    frameResponse,
    "Frame evidence is unavailable for this replay.",
  );
  controlRows = await responseJson(
    controlResponse,
    "Spatial control is unavailable for this replay.",
  );
  await Promise.all([loadInsights(runId), loadSpatialTrend(runId)]);

  elements.video.src = `/api/runs/${encodeURIComponent(runId)}/source`;
  elements.runtime.textContent = String(
    selectedRun.selected_device || "Pending",
  ).toUpperCase();
  elements.runStatus.textContent =
    `${selectedRun.frames_usable || 0}/${selectedRun.frames_seen || 0} geometry candidates · ${mappingValidationLabel(selectedRun.mapping_validation, selectedRun.team_validation, selectedRun.spatial_validation)}`;
  elements.provenance.textContent = JSON.stringify(selectedRun, null, 2);
  await loadReplayAlignment();
  document.body.classList.remove("loading");
  elements.videoModes.disabled = false;
  updateReplay();
}

function showError(error) {
  const message =
    error instanceof Error
      ? error.message
      : "The replay is unavailable. Check the local validation artifacts.";
  coachInsights = [];
  spatialTrend = null;
  renderSpatialTrend(null);
  renderDecision({
    state: "no_reliable_view",
    headline: "Replay evidence is unavailable",
    explanation: message,
    suggested_review: null,
    tradeoff: null,
    evidence_strength: "insufficient",
  });
  elements.pitchMessage.hidden = false;
  elements.pitchMessage.textContent = message;
  elements.qualityBanner.hidden = false;
  elements.qualityBanner.textContent = "Replay unavailable";
  elements.qualityBanner.className = "quality-banner withheld";
  elements.sourceStatus.textContent = "Replay unavailable";
  elements.videoModes.disabled = true;
  drawVideoOverlay(null);
  document.body.classList.remove("loading");
}

async function start() {
  const intelligenceRequest = loadOpponentIntelligence();
  const modelRequest = loadModelEvidence();
  try {
    const response = await fetch("/api/runs");
    const runs = await responseJson(
      response,
      "Control Room could not reach the local replay service.",
    );
    if (!runs.length) {
      throw new Error(
        "No replay evidence was found. Run a video validation to begin.",
      );
    }
    const visibleRuns = coachReplayOptions(runs);
    visibleRuns.forEach((run, index) => {
      const option = document.createElement("option");
      option.value = run.run_id;
      option.textContent = replayOptionLabel(run, index);
      elements.runSelect.append(option);
    });
    const defaultRun = selectDefaultReplay(visibleRuns);
    elements.runSelect.value = defaultRun.run_id;
    await loadRun(defaultRun.run_id);
  } catch (error) {
    showError(error);
  }
  await intelligenceRequest;
  await modelRequest;
}

elements.runSelect.addEventListener("change", async () => {
  try {
    await loadRun(elements.runSelect.value);
  } catch (error) {
    showError(error);
  }
});

elements.teamSelect.addEventListener("change", async () => {
  if (!selectedRun) return;
  try {
    await Promise.all([
      loadInsights(elements.runSelect.value),
      loadSpatialTrend(elements.runSelect.value),
    ]);
    updateReplay();
  } catch (error) {
    showError(error);
  }
});

elements.directionSelect.addEventListener("change", async () => {
  if (!selectedRun) return;
  await loadSpatialTrend(elements.runSelect.value);
});

elements.video.addEventListener("timeupdate", updateReplay);
elements.video.addEventListener("seeked", updateReplay);
elements.video.addEventListener("loadedmetadata", () => {
  const evidenceTime = initialEvidenceTime(
    frames,
    elements.video.currentTime,
    evidenceMaxDistanceSeconds,
  );
  if (Math.abs(evidenceTime - elements.video.currentTime) > 0.01) {
    elements.video.currentTime = evidenceTime;
  }
  drawVideoOverlay(currentFrame());
});
for (const input of elements.videoModeInputs) {
  input.addEventListener("change", () => {
    updateReplay();
  });
}
elements.frontierRisk.addEventListener("change", () => {
  if (intelligenceRun && frontierRows.length) {
    renderOpponentIntelligence(intelligenceRun, frontierRows);
    void loadHypotheses().then(() => loadLiveState(liveSequence));
  }
});
elements.hypothesisSelect.addEventListener("change", () => {
  activeHypothesisRoute = elements.hypothesisSelect.value;
  const selected = hypothesisCandidates.find(
    (hypothesis) => hypothesis.route === activeHypothesisRoute,
  );
  if (!selected) return;
  stopLiveReplay();
  renderHypothesis(selected);
  void loadLiveState(liveSequence);
});
elements.livePlay.addEventListener("click", startLiveReplay);
elements.livePause.addEventListener("click", stopLiveReplay);
elements.liveStep.addEventListener("click", () => {
  if (!liveReplayRun) return;
  stopLiveReplay();
  void loadLiveState(
    Math.min(Number(liveReplayRun.event_count) - 1, liveSequence + 1),
  );
});
elements.liveTimeline.addEventListener("change", () => {
  stopLiveReplay();
  void loadLiveState(Number(elements.liveTimeline.value));
});
elements.liveAlertList.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-alert-action]");
  if (!button) return;
  const alertId = button.dataset.alertId;
  const status = button.dataset.alertAction;
  const note = elements.liveAlertList.querySelector(
    `input[data-alert-note="${CSS.escape(alertId)}"]`,
  );
  void saveAlertDecision(alertId, status, note?.value ?? "").catch(() => {
    elements.liveAlertCount.textContent = "Decision could not be saved";
    elements.liveAlertQueue.removeAttribute("aria-busy");
  });
});
window.addEventListener("resize", () => {
  const frame = currentFrame();
  drawVideoOverlay(frame);
  drawPitch(frame);
});

start();
