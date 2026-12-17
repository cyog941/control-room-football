const validModes = new Set(["clean", "tracking", "tactical"]);


function finitePositive(value) {
  return Number.isFinite(value) && value > 0;
}


function titleCase(value) {
  const text = String(value ?? "object").replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}


export function initialEvidenceTime(frames, currentTime, maxDistance) {
  const safeCurrent = Number.isFinite(currentTime) ? Math.max(0, currentTime) : 0;
  if (!Array.isArray(frames) || frames.length === 0) return safeCurrent;
  let nearestDistance = Number.POSITIVE_INFINITY;
  for (const frame of frames) {
    const timestamp = Number(frame?.timestamp_s);
    if (!Number.isFinite(timestamp)) continue;
    nearestDistance = Math.min(nearestDistance, Math.abs(timestamp - safeCurrent));
  }
  if (nearestDistance <= maxDistance) return safeCurrent;
  const preferredFrame =
    frames.find((frame) => frame?.quality?.usable === true) ?? frames[0];
  const firstTimestamp = Number(preferredFrame?.timestamp_s);
  return Number.isFinite(firstTimestamp) ? Math.max(0, firstTimestamp) : safeCurrent;
}


export function containRect(
  sourceWidth,
  sourceHeight,
  viewportWidth,
  viewportHeight,
) {
  if (
    !finitePositive(sourceWidth) ||
    !finitePositive(sourceHeight) ||
    !finitePositive(viewportWidth) ||
    !finitePositive(viewportHeight)
  ) {
    return { x: 0, y: 0, width: 0, height: 0, scale: 0 };
  }
  const scale = Math.min(
    viewportWidth / sourceWidth,
    viewportHeight / sourceHeight,
  );
  const width = sourceWidth * scale;
  const height = sourceHeight * scale;
  return {
    x: (viewportWidth - width) / 2,
    y: (viewportHeight - height) / 2,
    width,
    height,
    scale,
  };
}


export function mapImageBox(box, source, viewport) {
  if (!box) return null;
  const rect = containRect(
    Number(source?.width),
    Number(source?.height),
    Number(viewport?.width),
    Number(viewport?.height),
  );
  if (rect.scale === 0) return null;
  const xMin = Number(box.x_min);
  const yMin = Number(box.y_min);
  const xMax = Number(box.x_max);
  const yMax = Number(box.y_max);
  if (
    ![xMin, yMin, xMax, yMax].every(Number.isFinite) ||
    xMax <= xMin ||
    yMax <= yMin
  ) {
    return null;
  }
  return {
    x: rect.x + xMin * rect.scale,
    y: rect.y + yMin * rect.scale,
    width: (xMax - xMin) * rect.scale,
    height: (yMax - yMin) * rect.scale,
  };
}


export function placeOverlayLabel(
  anchor,
  labelWidth,
  labelHeight,
  viewport,
  occupied,
) {
  const maxX = Math.max(2, viewport.width - labelWidth - 2);
  const maxY = Math.max(2, viewport.height - labelHeight - 2);
  const clampX = (value) => Math.min(Math.max(2, value), maxX);
  const clampY = (value) => Math.min(Math.max(2, value), maxY);
  const horizontal = [
    anchor.x,
    anchor.x - labelWidth,
    anchor.x - labelWidth / 2,
  ];
  const vertical = [
    anchor.y - labelHeight,
    anchor.y + 2,
    anchor.y - labelHeight * 2 - 2,
    anchor.y + labelHeight + 4,
  ];
  const candidates = [];
  for (const y of vertical) {
    for (const x of horizontal) {
      candidates.push({
        x: clampX(x),
        y: clampY(y),
        width: labelWidth,
        height: labelHeight,
      });
    }
  }
  const overlaps = (candidate, other) =>
    candidate.x < other.x + other.width + 2 &&
    candidate.x + candidate.width + 2 > other.x &&
    candidate.y < other.y + other.height + 2 &&
    candidate.y + candidate.height + 2 > other.y;
  return (
    candidates.find(
      (candidate) => !occupied.some((other) => overlaps(candidate, other)),
    ) ?? candidates[0]
  );
}


export function overlayObjects(frame, mode, mappingValidation = "passed") {
  if (!validModes.has(mode) || mode === "clean") return [];
  const objects = Array.isArray(frame?.objects) ? frame.objects : [];
  if (mode === "tracking") return objects;
  if (mappingValidation !== "passed") return [];
  return objects.filter(
    (object) =>
      Number.isFinite(object?.pitch_x) && Number.isFinite(object?.pitch_y),
  );
}


export function overlayStatus(frame, mode, mappingValidation = "passed") {
  if (mode === "clean") {
    return {
      source: "Original footage",
      banner: null,
      bannerClass: "",
    };
  }
  if (!frame) {
    return {
      source: "Outside measured window",
      banner: "No measured evidence at this time",
      bannerClass: "withheld",
    };
  }
  if (mode === "tracking") {
    const count = Array.isArray(frame.objects) ? frame.objects.length : 0;
    return {
      source: `${count} measured ${count === 1 ? "object" : "objects"}`,
      banner: "Tracking evidence available",
      bannerClass: "measured",
    };
  }
  if (mappingValidation !== "passed") {
    return {
      source:
        mappingValidation === "failed"
          ? "Pitch map failed professional validation"
          : "Pitch map requires professional validation",
      banner: "Tactical overlay withheld",
      bannerClass: "withheld",
    };
  }
  if (frame.quality?.usable) {
    return {
      source: "Evidence aligned",
      banner: "Tactical evidence available",
      bannerClass: "available",
    };
  }
  return {
    source: "Pitch alignment unavailable",
    banner: "Tactical overlay withheld",
    bannerClass: "withheld",
  };
}


export function overlayPresentation(object, fps = 25) {
  const estimated =
    object?.object_class === "ball" &&
    object?.evidence_source === "forecast";
  if (!estimated) {
    return { estimated: false, label: null, lineDash: [], opacity: 1 };
  }
  const age = Math.min(
    2,
    Math.max(1, Number(object.evidence_age_frames) || 1),
  );
  const safeFps = Number.isFinite(fps) && fps > 0 ? fps : 25;
  return {
    estimated: true,
    label: `Estimated · ${(age / safeFps).toFixed(2)}s`,
    lineDash: [5, 4],
    opacity: 0.62,
  };
}


export function overlayLabel(object, mode, ourTeamId, compact = false) {
  const presentation = overlayPresentation(object);
  if (presentation.label) return presentation.label;
  if (mode === "tactical") {
    if (object?.object_class === "ball") return "Ball";
    if (object?.object_class === "referee") return "Official";
    if (object?.team_id === ourTeamId) {
      return `Our · ${object.track_id}`;
    }
    if (object?.team_id === 0 || object?.team_id === 1) {
      return `Opp · ${object.track_id}`;
    }
  }
  const confidence = Number.isFinite(object?.confidence)
    ? ` · ${Math.round(object.confidence * 100)}%`
    : "";
  const classLabel = {
    ball: "Ball",
    goalkeeper: "GK",
    player: "P",
    referee: "Ref",
  }[object?.object_class] ?? titleCase(object?.object_class);
  if (object?.object_class === "ball") {
    return compact ? classLabel : `${classLabel}${confidence}`;
  }
  const separator = classLabel.length <= 3 ? "" : " ";
  if (compact) {
    return `${classLabel}${separator}${object?.track_id ?? ""}`.trim();
  }
  return `${classLabel}${separator}${object?.track_id ?? ""}${confidence}`.trim();
}
