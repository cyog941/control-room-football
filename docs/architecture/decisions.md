# Architecture Decisions

## External Research Models Remain Replaceable

The Roboflow Sports-compatible adapter proves model compatibility but does not define the product boundary. All tactical code consumes versioned Control Room contracts. Commercial deployment can replace Ultralytics and the external weights without rewriting calibration, quality, spatial control, persistence, or the analyst experience.

## Quality Gates Precede Tactical Claims

A fitted homography is not sufficient. A frame becomes authoritative only when calibration quality, tracked-object presence, and in-pitch projection coverage pass. Failed frames retain inspectable detections but publish no spatial coordinates. This prevents a plausible-looking radar from laundering bad geometry.

## Dedicated Ball Path

The player detector is not trusted to recover the ball. A separate high-resolution model uses overlapping sliced inference and publishes one highest-confidence observed ball. Short gaps may be interpolated only when bounded by real observations in the same camera shot.

## Visible-Area Control

Voronoi and time-to-arrival outputs describe only visible, calibrated, classified players. The persisted label is `visible-area estimate`. Broadcast or handheld video does not justify inventing off-camera teammates.

## Replay Before Live

The first analyst interface reads frozen artifacts and synchronizes them to historical source video. Model inference never runs in the browser. Live-feed adapters, latency budgets, and analyst alerting remain separate later milestones.

## Lean Local Runtime

Research inference runs natively on Apple MPS because Docker Desktop does not expose Apple GPU acceleration to Linux containers. Docker packages the CPU API/dashboard surface; footage, weights, and artifacts are mounted at runtime and remain untracked.
