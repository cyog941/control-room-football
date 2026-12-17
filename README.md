# Control Room

**A football replay lab that shows what the camera saw, what the models measured, and what a coach can act on.**

Control Room turns historical match video into player and ball tracks, a top-down pitch view, and tactical evidence. When the pitch calibration fails, the tactical overlay disappears instead of showing positions it can't support.

![Illustrated Control Room workflow: a source camera view leads to a top-down tactical pitch; weak calibration withholds pitch positions.](docs/media/control-room-overview.svg)

[Run locally](#run-locally) · [See the benchmark](#what-we-tested) · [Read the technical walkthrough](docs/technical-notes.md)

## What you can do

- **Review a match from two angles.** Play source video beside a top-down view. Switch between clean video, measured detections, and a tactical overlay that only appears when the pitch coordinates are reliable.
- **Test a match plan against a replay.** Use historical event data to compare attacking routes against defensive exposure. Step through possessions and see what supports or weakens the plan.
- **Build a halftime brief from evidence.** Confirm, dismiss, or pin alerts and add context. The brief keeps confirmed or pinned evidence and leaves dismissed alerts out.

## Run locally

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/cyog941/control-room-football.git
cd control-room-football
CONTROL_ROOM_REPOSITORY_ROOT="$PWD" \
CONTROL_ROOM_ARTIFACTS_ROOT="$PWD/artifacts" \
PYTHONPATH="apps/api:analytics/vision/src" \
uv run --frozen --all-packages --extra dashboard --no-dev \
  uvicorn control_room_api.main:app --host 127.0.0.1 --port 8000
```

Open [localhost:8000](http://127.0.0.1:8000). The app starts without bundled footage or weights, so the replay list is empty until you generate a run.

- **Try historical event replay without model weights:** follow the [StatsBomb Open Data walkthrough](docs/technical-notes.md#opponent-intelligence).
- **Try video tracking:** use the [sample video and model setup](docs/technical-notes.md#development). The full workflow records the source, model versions, and quality checks alongside its outputs.

## What we tested

| Check | Result | Scope |
| --- | --- | --- |
| Released v7 ball tracking | **95.9% precision · 90.5% recall** | [750 frames from one held-out SoccerNet sequence](docs/benchmarks/ball-detector-v7-spatial-evaluation.json), not league-wide accuracy |
| Pitch mapping | Retains image-space tracks and withholds invalid pitch positions | [Projection quality check](docs/benchmarks/external-homography-quality-gate.json) |
| Historical event replay | Deterministic replay with pause, step, seek, and reconnect | [Replay stream and validation](docs/benchmarks/replay-stream.md) |

The [v8 decision](docs/benchmarks/ball-reacquisition-v8-product-decision.json) explains why a promising experimental policy did not replace v7: it recovered more tactical states but introduced more ball-position errors on the product test clip.

## Scope and data

Research prototype for **historical replay**, not a live feed. It doesn't infer player identity or claim to know where off-camera players are. The video and event pipelines run independently unless the same match passes clock alignment.

Footage, model weights, and generated replay artifacts are not bundled. Review the applicable terms for [SoccerNet](https://github.com/SoccerNet/sn-gamestate), [StatsBomb Open Data](https://github.com/statsbomb/open-data), the [MUVY sample](https://doi.org/10.5281/zenodo.13883315), and the [optional research models](docs/methodology/real-video-validation.md) before reuse or redistribution. This repository does not currently grant a separate open-source license.

If you're building explainable sports analytics, star the project to follow the experiments.
