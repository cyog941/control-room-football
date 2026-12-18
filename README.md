# Control Room

**Turn football match footage into a tactical replay.** When the camera angle can't support a position on the pitch, Control Room leaves it off the map.

![Control Room screen recording: a wide camera shows the top-down player positions; after a camera cut, the tactical map withholds those positions while image-space tracking still works.](docs/media/control-room-demo.gif)

*Actual Coach View, using an original synthetic clip and prepared tracks to show the switch. No model inference or real-match performance is shown.*

[Try the sample](#try-the-sample) · [See the benchmark](#what-we-tested) · [Explore the implementation](docs/technical-notes.md)

## Try the sample

Start with a replay that already has data. No match download, model weights, API keys, or GPU. You'll need [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv can install it).

```bash
git clone https://github.com/cyog941/control-room-football.git
cd control-room-football
sh scripts/run-showcase.sh
```

Open [localhost:8000](http://127.0.0.1:8000). Select **Tactical**, press play, and watch what happens at **0:06**. Then switch to **Tracking**: the image-space boxes are still there, even though the pitch won't show positions it can't support.

## What we tested

| Check | Result | Scope |
| --- | --- | --- |
| Released v7 ball tracking | **95.9% precision · 90.5% recall** | [750 frames from one held-out SoccerNet sequence](docs/benchmarks/ball-detector-v7-spatial-evaluation.json), not league-wide accuracy |
| Pitch mapping | Retains image-space tracks and withholds invalid pitch positions | [Projection quality check](docs/benchmarks/external-homography-quality-gate.json) |
| Historical event replay | Deterministic replay with pause, step, seek, and reconnect | [Replay stream and validation](docs/benchmarks/replay-stream.md) |

The [v8 decision](docs/benchmarks/ball-reacquisition-v8-product-decision.json) explains why a promising experimental policy did not replace v7: it recovered more tactical states but introduced more ball-position errors on the product test clip.

## Run your own replay

- **Match video:** follow the [video and model setup](docs/technical-notes.md#development) to generate player and ball tracks and a synchronized pitch view from footage you have permission to use.
- **Match events:** try the [StatsBomb Open Data walkthrough](docs/technical-notes.md#opponent-intelligence) without model weights. Use event replay to test a match plan, review alerts, and build a halftime brief from the evidence you confirm or pin.

## Scope and data

Research prototype for **historical replay**, not a live feed. It doesn't infer player identity or claim to know where off-camera players are. The video and event pipelines run independently unless the same match passes clock alignment.

Real match footage and model weights are not bundled. The synthetic sample is not a model evaluation. Review the applicable terms for [SoccerNet](https://github.com/SoccerNet/sn-gamestate), [StatsBomb Open Data](https://github.com/statsbomb/open-data), the [MUVY sample](https://doi.org/10.5281/zenodo.13883315), and the [optional research models](docs/methodology/real-video-validation.md) before reuse or redistribution. This repository does not currently grant a separate open-source license.

If this approach to football replay is useful to you, star the repo to follow the project.
