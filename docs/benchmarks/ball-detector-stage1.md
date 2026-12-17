# Ball detector stage-one evaluation

## Outcome

The first compact ball detector **failed its untouched chronological test** and
must not be integrated as a validated model.

The validation-selected checkpoint looked promising inside the original
single-sequence split:

| Measure | Validation | Chronological test |
|---|---:|---:|
| Precision | 77.20% | 0.10% |
| Recall | 49.29% | 0.90% |
| mAP50 | 50.07% | 0.0014% |
| mAP50–95 | 22.51% | 0.00027% |

The model remained computationally suitable at approximately 13.9 milliseconds
per 640 × 640 test tile on Apple MPS. Speed is not the blocker; generalization
is.

The machine-readable result is
[`ball-detector-stage1-evaluation.json`](ball-detector-stage1-evaluation.json).

## What the held-out data exposed

The original frame ranges were disjoint, but all three ranges came from one
continuous 30-second sequence. Frames at the beginning of validation were
nearly adjacent to the end of training and retained the same camera regime.

A controlled diagnostic sampled every tenth validation frame:

- frames 500–530 produced genuine ball matches with best IoU from 0.738 to
  0.808;
- frame 540 degraded to 0.273 IoU; and
- frames 550–590 produced no ball match.

The aggregate validation recall of roughly 49% therefore described the familiar
half of that validation passage, not robust ball recognition.

The data construction also contained a spatial confound:

- training ball centres occupied x = 1255.5–1916.5 pixels;
- test ball centres occupied x = 633.0–1216.5 pixels;
- positive training crops began at a mean position of (1070.0, 165.6); and
- selected hard-negative crops began at a mean position of (434.8, 6.2).

The later frames introduced central and lower camera views, larger balls,
motion blur, and more ball-at-foot contact. Those cases were poorly represented
in training.

## Corrective protocol

Stage two changes the evidence boundary rather than tuning a confidence
threshold:

1. Train on complete, diverse SoccerNet sequences.
2. Use the same deterministic full-frame tile grid for positive and negative
   training examples.
3. Tune on a separate complete validation sequence.
4. Reserve a complete, never-viewed sequence for one final test.
5. Run the selected checkpoint through full-frame tiled inference before
   allowing the tactical pipeline to consume it.

`SNGS-033` is now development-visible. It remains useful as the existing
product and spatial benchmark, but it cannot be presented again as an untouched
generalization test.
