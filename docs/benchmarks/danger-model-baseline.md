# Dangerous-transition model baseline

## Research question

Can a simple learned probability model estimate whether the opponent reaches a
dangerous state immediately after a possession ends more reliably than Control
Room's first transparent defensive-exposure heuristic?

The target is `opponent_dangerous_state_after_loss`. The evaluation occurs at
possession end and does not claim to make an early-possession live prediction.

## Data and split

The evaluation uses the first 12 Arsenal matches, ordered chronologically, from
the StatsBomb Open Data 2003/04 Premier League competition sample.

- Training: 8 complete matches.
- Validation: 2 complete matches, 442 possessions.
- Test: 2 complete matches, 414 possessions.
- Test prevalence: 13.5%.

No match appears in more than one split. Feature means and scales are calculated
from training data only. The model is selected using validation Brier score;
test metrics are reported afterward and do not drive selection.

## Features

The logistic baseline uses possession-end event features:

- Duration.
- Start and maximum x position.
- Forward progression.
- Action, pass, carry, and shot counts.
- Under-pressure rate.
- Set-piece, final-third-entry, and box-entry flags.

Realized transition distance, transition xG, and the target label are explicitly
excluded from the feature vector. Realized possession xG is also excluded.

## Held-out results

| Metric | Logistic | Transparent heuristic | Preference |
|---|---:|---:|---|
| Brier score | 0.113 | 0.125 | Lower |
| ROC-AUC | 0.658 | 0.467 | Higher |
| PR-AUC | 0.238 | 0.134 | Higher |
| Calibration error | 0.007 | 0.077 | Lower |
| Recall at 10% alert budget | 23.2% | 12.5% | Higher |

The logistic baseline was retained because its validation Brier score was
`0.122`, compared with `0.137` for the heuristic. It then improved every
reported test metric.

The alert-budget result means that if an analyst can inspect only the top 10%
of possession-end risk estimates, the logistic baseline retrieves 23.2% of all
dangerous outcomes in the test sample. That is an improvement over the
heuristic, but it is not yet strong enough for autonomous alert publication.

Reliability bins are persisted in the model report. In the four populated bins
below 40%, mean predicted probability remains within roughly 1.4 percentage
points of the observed rate. The highest 40–50% bin contains only two
possessions and is therefore visibly sample-limited.

## Interpretation

This result justifies retaining logistic regression as the next baseline. It
does not justify a complex neural model yet. The model produces probabilities,
not tactical language, and no recommendation is generated solely from its
score.

The strongest conclusion is architectural: Control Room can now compare model
families on identical match-isolated samples and publish the selection evidence
inside the analyst layer.

## Limitations

- Twelve matches from one team and season are a small research sample.
- Events do not describe complete off-ball rest-defence structure.
- Score state, player identity, opponent strength, and formation are omitted.
- Expected calibration error is sensitive to binning and sample size.
- The current gradient-descent implementation is intentionally small and
  inspectable; it is not a general-purpose ML framework.
- External-season and competition validation is still required.

## Next gate

Before introducing a gradient-boosted tree or PyTorch sequence model:

1. Expand to additional teams, seasons, and competitions.
2. Add score-state and phase-context features.
3. Produce reliability-bin artifacts and confidence intervals.
4. Evaluate recall at a fixed analyst alert budget.
5. Retain a more complex model only if validation and untouched test evidence
   demonstrate material improvement.
