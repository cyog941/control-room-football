"""Leakage-safe, inspectable binary-model evaluation primitives."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from control_room_vision.possessions import PossessionSummary

type FloatArray = NDArray[np.float64]

DANGER_FEATURE_NAMES = (
    "duration_s",
    "start_x",
    "max_x",
    "progression_m",
    "action_count",
    "pass_count",
    "carry_count",
    "under_pressure_rate",
    "set_piece",
    "final_third_entry",
    "box_entry",
    "shot_count",
)


@dataclass(frozen=True, slots=True)
class ModelRow:
    """One model-ready observation with an explicit match boundary."""

    match_id: str
    features: tuple[float, ...]
    target: int


@dataclass(frozen=True, slots=True)
class MatchSplit:
    """Chronological match-isolated rows."""

    train: tuple[ModelRow, ...]
    validation: tuple[ModelRow, ...]
    test: tuple[ModelRow, ...]


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Probability quality on one immutable evaluation sample."""

    sample_size: int
    prevalence: float
    brier_score: float
    roc_auc: float
    pr_auc: float
    calibration_error: float
    recall_at_10pct_alert_budget: float
    reliability_bins: tuple["ReliabilityBin", ...]


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """Observed rate inside one predicted-probability interval."""

    lower_bound: float
    upper_bound: float
    sample_size: int
    mean_probability: float
    observed_rate: float


@dataclass(frozen=True, slots=True)
class LogisticEvaluation:
    """Held-out probability metrics and reproducible fitted parameters."""

    train_sample_size: int
    test_sample_size: int
    test_prevalence: float
    brier_score: float
    roc_auc: float
    pr_auc: float
    calibration_error: float
    recall_at_10pct_alert_budget: float
    reliability_bins: tuple[ReliabilityBin, ...]
    intercept: float
    coefficients: FloatArray
    feature_means: FloatArray
    feature_scales: FloatArray


def danger_model_rows(
    possessions: list[PossessionSummary],
) -> list[ModelRow]:
    """Build pre-transition features for danger immediately after possession."""

    return [
        ModelRow(
            match_id=possession.match_id,
            features=(
                possession.duration_s,
                possession.start_x or 0.0,
                possession.max_x or 0.0,
                possession.progression_m or 0.0,
                float(possession.action_count),
                float(possession.pass_count),
                float(possession.carry_count),
                possession.under_pressure_rate,
                float(possession.set_piece),
                float(possession.final_third_entry),
                float(possession.box_entry),
                float(possession.shot_count),
            ),
            target=int(possession.opponent_dangerous_state_after_loss),
        )
        for possession in possessions
    ]


def split_rows_by_match(
    rows: list[ModelRow],
    *,
    match_order: tuple[str, ...],
    validation_match_count: int,
    test_match_count: int,
) -> MatchSplit:
    """Split chronologically without allowing a match to cross boundaries."""

    if validation_match_count < 1 or test_match_count < 1:
        raise ValueError("validation and test splits require at least one match")
    train_count = (
        len(match_order) - validation_match_count - test_match_count
    )
    if train_count < 1:
        raise ValueError("at least one training match is required")
    train_ids = set(match_order[:train_count])
    validation_ids = set(
        match_order[train_count : train_count + validation_match_count]
    )
    test_ids = set(match_order[-test_match_count:])
    known_ids = train_ids | validation_ids | test_ids
    unknown = {row.match_id for row in rows} - known_ids
    if unknown:
        raise ValueError(f"rows contain unordered matches: {sorted(unknown)}")
    return MatchSplit(
        train=tuple(row for row in rows if row.match_id in train_ids),
        validation=tuple(
            row for row in rows if row.match_id in validation_ids
        ),
        test=tuple(row for row in rows if row.match_id in test_ids),
    )


def _matrix(rows: list[ModelRow]) -> tuple[FloatArray, FloatArray]:
    if not rows:
        raise ValueError("model evaluation requires non-empty rows")
    width = len(rows[0].features)
    if width == 0 or any(len(row.features) != width for row in rows):
        raise ValueError("model rows require consistent non-empty features")
    features = np.asarray([row.features for row in rows], dtype=np.float64)
    targets = np.asarray([row.target for row in rows], dtype=np.float64)
    if not np.isin(targets, (0.0, 1.0)).all():
        raise ValueError("binary targets must be zero or one")
    return features, targets


def _sigmoid(values: FloatArray) -> FloatArray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _roc_auc(targets: FloatArray, probabilities: FloatArray) -> float:
    positives = probabilities[targets == 1]
    negatives = probabilities[targets == 0]
    if not len(positives) or not len(negatives):
        return 0.5
    comparisons = (
        (positives[:, None] > negatives[None, :]).mean()
        + 0.5 * (positives[:, None] == negatives[None, :]).mean()
    )
    return float(comparisons)


def _pr_auc(targets: FloatArray, probabilities: FloatArray) -> float:
    if not targets.sum():
        return 0.0
    order = np.argsort(-probabilities)
    ordered = targets[order]
    true_positives = np.cumsum(ordered)
    precision = true_positives / np.arange(1, len(ordered) + 1)
    return float((precision * ordered).sum() / targets.sum())


def _calibration_error(
    targets: FloatArray,
    probabilities: FloatArray,
    *,
    bins: int = 10,
) -> float:
    total = len(targets)
    error = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        selected = (probabilities >= low) & (
            probabilities <= high if index == bins - 1 else probabilities < high
        )
        count = int(selected.sum())
        if count:
            error += (
                count
                / total
                * abs(
                    float(probabilities[selected].mean())
                    - float(targets[selected].mean())
                )
            )
    return error


def evaluate_probabilities(
    rows: list[ModelRow],
    probabilities: FloatArray,
) -> BinaryMetrics:
    """Evaluate any probability baseline against the same labelled rows."""

    _, targets = _matrix(rows)
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != targets.shape:
        raise ValueError("one probability is required for every row")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("probabilities must be between zero and one")
    bin_rows: list[ReliabilityBin] = []
    for index in range(10):
        low = index / 10
        high = (index + 1) / 10
        selected = (values >= low) & (
            values <= high if index == 9 else values < high
        )
        count = int(selected.sum())
        if count:
            bin_rows.append(
                ReliabilityBin(
                    lower_bound=low,
                    upper_bound=high,
                    sample_size=count,
                    mean_probability=float(values[selected].mean()),
                    observed_rate=float(targets[selected].mean()),
                )
            )
    budget_count = max(1, math.ceil(len(rows) * 0.1))
    alert_indices = np.argsort(-values)[:budget_count]
    positive_count = float(targets.sum())
    recall = (
        float(targets[alert_indices].sum() / positive_count)
        if positive_count
        else 0.0
    )
    return BinaryMetrics(
        sample_size=len(rows),
        prevalence=float(targets.mean()),
        brier_score=float(np.mean((values - targets) ** 2)),
        roc_auc=_roc_auc(targets, values),
        pr_auc=_pr_auc(targets, values),
        calibration_error=_calibration_error(targets, values),
        recall_at_10pct_alert_budget=recall,
        reliability_bins=tuple(bin_rows),
    )


def fit_and_evaluate_logistic(
    train_rows: list[ModelRow],
    test_rows: list[ModelRow],
    *,
    learning_rate: float = 0.1,
    iterations: int = 2000,
    l2_penalty: float = 0.01,
) -> LogisticEvaluation:
    """Fit only on training rows and publish held-out probability metrics."""

    train_x, train_y = _matrix(train_rows)
    test_x, test_y = _matrix(test_rows)
    if train_x.shape[1] != test_x.shape[1]:
        raise ValueError("train and test feature widths must match")
    means = train_x.mean(axis=0)
    scales = train_x.std(axis=0)
    scales[scales < 1e-12] = 1.0
    normalized_train = (train_x - means) / scales
    normalized_test = (test_x - means) / scales
    coefficients = np.zeros(train_x.shape[1], dtype=np.float64)
    prevalence = float(np.clip(train_y.mean(), 1e-6, 1 - 1e-6))
    intercept = float(np.log(prevalence / (1 - prevalence)))
    for _ in range(iterations):
        probabilities = _sigmoid(
            intercept + normalized_train @ coefficients
        )
        residual = probabilities - train_y
        intercept -= learning_rate * float(residual.mean())
        gradient = (
            normalized_train.T @ residual / len(train_y)
            + l2_penalty * coefficients
        )
        coefficients -= learning_rate * gradient
    test_probabilities = _sigmoid(
        intercept + normalized_test @ coefficients
    )
    metrics = evaluate_probabilities(test_rows, test_probabilities)
    return LogisticEvaluation(
        train_sample_size=len(train_rows),
        test_sample_size=len(test_rows),
        test_prevalence=float(test_y.mean()),
        brier_score=metrics.brier_score,
        roc_auc=metrics.roc_auc,
        pr_auc=metrics.pr_auc,
        calibration_error=metrics.calibration_error,
        recall_at_10pct_alert_budget=metrics.recall_at_10pct_alert_budget,
        reliability_bins=metrics.reliability_bins,
        intercept=intercept,
        coefficients=coefficients,
        feature_means=means,
        feature_scales=scales,
    )
