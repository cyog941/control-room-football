"""Persisted heuristic-versus-logistic dangerous-transition evaluation."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.modeling import (
    DANGER_FEATURE_NAMES,
    BinaryMetrics,
    LogisticEvaluation,
    danger_model_rows,
    evaluate_probabilities,
    fit_and_evaluate_logistic,
    split_rows_by_match,
)
from control_room_vision.possessions import PossessionSummary
from control_room_vision.sustainable import estimate_sustainable_possession


@dataclass(frozen=True, slots=True)
class DangerEvaluationConfig:
    """Chronological split and output destination."""

    match_order: tuple[str, ...]
    validation_match_count: int
    test_match_count: int
    output: Path


class EvaluationModel(BaseModel):
    """Immutable persisted evaluation boundary."""

    model_config = ConfigDict(frozen=True)


class MetricReport(EvaluationModel):
    """Serializable probability metrics."""

    sample_size: int = Field(gt=0)
    prevalence: float = Field(ge=0, le=1)
    brier_score: float = Field(ge=0, le=1)
    roc_auc: float = Field(ge=0, le=1)
    pr_auc: float = Field(ge=0, le=1)
    calibration_error: float = Field(ge=0, le=1)
    recall_at_10pct_alert_budget: float = Field(ge=0, le=1)
    reliability_bins: tuple["ReliabilityBinReport", ...]


class ReliabilityBinReport(EvaluationModel):
    """Serializable calibration-bin evidence."""

    lower_bound: float = Field(ge=0, le=1)
    upper_bound: float = Field(ge=0, le=1)
    sample_size: int = Field(gt=0)
    mean_probability: float = Field(ge=0, le=1)
    observed_rate: float = Field(ge=0, le=1)


class DangerModelReport(EvaluationModel):
    """Reproducible held-out comparison and model-selection evidence."""

    schema_version: Literal["1.0"] = "1.0"
    model_version: Literal["danger_logistic_v1"] = "danger_logistic_v1"
    target: Literal[
        "opponent_dangerous_state_after_loss"
    ] = "opponent_dangerous_state_after_loss"
    created_at: str = Field(min_length=1)
    feature_names: tuple[str, ...]
    train_match_ids: tuple[str, ...]
    validation_match_ids: tuple[str, ...]
    test_match_ids: tuple[str, ...]
    logistic_validation: MetricReport
    logistic_test: MetricReport
    heuristic_validation: MetricReport
    heuristic_test: MetricReport
    selection_basis: Literal[
        "validation_brier_score"
    ] = "validation_brier_score"
    selected_model: Literal["logistic", "transparent_heuristic"]
    intercept: float
    coefficients: tuple[float, ...]
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    limitations: tuple[str, ...]


def _metric_report(metrics: BinaryMetrics) -> MetricReport:
    return MetricReport(
        sample_size=metrics.sample_size,
        prevalence=metrics.prevalence,
        brier_score=metrics.brier_score,
        roc_auc=metrics.roc_auc,
        pr_auc=metrics.pr_auc,
        calibration_error=metrics.calibration_error,
        recall_at_10pct_alert_budget=(
            metrics.recall_at_10pct_alert_budget
        ),
        reliability_bins=tuple(
            ReliabilityBinReport(
                lower_bound=item.lower_bound,
                upper_bound=item.upper_bound,
                sample_size=item.sample_size,
                mean_probability=item.mean_probability,
                observed_rate=item.observed_rate,
            )
            for item in metrics.reliability_bins
        ),
    )


def _logistic_metrics(result: LogisticEvaluation) -> MetricReport:
    return MetricReport(
        sample_size=result.test_sample_size,
        prevalence=result.test_prevalence,
        brier_score=result.brier_score,
        roc_auc=result.roc_auc,
        pr_auc=result.pr_auc,
        calibration_error=result.calibration_error,
        recall_at_10pct_alert_budget=(
            result.recall_at_10pct_alert_budget
        ),
        reliability_bins=tuple(
            ReliabilityBinReport(
                lower_bound=item.lower_bound,
                upper_bound=item.upper_bound,
                sample_size=item.sample_size,
                mean_probability=item.mean_probability,
                observed_rate=item.observed_rate,
            )
            for item in result.reliability_bins
        ),
    )


def _heuristic_metrics(
    possessions: list[PossessionSummary],
) -> MetricReport:
    rows = danger_model_rows(possessions)
    probabilities = np.asarray(
        [
            estimate_sustainable_possession(
                possession
            ).defensive_exposure_probability
            for possession in possessions
        ],
        dtype=np.float64,
    )
    return _metric_report(evaluate_probabilities(rows, probabilities))


def evaluate_danger_model(
    possessions: list[PossessionSummary],
    config: DangerEvaluationConfig,
) -> DangerModelReport:
    """Compare models with match-isolated validation and test samples."""

    split = split_rows_by_match(
        danger_model_rows(possessions),
        match_order=config.match_order,
        validation_match_count=config.validation_match_count,
        test_match_count=config.test_match_count,
    )
    train_rows = list(split.train)
    validation_rows = list(split.validation)
    test_rows = list(split.test)
    logistic_validation = fit_and_evaluate_logistic(
        train_rows,
        validation_rows,
    )
    logistic_test = fit_and_evaluate_logistic(train_rows, test_rows)
    validation_ids = {
        row.match_id for row in validation_rows
    }
    test_ids = {row.match_id for row in test_rows}
    validation_possessions = [
        item for item in possessions if item.match_id in validation_ids
    ]
    test_possessions = [
        item for item in possessions if item.match_id in test_ids
    ]
    heuristic_validation = _heuristic_metrics(validation_possessions)
    heuristic_test = _heuristic_metrics(test_possessions)
    logistic_validation_report = _logistic_metrics(logistic_validation)
    selected: Literal["logistic", "transparent_heuristic"] = (
        "logistic"
        if logistic_validation_report.brier_score
        < heuristic_validation.brier_score
        else "transparent_heuristic"
    )
    train_count = (
        len(config.match_order)
        - config.validation_match_count
        - config.test_match_count
    )
    report = DangerModelReport(
        created_at=datetime.now(UTC).isoformat(),
        feature_names=DANGER_FEATURE_NAMES,
        train_match_ids=config.match_order[:train_count],
        validation_match_ids=config.match_order[
            train_count : train_count + config.validation_match_count
        ],
        test_match_ids=config.match_order[-config.test_match_count :],
        logistic_validation=logistic_validation_report,
        logistic_test=_logistic_metrics(logistic_test),
        heuristic_validation=heuristic_validation,
        heuristic_test=heuristic_test,
        selected_model=selected,
        intercept=logistic_test.intercept,
        coefficients=tuple(float(value) for value in logistic_test.coefficients),
        feature_means=tuple(float(value) for value in logistic_test.feature_means),
        feature_scales=tuple(float(value) for value in logistic_test.feature_scales),
        limitations=(
            "Event-data model evaluated at possession end; it does not include "
            "complete off-ball rest-defence structure.",
            "Model selection uses validation Brier score only; test metrics are "
            "reported for final comparison and must not drive tuning.",
            "Probabilities support analyst review and do not generate tactical "
            "recommendations on their own.",
        ),
    )
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(report.model_dump_json(indent=2) + "\n")
    return report
