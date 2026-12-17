"""Independent quality gates for causal ball-occlusion recovery."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from statistics import median
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.ball_occlusion import BallOcclusionConfig
from control_room_vision.contracts import (
    BallEvidenceSource,
    ObjectClass,
    TrackFrame,
)
from control_room_vision.gamestate import (
    BallDetectionBenchmark,
    GameStateAnnotation,
    GameStateSequence,
    evaluate_ball_detection,
)
from control_room_vision.spatial_model_evaluation import (
    SpatialModelEvaluation,
    SpatialModelGate,
    evaluate_spatial_model,
)
from control_room_vision.spatial_tactics import AttackingDirection


class BallOcclusionEvaluationModel(BaseModel):
    """Immutable evidence emitted by the occlusion-recovery gate."""

    model_config = ConfigDict(frozen=True)


class BallOcclusionGate(BallOcclusionEvaluationModel):
    """Pre-registered ball, tactical, and runtime thresholds."""

    minimum_combined_precision: float = Field(default=0.90, ge=0, le=1)
    minimum_combined_recall: float = Field(default=0.75, ge=0, le=1)
    maximum_combined_median_center_error_px: float = Field(
        default=10,
        ge=0,
    )
    minimum_forecast_references: int = Field(default=5, gt=0)
    forecast_match_tolerance_px: float = Field(default=25, gt=0)
    minimum_forecast_precision: float = Field(default=0.80, ge=0, le=1)
    maximum_forecast_median_center_error_px: float = Field(
        default=15,
        ge=0,
    )
    maximum_forecast_p95_center_error_px: float = Field(
        default=60,
        ge=0,
    )
    maximum_forecast_median_pitch_error_m: float = Field(
        default=2,
        ge=0,
    )
    maximum_forecast_p95_pitch_error_m: float = Field(default=8, ge=0)
    minimum_spatial_reference_states: int = Field(default=25, gt=0)
    minimum_spatial_reference_recall: float = Field(
        default=0.70,
        ge=0,
        le=1,
    )
    minimum_possession_team_agreement: float = Field(
        default=0.80,
        ge=0,
        le=1,
    )
    maximum_attack_potential_mae: float = Field(default=0.15, ge=0)
    maximum_defensive_stability_mae: float = Field(default=0.15, ge=0)
    maximum_sustainable_threat_mae: float = Field(default=0.15, ge=0)
    maximum_possession_agreement_regression: float = Field(
        default=0.03,
        ge=0,
        le=1,
    )
    maximum_runtime_ms_per_frame: float = Field(default=1.0, gt=0)


class ForecastBallMetrics(BallOcclusionEvaluationModel):
    """Forecast-only quality, kept separate from direct observations."""

    opportunities: int = Field(ge=0)
    published: int = Field(ge=0)
    coobserved: int = Field(ge=0)
    matched: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    median_center_error_px: float | None = Field(default=None, ge=0)
    p95_center_error_px: float | None = Field(default=None, ge=0)
    mapped_matches: int = Field(ge=0)
    median_pitch_error_m: float | None = Field(default=None, ge=0)
    p95_pitch_error_m: float | None = Field(default=None, ge=0)


class BallOcclusionEvaluation(BallOcclusionEvaluationModel):
    """Complete observed, forecast, tactical, and operational evidence."""

    schema_version: Literal["1.0"] = "1.0"
    evaluation: Literal["causal_ball_occlusion_recovery"] = (
        "causal_ball_occlusion_recovery"
    )
    model_run_id: str = Field(min_length=1)
    sequence: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    status: Literal["passed", "failed", "insufficient_reference"]
    config: BallOcclusionConfig
    gate: BallOcclusionGate
    observed_ball: BallDetectionBenchmark
    combined_ball: BallDetectionBenchmark
    forecast_metrics: ForecastBallMetrics
    observed_spatial: SpatialModelEvaluation
    recovered_spatial: SpatialModelEvaluation
    possession_agreement_regression: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    runtime_ms_per_frame: float = Field(ge=0)
    reasons: tuple[str, ...]
    limitations: tuple[str, ...]


def _box_center(annotation: GameStateAnnotation) -> tuple[float, float]:
    return (
        (annotation.box.x_min + annotation.box.x_max) / 2,
        (annotation.box.y_min + annotation.box.y_max) / 2,
    )


def _forecast_metrics(
    observed_frames: list[TrackFrame],
    recovered_frames: list[TrackFrame],
    sequence: GameStateSequence,
    *,
    maximum_center_error_px: float,
) -> ForecastBallMetrics:
    observed_by_frame = {
        frame.frame_index: frame for frame in observed_frames
    }
    truth_by_frame: dict[int, list[GameStateAnnotation]] = defaultdict(list)
    for annotation in sequence.annotations:
        if (
            annotation.object_class is ObjectClass.BALL
            and annotation.frame_index in observed_by_frame
        ):
            truth_by_frame[annotation.frame_index].append(annotation)
    opportunities = sum(
        bool(truth_by_frame.get(frame_index))
        and not any(
            item.object_class is ObjectClass.BALL
            and item.evidence_source is BallEvidenceSource.OBSERVED
            for item in frame.objects
        )
        for frame_index, frame in observed_by_frame.items()
    )

    published = 0
    coobserved = 0
    matched = 0
    center_errors: list[float] = []
    pitch_errors: list[float] = []
    for frame in recovered_frames:
        forecasts = [
            item
            for item in frame.objects
            if (
                item.object_class is ObjectClass.BALL
                and item.evidence_source is BallEvidenceSource.FORECAST
            )
        ]
        if not forecasts:
            continue
        published += 1
        truth = truth_by_frame.get(frame.frame_index, [])
        prediction = max(forecasts, key=lambda item: item.confidence)
        if not truth or prediction.image_box is None:
            continue
        coobserved += 1
        prediction_x = (
            prediction.image_box.x_min + prediction.image_box.x_max
        ) / 2
        prediction_y = (
            prediction.image_box.y_min + prediction.image_box.y_max
        ) / 2
        center_error, annotation = min(
            (
                (
                    float(
                        np.hypot(
                            prediction_x - _box_center(item)[0],
                            prediction_y - _box_center(item)[1],
                        )
                    ),
                    item,
                )
                for item in truth
            ),
            key=lambda item: item[0],
        )
        center_errors.append(center_error)
        if center_error > maximum_center_error_px:
            continue
        matched += 1
        if prediction.pitch_x is not None and prediction.pitch_y is not None:
            pitch_errors.append(
                float(
                    np.hypot(
                        prediction.pitch_x - annotation.pitch_x,
                        prediction.pitch_y - annotation.pitch_y,
                    )
                )
            )

    return ForecastBallMetrics(
        opportunities=opportunities,
        published=published,
        coobserved=coobserved,
        matched=matched,
        precision=matched / published if published else 0,
        median_center_error_px=(
            median(center_errors) if center_errors else None
        ),
        p95_center_error_px=(
            float(np.percentile(center_errors, 95))
            if center_errors
            else None
        ),
        mapped_matches=len(pitch_errors),
        median_pitch_error_m=(
            median(pitch_errors) if pitch_errors else None
        ),
        p95_pitch_error_m=(
            float(np.percentile(pitch_errors, 95))
            if pitch_errors
            else None
        ),
    )


def _below(value: float | None, minimum: float) -> bool:
    return value is None or value < minimum


def _above(value: float | None, maximum: float) -> bool:
    return value is None or value > maximum


def evaluate_ball_occlusion_recovery(
    *,
    observed_frames: list[TrackFrame],
    recovered_frames: list[TrackFrame],
    sequence: GameStateSequence,
    reference_frames: list[TrackFrame],
    model_run_id: str,
    attacking_directions: Mapping[int, AttackingDirection],
    config: BallOcclusionConfig,
    gate: BallOcclusionGate,
    runtime_ms_per_frame: float,
) -> BallOcclusionEvaluation:
    """Apply pre-registered gates without selecting a recovery parameter."""

    if [item.frame_index for item in observed_frames] != [
        item.frame_index for item in recovered_frames
    ]:
        raise ValueError("observed and recovered frame indices differ")
    combined_ball = evaluate_ball_detection(recovered_frames, sequence)
    observed_ball = evaluate_ball_detection(observed_frames, sequence)
    forecast = _forecast_metrics(
        observed_frames,
        recovered_frames,
        sequence,
        maximum_center_error_px=gate.forecast_match_tolerance_px,
    )
    spatial_gate = SpatialModelGate(
        minimum_reference_states=gate.minimum_spatial_reference_states,
        minimum_reference_state_recall=(
            gate.minimum_spatial_reference_recall
        ),
        minimum_possession_team_agreement=(
            gate.minimum_possession_team_agreement
        ),
        maximum_attack_potential_mae=(
            gate.maximum_attack_potential_mae
        ),
        maximum_defensive_stability_mae=(
            gate.maximum_defensive_stability_mae
        ),
        maximum_sustainable_threat_mae=(
            gate.maximum_sustainable_threat_mae
        ),
    )
    observed_spatial = evaluate_spatial_model(
        observed_frames,
        reference_frames,
        model_run_id=f"{model_run_id}-observed",
        sequence=sequence.name,
        dataset_version=sequence.version,
        attacking_directions=attacking_directions,
        gate=spatial_gate,
    )
    recovered_spatial = evaluate_spatial_model(
        recovered_frames,
        reference_frames,
        model_run_id=f"{model_run_id}-recovered",
        sequence=sequence.name,
        dataset_version=sequence.version,
        attacking_directions=attacking_directions,
        gate=spatial_gate,
    )
    regression = None
    if (
        observed_spatial.possession_team_agreement is not None
        and recovered_spatial.possession_team_agreement is not None
    ):
        regression = max(
            0,
            observed_spatial.possession_team_agreement
            - recovered_spatial.possession_team_agreement,
        )

    if forecast.opportunities < gate.minimum_forecast_references:
        reasons = ("forecast_reference_below_5",)
        status: Literal[
            "passed",
            "failed",
            "insufficient_reference",
        ] = "insufficient_reference"
    else:
        reason_values: list[str] = []
        if combined_ball.precision < gate.minimum_combined_precision:
            reason_values.append("combined_precision_below_threshold")
        if combined_ball.recall < gate.minimum_combined_recall:
            reason_values.append("combined_recall_below_threshold")
        if _above(
            combined_ball.median_center_error_px,
            gate.maximum_combined_median_center_error_px,
        ):
            reason_values.append(
                "combined_median_center_error_above_threshold"
            )
        if forecast.precision < gate.minimum_forecast_precision:
            reason_values.append("forecast_precision_below_threshold")
        if _above(
            forecast.median_center_error_px,
            gate.maximum_forecast_median_center_error_px,
        ):
            reason_values.append(
                "forecast_median_center_error_above_threshold"
            )
        if _above(
            forecast.p95_center_error_px,
            gate.maximum_forecast_p95_center_error_px,
        ):
            reason_values.append(
                "forecast_p95_center_error_above_threshold"
            )
        if _above(
            forecast.median_pitch_error_m,
            gate.maximum_forecast_median_pitch_error_m,
        ):
            reason_values.append(
                "forecast_median_pitch_error_above_threshold"
            )
        if _above(
            forecast.p95_pitch_error_m,
            gate.maximum_forecast_p95_pitch_error_m,
        ):
            reason_values.append(
                "forecast_p95_pitch_error_above_threshold"
            )
        if _below(
            recovered_spatial.reference_state_recall,
            gate.minimum_spatial_reference_recall,
        ):
            reason_values.append(
                "spatial_reference_recall_below_threshold"
            )
        if _below(
            recovered_spatial.possession_team_agreement,
            gate.minimum_possession_team_agreement,
        ):
            reason_values.append(
                "possession_team_agreement_below_threshold"
            )
        if _above(
            recovered_spatial.attack_potential_mae,
            gate.maximum_attack_potential_mae,
        ):
            reason_values.append("attack_potential_mae_above_threshold")
        if _above(
            recovered_spatial.defensive_stability_mae,
            gate.maximum_defensive_stability_mae,
        ):
            reason_values.append(
                "defensive_stability_mae_above_threshold"
            )
        if _above(
            recovered_spatial.sustainable_threat_mae,
            gate.maximum_sustainable_threat_mae,
        ):
            reason_values.append(
                "sustainable_threat_mae_above_threshold"
            )
        if (
            regression is None
            or regression
            > gate.maximum_possession_agreement_regression
        ):
            reason_values.append(
                "possession_agreement_regression_above_threshold"
            )
        if runtime_ms_per_frame > gate.maximum_runtime_ms_per_frame:
            reason_values.append("runtime_above_threshold")
        reasons = tuple(reason_values)
        status = "failed" if reasons else "passed"

    return BallOcclusionEvaluation(
        model_run_id=model_run_id,
        sequence=sequence.name,
        dataset_version=sequence.version,
        status=status,
        config=config,
        gate=gate,
        observed_ball=observed_ball,
        combined_ball=combined_ball,
        forecast_metrics=forecast,
        observed_spatial=observed_spatial,
        recovered_spatial=recovered_spatial,
        possession_agreement_regression=regression,
        runtime_ms_per_frame=runtime_ms_per_frame,
        reasons=reasons,
        limitations=(
            "Forecasts use only past calibrated ball observations.",
            "Forecast-only metrics remain separate from direct detections.",
            "Passing one sequence does not establish cross-match performance.",
        ),
    )
