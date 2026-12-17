"""Reproducible quality metrics for the video-to-tactical-state pipeline."""

import json
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class BenchmarkInputs(BaseModel):
    """Label-derived counts and sequences required for transparent evaluation."""

    model_config = ConfigDict(frozen=True)

    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    team_correct: int = Field(ge=0)
    team_total: int = Field(ge=0)
    predicted_track_ids: tuple[tuple[int | None, ...], ...] = ()
    calibration_errors_m: tuple[float, ...] = ()
    stationary_track_x_m: tuple[tuple[float, ...], ...] = ()
    usable_frames: int = Field(ge=0)
    total_frames: int = Field(gt=0)
    frames_processed: int = Field(ge=0)
    processing_seconds: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.usable_frames > self.total_frames:
            raise ValueError("usable_frames cannot exceed total_frames")
        if self.team_correct > self.team_total:
            raise ValueError("team_correct cannot exceed team_total")
        return self


class BenchmarkResult(BaseModel):
    """Comparable CV quality, coverage, stability, and throughput metrics."""

    model_config = ConfigDict(frozen=True)

    detection_precision: float
    detection_recall: float
    team_accuracy: float
    identity_switches: int
    calibration_median_error_m: float | None
    coordinate_jitter_m: float | None
    usable_frame_coverage: float
    processing_fps: float


def _safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _identity_switches(sequences: tuple[tuple[int | None, ...], ...]) -> int:
    switches = 0
    for sequence in sequences:
        previous: int | None = None
        for predicted_id in sequence:
            if predicted_id is None:
                continue
            if previous is not None and predicted_id != previous:
                switches += 1
            previous = predicted_id
    return switches


def _coordinate_jitter(tracks: tuple[tuple[float, ...], ...]) -> float | None:
    deviations = [float(np.std(track)) for track in tracks if len(track) >= 2]
    return float(np.mean(deviations)) if deviations else None


def evaluate_benchmark(inputs: BenchmarkInputs) -> BenchmarkResult:
    """Calculate metrics without hiding missing evidence behind invented values."""

    precision_denominator = inputs.true_positives + inputs.false_positives
    recall_denominator = inputs.true_positives + inputs.false_negatives
    return BenchmarkResult(
        detection_precision=_safe_ratio(inputs.true_positives, precision_denominator),
        detection_recall=_safe_ratio(inputs.true_positives, recall_denominator),
        team_accuracy=_safe_ratio(inputs.team_correct, inputs.team_total),
        identity_switches=_identity_switches(inputs.predicted_track_ids),
        calibration_median_error_m=(
            float(np.median(inputs.calibration_errors_m))
            if inputs.calibration_errors_m
            else None
        ),
        coordinate_jitter_m=_coordinate_jitter(inputs.stationary_track_x_m),
        usable_frame_coverage=inputs.usable_frames / inputs.total_frames,
        processing_fps=inputs.frames_processed / inputs.processing_seconds,
    )


def evaluate_benchmark_file(input_path: Path, output_path: Path) -> BenchmarkResult:
    """Evaluate a JSON annotation summary and write a versionable report."""

    inputs = BenchmarkInputs.model_validate_json(input_path.read_text())
    result = evaluate_benchmark(inputs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.model_dump(), indent=2, sort_keys=True) + "\n")
    return result

