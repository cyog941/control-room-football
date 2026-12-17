import pytest
from control_room_vision.benchmark import BenchmarkInputs, evaluate_benchmark
from pydantic import ValidationError


def inputs(**overrides: object) -> BenchmarkInputs:
    values: dict[str, object] = {
        "true_positives": 8,
        "false_positives": 2,
        "false_negatives": 2,
        "team_correct": 7,
        "team_total": 8,
        "predicted_track_ids": ((4, 4, 9, 9), (2, None, 2, 2)),
        "calibration_errors_m": (0.2, 0.4, 0.6),
        "stationary_track_x_m": ((50.0, 50.5, 49.5),),
        "usable_frames": 80,
        "total_frames": 100,
        "frames_processed": 250,
        "processing_seconds": 10.0,
    }
    values.update(overrides)
    return BenchmarkInputs.model_validate(values)


def test_benchmark_calculates_core_quality_metrics() -> None:
    result = evaluate_benchmark(inputs())

    assert result.detection_precision == pytest.approx(0.8)
    assert result.detection_recall == pytest.approx(0.8)
    assert result.team_accuracy == pytest.approx(0.875)
    assert result.identity_switches == 1
    assert result.calibration_median_error_m == pytest.approx(0.4)
    assert result.usable_frame_coverage == pytest.approx(0.8)
    assert result.processing_fps == pytest.approx(25)
    assert result.coordinate_jitter_m > 0


def test_missing_track_observation_does_not_count_as_identity_switch() -> None:
    result = evaluate_benchmark(
        inputs(predicted_track_ids=((4, None, 4, None, 4),))
    )

    assert result.identity_switches == 0


def test_benchmark_rejects_usable_frames_above_total() -> None:
    with pytest.raises(ValidationError, match="usable_frames"):
        inputs(usable_frames=101)


def test_benchmark_rejects_zero_processing_duration() -> None:
    with pytest.raises(ValidationError):
        inputs(processing_seconds=0)

