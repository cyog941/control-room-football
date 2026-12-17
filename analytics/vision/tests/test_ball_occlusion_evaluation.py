from collections.abc import Mapping

import pytest
from control_room_vision.ball_occlusion import BallOcclusionConfig
from control_room_vision.ball_occlusion_evaluation import (
    BallOcclusionGate,
    evaluate_ball_occlusion_recovery,
)
from control_room_vision.contracts import (
    BallEvidenceSource,
    BoundingBox,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.gamestate import (
    GameStateAnnotation,
    GameStateSequence,
    build_reference_track_frames,
)


def box(
    x: float,
    y: float,
    *,
    offset_x: float = 0,
) -> BoundingBox:
    return BoundingBox(
        x_min=x * 10 - 2 + offset_x,
        y_min=y * 10 - 4,
        x_max=x * 10 + 2 + offset_x,
        y_max=y * 10,
    )


def tracked(
    track_id: int,
    object_class: ObjectClass,
    *,
    team_id: int | None,
    x: float,
    y: float,
    image_offset_x: float = 1,
    evidence_source: BallEvidenceSource = BallEvidenceSource.OBSERVED,
) -> TrackedObject:
    forecast = evidence_source is BallEvidenceSource.FORECAST
    return TrackedObject(
        track_id=track_id,
        object_class=object_class,
        team_id=team_id,
        confidence=1,
        image_box=box(x, y, offset_x=image_offset_x),
        image_x=x * 10 + image_offset_x,
        image_y=y * 10,
        pitch_x=x,
        pitch_y=y,
        evidence_source=evidence_source,
        evidence_age_frames=1 if forecast else 0,
        evidence_reliability=0.65 if forecast else 1,
    )


def players() -> tuple[TrackedObject, ...]:
    team_zero = tuple(
        tracked(
            index,
            ObjectClass.PLAYER,
            team_id=0,
            x=x,
            y=y,
        )
        for index, (x, y) in enumerate(
            ((50, 34), (40, 20), (30, 34), (20, 48)),
            start=1,
        )
    )
    team_one = tuple(
        tracked(
            index,
            ObjectClass.PLAYER,
            team_id=1,
            x=x,
            y=y,
        )
        for index, (x, y) in enumerate(
            ((60, 34), (70, 18), (80, 34), (90, 50)),
            start=10,
        )
    )
    return (*team_zero, *team_one)


def model_frame(
    frame_index: int,
    *,
    ball: TrackedObject | None,
) -> TrackFrame:
    return TrackFrame(
        match_id="evaluation",
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=1,
            calibration=1,
            visibility=0.5,
            usable=True,
        ),
        objects=players() if ball is None else (*players(), ball),
    )


def reference_sequence() -> GameStateSequence:
    annotations: list[GameStateAnnotation] = []
    team_zero = ((1, 50, 34), (2, 40, 20), (3, 30, 34), (4, 20, 48))
    team_one = ((10, 60, 34), (11, 70, 18), (12, 80, 34), (13, 90, 50))
    for frame_index in range(30):
        for track_id, x, y in team_zero:
            annotations.append(
                GameStateAnnotation(
                    frame_index=frame_index,
                    detection_id=f"{frame_index}-right-{track_id}",
                    track_id=track_id,
                    object_class=ObjectClass.PLAYER,
                    box=box(x, y),
                    pitch_x=x,
                    pitch_y=y,
                    team_label="right",
                )
            )
        for track_id, x, y in team_one:
            annotations.append(
                GameStateAnnotation(
                    frame_index=frame_index,
                    detection_id=f"{frame_index}-left-{track_id}",
                    track_id=track_id,
                    object_class=ObjectClass.PLAYER,
                    box=box(x, y),
                    pitch_x=x,
                    pitch_y=y,
                    team_label="left",
                )
            )
        annotations.append(
            GameStateAnnotation(
                frame_index=frame_index,
                detection_id=f"{frame_index}-ball",
                track_id=99,
                object_class=ObjectClass.BALL,
                box=box(50.5, 34),
                pitch_x=50.5,
                pitch_y=34,
            )
        )
    return GameStateSequence(
        name="evaluation",
        version="1.3",
        annotations=tuple(annotations),
    )


def evaluation_frames(
    *,
    opportunity_indices: tuple[int, ...] = (10, 11, 12, 13, 14),
    missing_recovered_indices: frozenset[int] = frozenset(),
    possession_flip_indices: frozenset[int] = frozenset(),
) -> tuple[list[TrackFrame], list[TrackFrame]]:
    observed: list[TrackFrame] = []
    recovered: list[TrackFrame] = []
    for frame_index in range(30):
        direct = tracked(
            99,
            ObjectClass.BALL,
            team_id=None,
            x=50.5,
            y=34,
        )
        if frame_index not in opportunity_indices:
            observed.append(model_frame(frame_index, ball=direct))
            recovered.append(model_frame(frame_index, ball=direct))
            continue
        observed.append(model_frame(frame_index, ball=None))
        if frame_index in missing_recovered_indices:
            recovered.append(model_frame(frame_index, ball=None))
            continue
        forecast_index = opportunity_indices.index(frame_index)
        forecast = tracked(
            99,
            ObjectClass.BALL,
            team_id=None,
            x=(
                60
                if frame_index in possession_flip_indices
                else 51.5
            ),
            y=34,
            image_offset_x=20 if forecast_index == 4 else 0,
            evidence_source=BallEvidenceSource.FORECAST,
        )
        recovered.append(model_frame(frame_index, ball=forecast))
    return observed, recovered


def evaluate(
    *,
    gate: BallOcclusionGate | None = None,
    opportunity_indices: tuple[int, ...] = (10, 11, 12, 13, 14),
    missing_recovered_indices: frozenset[int] = frozenset(),
    possession_flip_indices: frozenset[int] = frozenset(),
    runtime_ms_per_frame: float = 0.5,
):
    sequence = reference_sequence()
    observed, recovered = evaluation_frames(
        opportunity_indices=opportunity_indices,
        missing_recovered_indices=missing_recovered_indices,
        possession_flip_indices=possession_flip_indices,
    )
    references = build_reference_track_frames(
        sequence,
        fps=25,
        source_width=1920,
        source_height=1080,
        team_zero_label="right",
    )
    return evaluate_ball_occlusion_recovery(
        observed_frames=observed,
        recovered_frames=recovered,
        sequence=sequence,
        reference_frames=references,
        model_run_id="evaluation-run",
        attacking_directions={0: 1, 1: -1},
        config=BallOcclusionConfig(),
        gate=gate or BallOcclusionGate(),
        runtime_ms_per_frame=runtime_ms_per_frame,
    )


def test_evaluation_passes_combined_forecast_and_tactical_gates() -> None:
    report = evaluate()

    assert report.status == "passed"
    assert report.reasons == ()
    assert report.forecast_metrics.opportunities == 5
    assert report.forecast_metrics.published == 5
    assert report.forecast_metrics.matched == 4
    assert report.forecast_metrics.precision == 0.8
    assert report.combined_ball.precision == pytest.approx(29 / 30)
    assert report.combined_ball.recall == pytest.approx(29 / 30)
    assert report.recovered_spatial.reference_state_recall == 1
    assert report.possession_agreement_regression == 0


def test_evaluation_withholds_when_forecast_reference_is_insufficient() -> None:
    report = evaluate(opportunity_indices=(10, 11, 12, 13))

    assert report.status == "insufficient_reference"
    assert report.reasons == ("forecast_reference_below_5",)


@pytest.mark.parametrize(
    ("gate_updates", "reason"),
    [
        (
            {"minimum_combined_precision": 0.98},
            "combined_precision_below_threshold",
        ),
        (
            {"minimum_combined_recall": 0.98},
            "combined_recall_below_threshold",
        ),
        (
            {"maximum_combined_median_center_error_px": 0.5},
            "combined_median_center_error_above_threshold",
        ),
        (
            {"minimum_forecast_precision": 0.81},
            "forecast_precision_below_threshold",
        ),
        (
            {"maximum_forecast_median_center_error_px": 9},
            "forecast_median_center_error_above_threshold",
        ),
        (
            {"maximum_forecast_p95_center_error_px": 25},
            "forecast_p95_center_error_above_threshold",
        ),
        (
            {"maximum_forecast_median_pitch_error_m": 0.5},
            "forecast_median_pitch_error_above_threshold",
        ),
        (
            {"maximum_forecast_p95_pitch_error_m": 0.5},
            "forecast_p95_pitch_error_above_threshold",
        ),
    ],
)
def test_evaluation_reports_each_accuracy_gate_failure(
    gate_updates: Mapping[str, float],
    reason: str,
) -> None:
    gate = BallOcclusionGate().model_copy(update=dict(gate_updates))

    report = evaluate(gate=gate)

    assert report.status == "failed"
    assert reason in report.reasons


def test_evaluation_reports_spatial_recall_failure() -> None:
    gate = BallOcclusionGate().model_copy(
        update={"minimum_spatial_reference_recall": 1.0}
    )

    report = evaluate(
        gate=gate,
        missing_recovered_indices=frozenset({14}),
    )

    assert report.status == "failed"
    assert "spatial_reference_recall_below_threshold" in report.reasons


def test_evaluation_rejects_possession_agreement_regression() -> None:
    report = evaluate(possession_flip_indices=frozenset({10}))

    assert report.status == "failed"
    assert "possession_agreement_regression_above_threshold" in report.reasons


def test_evaluation_rejects_runtime_above_the_frozen_budget() -> None:
    report = evaluate(runtime_ms_per_frame=1.01)

    assert report.status == "failed"
    assert report.reasons == ("runtime_above_threshold",)
