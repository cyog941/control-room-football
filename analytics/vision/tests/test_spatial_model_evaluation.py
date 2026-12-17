from control_room_vision.contracts import (
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.spatial_model_evaluation import (
    SpatialModelGate,
    evaluate_spatial_model,
)


def tracked_object(
    track_id: int,
    object_class: ObjectClass,
    *,
    team_id: int | None,
    x: float,
    y: float,
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        object_class=object_class,
        team_id=team_id,
        confidence=1,
        image_x=x * 10,
        image_y=y * 10,
        pitch_x=x,
        pitch_y=y,
    )


def tactical_frames(*, include_ball: bool = True) -> list[TrackFrame]:
    objects = [
        tracked_object(
            index,
            ObjectClass.PLAYER,
            team_id=0,
            x=x,
            y=y,
        )
        for index, (x, y) in enumerate(
            ((60, 34), (45, 20), (35, 34), (25, 48)),
            start=1,
        )
    ]
    objects.extend(
        tracked_object(
            index,
            ObjectClass.PLAYER,
            team_id=1,
            x=x,
            y=y,
        )
        for index, (x, y) in enumerate(
            ((68, 34), (72, 18), (78, 34), (82, 50)),
            start=10,
        )
    )
    if include_ball:
        objects.append(
            tracked_object(
                99,
                ObjectClass.BALL,
                team_id=None,
                x=60.5,
                y=34,
            )
        )
    return [
        TrackFrame(
            match_id="model-window",
            frame_index=index,
            timestamp_s=index / 10,
            source_width=1920,
            source_height=1080,
            quality=FrameQuality(
                perception=1,
                calibration=1,
                visibility=0.5,
                usable=True,
            ),
            objects=tuple(objects),
        )
        for index in range(30)
    ]


def test_spatial_model_gate_passes_identical_sufficient_evidence() -> None:
    frames = tactical_frames()

    report = evaluate_spatial_model(
        frames,
        frames,
        model_run_id="identical-model",
        sequence="reference",
        dataset_version="1.3",
        attacking_directions={0: 1, 1: -1},
        gate=SpatialModelGate(),
    )

    assert report.status == "passed"
    assert report.overlapping_frame_count == 30
    assert report.reference_state_count == 30
    assert report.model_state_count == 30
    assert report.reference_state_recall == 1
    assert report.possession_team_agreement == 1
    assert report.attack_potential_mae == 0
    assert report.defensive_stability_mae == 0
    assert report.sustainable_threat_mae == 0
    assert report.reasons == ()


def test_spatial_model_gate_withholds_without_reference_state_coverage() -> None:
    report = evaluate_spatial_model(
        tactical_frames(),
        tactical_frames(include_ball=False),
        model_run_id="unsupported-window",
        sequence="reference",
        dataset_version="1.3",
        attacking_directions={0: 1, 1: -1},
        gate=SpatialModelGate(),
    )

    assert report.status == "insufficient_reference"
    assert report.reference_state_count == 0
    assert report.model_state_count == 30
    assert report.unsupported_model_state_count == 30
    assert report.reference_state_recall is None
    assert report.possession_team_agreement is None
    assert report.reasons == ("reference_state_count_below_25",)
