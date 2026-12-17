from control_room_vision.contracts import (
    BallEvidenceSource,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.spatial_tactics import (
    SpatialTacticalState,
    derive_spatial_tactical_state,
    summarize_spatial_trend,
)


def tracked_object(
    track_id: int,
    object_class: ObjectClass,
    *,
    team_id: int | None,
    x: float,
    y: float,
    evidence_source: BallEvidenceSource = BallEvidenceSource.OBSERVED,
    evidence_age_frames: int = 0,
    evidence_reliability: float = 1,
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        object_class=object_class,
        team_id=team_id,
        confidence=1.0,
        image_x=x * 10,
        image_y=y * 10,
        pitch_x=x,
        pitch_y=y,
        evidence_source=evidence_source,
        evidence_age_frames=evidence_age_frames,
        evidence_reliability=evidence_reliability,
    )


def tactical_frame(
    *,
    include_ball: bool = True,
    forecast_ball: bool = False,
) -> TrackFrame:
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
                evidence_source=(
                    BallEvidenceSource.FORECAST
                    if forecast_ball
                    else BallEvidenceSource.OBSERVED
                ),
                evidence_age_frames=2 if forecast_ball else 0,
                evidence_reliability=0.65**2 if forecast_ball else 1,
            )
        )
    return TrackFrame(
        match_id="reference",
        frame_index=100,
        timestamp_s=4.0,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=1.0,
            calibration=1.0,
            visibility=0.5,
            usable=True,
        ),
        objects=tuple(objects),
    )


def state(
    index: int,
    *,
    attack_potential: float,
    defensive_stability: float,
    forecast_ball: bool = False,
) -> SpatialTacticalState:
    return SpatialTacticalState(
        match_id="reference",
        frame_index=index,
        timestamp_s=index / 10,
        possession_team_id=0,
        attacking_direction=1,
        ball_x=60,
        ball_y=34,
        visible_teammates=4,
        visible_opponents=4,
        nearest_player_distance_m=0.5,
        territorial_progress=0.57,
        forward_control=0.6,
        box_occupancy=0,
        visible_rest_defenders=3,
        own_half_control=0.7,
        attack_potential=attack_potential,
        defensive_stability=defensive_stability,
        sustainable_threat=attack_potential * defensive_stability,
        ball_evidence_source=(
            BallEvidenceSource.FORECAST
            if forecast_ball
            else BallEvidenceSource.OBSERVED
        ),
        ball_evidence_age_frames=2 if forecast_ball else 0,
        evidence_reliability=0.65**2 if forecast_ball else 1,
        limitations="Visible-player spatial proxy, not xG.",
    )


def test_spatial_tactical_state_pairs_attack_with_visible_rest_defence() -> None:
    result = derive_spatial_tactical_state(
        tactical_frame(),
        previous=None,
        attacking_directions={0: 1, 1: -1},
    )

    assert result is not None
    assert result.possession_team_id == 0
    assert result.visible_rest_defenders == 3
    assert 0 <= result.attack_potential <= 1
    assert 0 <= result.defensive_stability <= 1
    assert result.sustainable_threat == (
        result.attack_potential * result.defensive_stability
    )
    assert result.ball_evidence_source is BallEvidenceSource.OBSERVED
    assert result.ball_evidence_age_frames == 0
    assert result.evidence_reliability == 1


def test_spatial_tactical_state_preserves_forecast_ball_evidence() -> None:
    result = derive_spatial_tactical_state(
        tactical_frame(forecast_ball=True),
        previous=None,
        attacking_directions={0: 1, 1: -1},
    )

    assert result is not None
    assert result.ball_evidence_source is BallEvidenceSource.FORECAST
    assert result.ball_evidence_age_frames == 2
    assert result.evidence_reliability == 0.65**2


def test_spatial_tactical_state_withholds_without_a_visible_ball() -> None:
    result = derive_spatial_tactical_state(
        tactical_frame(include_ball=False),
        previous=None,
        attacking_directions={0: 1, 1: -1},
    )

    assert result is None


def test_spatial_trend_separates_sustainable_gain_from_structural_risk() -> None:
    sustainable = [
        state(
            index,
            attack_potential=0.3 if index < 15 else 0.5,
            defensive_stability=0.8,
        )
        for index in range(30)
    ]
    exposed = [
        state(
            index,
            attack_potential=0.3 if index < 15 else 0.5,
            defensive_stability=0.8 if index < 15 else 0.45,
        )
        for index in range(30)
    ]

    sustainable_trend = summarize_spatial_trend(sustainable, team_id=0)
    exposed_trend = summarize_spatial_trend(exposed, team_id=0)

    assert sustainable_trend is not None
    assert sustainable_trend.state == "sustainable_opportunity"
    assert exposed_trend is not None
    assert exposed_trend.state == "structural_risk"


def test_spatial_trend_reports_observed_and_forecast_support_separately() -> None:
    states = [
        state(
            index,
            attack_potential=0.4,
            defensive_stability=0.8,
            forecast_ball=index >= 23,
        )
        for index in range(25)
    ]

    trend = summarize_spatial_trend(states, team_id=0)

    assert trend is not None
    assert trend.sample_size == 25
    assert trend.observed_sample_size == 23
    assert trend.forecast_sample_size == 2
    assert trend.minimum_evidence_reliability == 0.65**2
