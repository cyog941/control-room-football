from collections.abc import Mapping

from control_room_api.coach import (
    CoachReviewMode,
    CoachState,
    EvidenceStrength,
    derive_coach_insight,
)
from control_room_vision.contracts import (
    BallEvidenceSource,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)


def track_frame(
    *,
    usable: bool = True,
    ball_source: BallEvidenceSource | None = BallEvidenceSource.OBSERVED,
) -> TrackFrame:
    objects: tuple[TrackedObject, ...] = ()
    if usable and ball_source is not None:
        forecast = ball_source is BallEvidenceSource.FORECAST
        objects = (
            TrackedObject(
                track_id=900_000,
                object_class=ObjectClass.BALL,
                confidence=0.2,
                image_x=600,
                image_y=400,
                pitch_x=50,
                pitch_y=30,
                evidence_source=ball_source,
                evidence_age_frames=2 if forecast else 0,
                evidence_reliability=0.65**2 if forecast else 1,
            ),
        )
    return TrackFrame(
        match_id="demo",
        frame_index=600,
        timestamp_s=20.02,
        source_width=1280,
        source_height=720,
        quality=FrameQuality(
            perception=0.9,
            calibration=0.85 if usable else 0.1,
            visibility=0.7,
            usable=usable,
            reasons=() if usable else ("pitch_alignment_failed",),
        ),
        objects=objects,
    )


def control_row(
    *,
    team_zero: float,
    visible_players: int = 14,
    available: bool = True,
) -> Mapping[str, object]:
    return {
        "frame_index": 600,
        "timestamp_s": 20.02,
        "available": available,
        "visible_players": visible_players,
        "team_zero_control_share": team_zero,
        "team_one_control_share": 1 - team_zero,
    }


def test_unusable_frame_withholds_tactical_review() -> None:
    insight = derive_coach_insight(
        track_frame(usable=False),
        control_row(team_zero=0.8),
        our_team_id=0,
    )

    assert insight.state is CoachState.NO_RELIABLE_VIEW
    assert insight.evidence_strength is EvidenceStrength.INSUFFICIENT
    assert insight.suggested_review is None
    assert insight.tradeoff is None


def test_missing_control_withholds_tactical_review() -> None:
    insight = derive_coach_insight(track_frame(), None, our_team_id=0)

    assert insight.state is CoachState.NO_RELIABLE_VIEW
    assert insight.headline == "No reliable tactical view for this moment"
    assert insight.suggested_review is None


def test_opponent_arrival_advantage_at_threshold_becomes_threat() -> None:
    insight = derive_coach_insight(
        track_frame(),
        control_row(team_zero=0.35, visible_players=13),
        our_team_id=0,
    )

    assert insight.state is CoachState.THREAT
    assert insight.evidence_strength is EvidenceStrength.LIMITED
    assert insight.suggested_review == (
        "Review team compactness before increasing pressure."
    )
    assert insight.evidence.our_control_share == 0.35
    assert insight.evidence.opponent_control_share == 0.65


def test_our_arrival_advantage_at_threshold_becomes_opportunity() -> None:
    insight = derive_coach_insight(
        track_frame(),
        control_row(team_zero=0.65),
        our_team_id=0,
    )

    assert insight.state is CoachState.OPPORTUNITY
    assert insight.review_mode is CoachReviewMode.ACT
    assert insight.evidence_strength is EvidenceStrength.STRONG
    assert insight.evidence.ball_evidence_source == "observed"
    assert insight.evidence.ball_evidence_age_frames == 0
    assert insight.evidence.ball_evidence_reliability == 1
    assert insight.tradeoff == (
        "Committing another player forward may weaken protection behind the ball."
    )


def test_neither_team_at_threshold_becomes_balanced() -> None:
    insight = derive_coach_insight(
        track_frame(),
        control_row(team_zero=0.5),
        our_team_id=0,
    )

    assert insight.state is CoachState.BALANCED
    assert insight.evidence.our_control_share == 0.5


def test_switching_our_team_reverses_interpretation_without_changing_data() -> None:
    row = control_row(team_zero=0.7)

    team_zero = derive_coach_insight(track_frame(), row, our_team_id=0)
    team_one = derive_coach_insight(track_frame(), row, our_team_id=1)

    assert team_zero.state is CoachState.OPPORTUNITY
    assert team_one.state is CoachState.THREAT
    assert team_zero.evidence.our_control_share == team_one.evidence.opponent_control_share


def test_unvalidated_team_separation_withholds_relative_claim() -> None:
    insight = derive_coach_insight(
        track_frame(),
        control_row(team_zero=0.7),
        our_team_id=0,
        team_validated=False,
    )

    assert insight.state is CoachState.NO_RELIABLE_VIEW
    assert (
        insight.explanation
        == "Team separation has not passed professional-footage validation."
    )


def test_forecast_ball_limits_coach_output_to_monitoring() -> None:
    insight = derive_coach_insight(
        track_frame(ball_source=BallEvidenceSource.FORECAST),
        control_row(team_zero=0.7),
        our_team_id=0,
    )

    assert insight.state is CoachState.OPPORTUNITY
    assert insight.review_mode is CoachReviewMode.MONITOR
    assert insight.evidence_strength is EvidenceStrength.LIMITED
    assert insight.suggested_review == (
        "Monitor the next direct ball observation before changing the structure."
    )
    assert insight.tradeoff == (
        "The ball position is estimated for this moment and may change on "
        "reacquisition."
    )
    assert insight.evidence.ball_evidence_source == "forecast"
    assert insight.evidence.ball_evidence_age_frames == 2
    assert insight.evidence.ball_evidence_reliability == 0.65**2


def test_missing_ball_limits_coach_output_to_monitoring() -> None:
    insight = derive_coach_insight(
        track_frame(ball_source=None),
        control_row(team_zero=0.7),
        our_team_id=0,
    )

    assert insight.review_mode is CoachReviewMode.MONITOR
    assert insight.evidence_strength is EvidenceStrength.LIMITED
    assert insight.evidence.ball_evidence_source == "missing"
    assert insight.evidence.ball_evidence_reliability == 0
