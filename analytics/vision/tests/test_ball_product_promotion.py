from control_room_vision.ball_product_promotion import (
    assess_ball_product_promotion,
)
from control_room_vision.gamestate import BallDetectionBenchmark
from control_room_vision.spatial_model_evaluation import (
    SpatialModelEvaluation,
    SpatialModelGate,
)


def _ball(
    *,
    precision: float,
    recall: float,
    p95_center_error_px: float,
) -> BallDetectionBenchmark:
    return BallDetectionBenchmark(
        sequence="SNGS-033",
        dataset_version="1.3",
        status="passed",
        ground_truth_ball_frames=30,
        predicted_ball_frames=27,
        coobserved_ball_frames=27,
        image_matched_ball_frames=27,
        precision=precision,
        recall=recall,
        median_center_error_px=2,
        p95_center_error_px=p95_center_error_px,
        mapped_image_matches=27,
        median_pitch_error_m=0.2,
    )


def _spatial(
    *,
    state_recall: float,
    possession_agreement: float,
) -> SpatialModelEvaluation:
    return SpatialModelEvaluation(
        model_run_id="product-window",
        sequence="SNGS-033",
        dataset_version="1.3",
        status="passed",
        gate=SpatialModelGate(),
        attacking_directions={0: 1, 1: -1},
        model_frame_count=30,
        reference_frame_count=750,
        overlapping_frame_count=30,
        reference_state_count=30,
        model_state_count=30,
        jointly_observed_state_count=30,
        possession_agreement_count=27,
        unsupported_model_state_count=0,
        reference_state_recall=state_recall,
        possession_team_agreement=possession_agreement,
        attack_potential_mae=0.03,
        defensive_stability_mae=0.03,
        sustainable_threat_mae=0.03,
        reasons=(),
        limitations=(),
    )


def test_product_promotion_accepts_non_regressing_candidate() -> None:
    decision = assess_ball_product_promotion(
        baseline_ball=_ball(
            precision=0.9,
            recall=0.8,
            p95_center_error_px=10,
        ),
        candidate_ball=_ball(
            precision=0.92,
            recall=0.85,
            p95_center_error_px=8,
        ),
        baseline_spatial=_spatial(
            state_recall=0.8,
            possession_agreement=0.82,
        ),
        candidate_spatial=_spatial(
            state_recall=0.85,
            possession_agreement=0.84,
        ),
    )

    assert decision.status == "promoted"
    assert decision.reasons == ()


def test_product_promotion_withholds_a_ball_quality_regression() -> None:
    decision = assess_ball_product_promotion(
        baseline_ball=_ball(
            precision=1,
            recall=0.9,
            p95_center_error_px=5,
        ),
        candidate_ball=_ball(
            precision=0.86,
            recall=0.8,
            p95_center_error_px=79,
        ),
        baseline_spatial=_spatial(
            state_recall=0.9,
            possession_agreement=0.85,
        ),
        candidate_spatial=_spatial(
            state_recall=0.93,
            possession_agreement=0.86,
        ),
    )

    assert decision.status == "validated_not_promoted"
    assert decision.reasons == (
        "ball_precision_regressed",
        "ball_recall_regressed",
        "ball_p95_center_error_regressed",
    )
