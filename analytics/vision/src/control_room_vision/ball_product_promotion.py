"""Final product-window non-regression gate for a validated ball policy."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from control_room_vision.gamestate import BallDetectionBenchmark
from control_room_vision.spatial_model_evaluation import (
    SpatialModelEvaluation,
)


class BallProductPromotionDecision(BaseModel):
    """Explain whether a sealed policy may replace the current product layer."""

    model_config = ConfigDict(frozen=True)

    status: Literal["promoted", "validated_not_promoted"]
    ball_precision_delta: float
    ball_recall_delta: float
    ball_p95_center_error_delta_px: float | None
    reference_state_recall_delta: float | None
    possession_team_agreement_delta: float | None
    reasons: tuple[str, ...]


def _delta(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    return candidate - baseline


def assess_ball_product_promotion(
    *,
    baseline_ball: BallDetectionBenchmark,
    candidate_ball: BallDetectionBenchmark,
    baseline_spatial: SpatialModelEvaluation,
    candidate_spatial: SpatialModelEvaluation,
) -> BallProductPromotionDecision:
    """Promote only when the candidate passes and does not regress the demo."""

    tolerance = 1e-12
    reasons: list[str] = []
    if candidate_ball.status != "passed":
        reasons.append("candidate_ball_benchmark_failed")
    if candidate_spatial.status != "passed":
        reasons.append("candidate_spatial_benchmark_failed")
    if candidate_ball.precision + tolerance < baseline_ball.precision:
        reasons.append("ball_precision_regressed")
    if candidate_ball.recall + tolerance < baseline_ball.recall:
        reasons.append("ball_recall_regressed")
    ball_p95_delta = _delta(
        candidate_ball.p95_center_error_px,
        baseline_ball.p95_center_error_px,
    )
    if ball_p95_delta is None:
        reasons.append("ball_p95_center_error_unavailable")
    elif ball_p95_delta > tolerance:
        reasons.append("ball_p95_center_error_regressed")
    state_recall_delta = _delta(
        candidate_spatial.reference_state_recall,
        baseline_spatial.reference_state_recall,
    )
    if state_recall_delta is None:
        reasons.append("reference_state_recall_unavailable")
    elif state_recall_delta < -tolerance:
        reasons.append("reference_state_recall_regressed")
    possession_delta = _delta(
        candidate_spatial.possession_team_agreement,
        baseline_spatial.possession_team_agreement,
    )
    if possession_delta is None:
        reasons.append("possession_team_agreement_unavailable")
    elif possession_delta < -tolerance:
        reasons.append("possession_team_agreement_regressed")

    return BallProductPromotionDecision(
        status="promoted" if not reasons else "validated_not_promoted",
        ball_precision_delta=(
            candidate_ball.precision - baseline_ball.precision
        ),
        ball_recall_delta=candidate_ball.recall - baseline_ball.recall,
        ball_p95_center_error_delta_px=ball_p95_delta,
        reference_state_recall_delta=state_recall_delta,
        possession_team_agreement_delta=possession_delta,
        reasons=tuple(reasons),
    )
