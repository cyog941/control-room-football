import json
from pathlib import Path

import control_room_vision.model_evaluation as evaluation
from control_room_vision.possessions import PossessionSummary


def possession(
    match_id: str,
    possession_id: int,
    *,
    advanced: bool,
    danger: bool,
) -> PossessionSummary:
    return PossessionSummary(
        match_id=match_id,
        possession_id=possession_id,
        period=1,
        team_id=1,
        team_name="Arsenal",
        opponent_id=2,
        opponent_name="Opponent",
        start_timestamp_s=float(possession_id * 10),
        end_timestamp_s=float(possession_id * 10 + 5),
        duration_s=5,
        start_x=30,
        end_x=95 if advanced else 45,
        max_x=95 if advanced else 45,
        progression_m=65 if advanced else 15,
        action_count=6 if advanced else 3,
        pass_count=3 if advanced else 2,
        carry_count=2 if advanced else 1,
        under_pressure_rate=0.5 if danger else 0.1,
        set_piece=False,
        final_third_entry=advanced,
        box_entry=advanced,
        shot_count=int(advanced),
        realized_xg=0.2 if advanced else 0,
        opponent_transition_progress_m=50 if danger else 0,
        opponent_dangerous_state_after_loss=danger,
        xg_against_within_transition=0.1 if danger else 0,
    )


def test_model_report_persists_match_isolated_baseline_comparison(
    tmp_path: Path,
) -> None:
    builder = getattr(evaluation, "evaluate_danger_model", None)
    config_type = getattr(evaluation, "DangerEvaluationConfig", None)
    assert builder is not None
    assert config_type is not None
    rows = [
        possession(match_id, index, advanced=index % 2 == 0, danger=index % 2 == 0)
        for match_id in ("m1", "m2", "m3")
        for index in range(1, 5)
    ]
    output = tmp_path / "danger-model-report.json"

    report = builder(
        rows,
        config_type(
            match_order=("m1", "m2", "m3"),
            validation_match_count=1,
            test_match_count=1,
            output=output,
        ),
    )

    assert report.train_match_ids == ("m1",)
    assert report.validation_match_ids == ("m2",)
    assert report.test_match_ids == ("m3",)
    assert report.logistic_test.sample_size == 4
    assert report.heuristic_test.sample_size == 4
    assert 0 <= report.logistic_test.recall_at_10pct_alert_budget <= 1
    assert (
        sum(bin_.sample_size for bin_ in report.logistic_test.reliability_bins)
        == 4
    )
    assert len(report.feature_names) == len(report.coefficients)
    payload = json.loads(output.read_text())
    assert payload["target"] == "opponent_dangerous_state_after_loss"
    assert payload["selection_basis"] == "validation_brier_score"
