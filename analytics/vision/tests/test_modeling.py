import control_room_vision.modeling as modeling
import numpy as np
from control_room_vision.possessions import PossessionSummary


def test_match_split_never_places_one_match_in_multiple_sets() -> None:
    rows = [
        modeling.ModelRow(match_id=match_id, features=(float(index),), target=index % 2)
        for index, match_id in enumerate(("m1", "m1", "m2", "m2", "m3", "m3"))
    ]

    split = modeling.split_rows_by_match(
        rows,
        match_order=("m1", "m2", "m3"),
        validation_match_count=1,
        test_match_count=1,
    )

    assert {row.match_id for row in split.train} == {"m1"}
    assert {row.match_id for row in split.validation} == {"m2"}
    assert {row.match_id for row in split.test} == {"m3"}


def test_logistic_baseline_learns_separable_risk_without_test_fit() -> None:
    train = [
        modeling.ModelRow("m1", (-2.0, 0.0), 0),
        modeling.ModelRow("m1", (-1.0, 0.0), 0),
        modeling.ModelRow("m2", (1.0, 0.0), 1),
        modeling.ModelRow("m2", (2.0, 0.0), 1),
    ]
    test = [
        modeling.ModelRow("m3", (-1.5, 0.0), 0),
        modeling.ModelRow("m3", (1.5, 0.0), 1),
    ]

    result = modeling.fit_and_evaluate_logistic(train, test)

    assert result.test_sample_size == 2
    assert result.roc_auc == 1.0
    assert result.brier_score < 0.25
    assert np.isfinite(result.coefficients).all()


def test_danger_features_exclude_realized_transition_outcomes() -> None:
    builder = getattr(modeling, "danger_model_rows", None)
    assert builder is not None
    shared = {
        "match_id": "m1",
        "period": 1,
        "team_id": 1,
        "team_name": "Arsenal",
        "opponent_id": 2,
        "opponent_name": "Liverpool",
        "start_timestamp_s": 10,
        "end_timestamp_s": 18,
        "duration_s": 8,
        "start_x": 30,
        "end_x": 80,
        "max_x": 90,
        "progression_m": 50,
        "action_count": 6,
        "pass_count": 3,
        "carry_count": 2,
        "under_pressure_rate": 0.25,
        "set_piece": False,
        "final_third_entry": True,
        "box_entry": True,
        "shot_count": 1,
        "realized_xg": 0.4,
    }
    safe = PossessionSummary.model_validate(
        {
            **shared,
            "possession_id": 1,
            "opponent_transition_progress_m": 0,
            "opponent_dangerous_state_after_loss": False,
            "xg_against_within_transition": 0,
        }
    )
    dangerous = PossessionSummary.model_validate(
        {
            **shared,
            "possession_id": 2,
            "opponent_transition_progress_m": 60,
            "opponent_dangerous_state_after_loss": True,
            "xg_against_within_transition": 0.7,
        }
    )

    rows = builder([safe, dangerous])

    assert rows[0].features == rows[1].features
    assert [row.target for row in rows] == [0, 1]


def test_probability_metrics_compare_any_baseline_on_the_same_rows() -> None:
    evaluator = getattr(modeling, "evaluate_probabilities", None)
    assert evaluator is not None
    rows = [
        modeling.ModelRow("m3", (0.0,), 0),
        modeling.ModelRow("m3", (0.0,), 1),
    ]

    metrics = evaluator(rows, np.asarray([0.25, 0.75]))

    assert metrics.sample_size == 2
    assert metrics.prevalence == 0.5
    assert metrics.brier_score == 0.0625
    assert metrics.roc_auc == 1.0
    assert metrics.pr_auc == 1.0
    assert metrics.recall_at_10pct_alert_budget == 1.0
    assert sum(bin_.sample_size for bin_ in metrics.reliability_bins) == 2
