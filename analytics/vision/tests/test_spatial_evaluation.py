from control_room_vision.gamestate import GameStateSequence
from control_room_vision.spatial_evaluation import evaluate_spatial_reference


def test_spatial_reference_evaluation_withholds_unobserved_trends() -> None:
    report = evaluate_spatial_reference(
        GameStateSequence(
            name="empty-reference",
            version="1.3",
            annotations=(),
        ),
        fps=25,
        source_width=1920,
        source_height=1080,
        team_zero_label="right",
        team_zero_attacking_direction=-1,
    )

    assert report.source == "professional_annotation_ground_truth"
    assert report.reference_frame_count == 0
    assert report.tactical_state_count == 0
    assert report.trends == {}
    assert report.teams_without_trend == (0, 1)
