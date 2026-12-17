import json
from pathlib import Path

from control_room_vision.contracts import (
    BoundingBox,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.gamestate import (
    build_reference_track_frames,
    evaluate_ball_detection,
    evaluate_pitch_localization,
    parse_soccernet_ball_image_truth,
    parse_soccernet_gamestate,
)


def write_labels(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "info": {"version": "1.3", "name": "SNGS-033"},
                "images": [
                    {
                        "image_id": "1",
                        "file_name": "000001.jpg",
                        "width": 1920,
                        "height": 1080,
                    },
                    {
                        "image_id": "2",
                        "file_name": "000002.jpg",
                        "width": 1920,
                        "height": 1080,
                    },
                ],
                "annotations": [
                    {
                        "id": "person-1",
                        "image_id": "1",
                        "track_id": 10,
                        "supercategory": "object",
                        "category_id": 1,
                        "attributes": {
                            "role": "player",
                            "team": "left",
                            "jersey": "8",
                        },
                        "bbox_image": {"x": 100, "y": 200, "w": 40, "h": 100},
                        "bbox_pitch": {
                            "x_bottom_middle": 0.0,
                            "y_bottom_middle": 0.0,
                        },
                    },
                    {
                        "id": "ball-1",
                        "image_id": "1",
                        "track_id": 4,
                        "supercategory": "object",
                        "category_id": 4,
                        "attributes": {
                            "role": "ball",
                            "team": None,
                            "jersey": None,
                        },
                        "bbox_image": {"x": 150, "y": 260, "w": 8, "h": 8},
                        "bbox_pitch": {
                            "x_bottom_middle": 1.0,
                            "y_bottom_middle": 0.0,
                        },
                    },
                    {
                        "id": "person-2",
                        "image_id": "2",
                        "track_id": 10,
                        "supercategory": "object",
                        "category_id": 1,
                        "attributes": {
                            "role": "player",
                            "team": "right",
                            "jersey": "8",
                        },
                        "bbox_image": {"x": 110, "y": 200, "w": 40, "h": 100},
                        "bbox_pitch": {
                            "x_bottom_middle": 1.5,
                            "y_bottom_middle": 0.0,
                        },
                    },
                    {
                        "id": "pitch-1",
                        "image_id": "1",
                        "supercategory": "pitch",
                        "category_id": 5,
                    },
                    {
                        "id": "off-pitch-person",
                        "image_id": "1",
                        "track_id": 99,
                        "supercategory": "object",
                        "category_id": 7,
                        "attributes": {
                            "role": "player",
                            "team": None,
                            "jersey": None,
                        },
                        "bbox_image": {"x": 10, "y": 10, "w": 30, "h": 50},
                        "bbox_pitch": {
                            "x_bottom_middle": 0.0,
                            "y_bottom_middle": -40.0,
                        },
                    },
                ],
                "categories": [],
            }
        )
    )


def tracked_frame(
    frame_index: int,
    *,
    box: BoundingBox,
    pitch_x: float | None,
    pitch_y: float | None,
    team_id: int | None = None,
) -> TrackFrame:
    return TrackFrame(
        match_id="SNGS-033",
        frame_index=frame_index,
        timestamp_s=frame_index / 25,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=0.9,
            calibration=0.9 if pitch_x is not None else 0.0,
            visibility=0.5,
            usable=pitch_x is not None,
        ),
        objects=(
            TrackedObject(
                track_id=10,
                object_class=ObjectClass.PLAYER,
                confidence=0.9,
                team_id=team_id,
                image_box=box,
                image_x=(box.x_min + box.x_max) / 2,
                image_y=box.y_max,
                pitch_x=pitch_x,
                pitch_y=pitch_y,
            ),
        ),
    )


def test_parse_soccernet_gamestate_keeps_person_boxes_and_pitch_positions(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "Labels-GameState.json"
    write_labels(labels)

    sequence = parse_soccernet_gamestate(labels)

    assert sequence.name == "SNGS-033"
    assert sequence.version == "1.3"
    assert [item.frame_index for item in sequence.annotations] == [0, 0, 1]
    assert sequence.annotations[0].object_class is ObjectClass.PLAYER
    assert sequence.annotations[0].box == BoundingBox(
        x_min=100,
        y_min=200,
        x_max=140,
        y_max=300,
    )
    assert sequence.annotations[0].pitch_x == 52.5
    assert sequence.annotations[0].pitch_y == 34.0
    assert sequence.annotations[0].team_label == "left"
    assert sequence.annotations[1].object_class is ObjectClass.BALL
    assert sequence.annotations[2].team_label == "right"


def test_ball_image_truth_survives_invalid_pitch_annotation(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "Labels-GameState.json"
    write_labels(labels)
    payload = json.loads(labels.read_text())
    ball = next(
        annotation
        for annotation in payload["annotations"]
        if annotation["id"] == "ball-1"
    )
    ball["bbox_pitch"]["x_bottom_middle"] = -55.0
    labels.write_text(json.dumps(payload))

    pitch_safe = parse_soccernet_gamestate(labels)
    image_truth = parse_soccernet_ball_image_truth(
        labels,
        frame_indices=(0, 1),
    )

    assert all(
        annotation.object_class is not ObjectClass.BALL
        for annotation in pitch_safe.annotations
    )
    assert image_truth == {
        0: (
            BoundingBox(
                x_min=150,
                y_min=260,
                x_max=158,
                y_max=268,
            ),
        ),
        1: (),
    }


def test_reference_frames_preserve_annotation_provenance_ball_and_teams(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "Labels-GameState.json"
    write_labels(labels)

    frames = build_reference_track_frames(
        parse_soccernet_gamestate(labels),
        fps=25,
        source_width=1920,
        source_height=1080,
        team_zero_label="left",
    )

    assert len(frames) == 2
    assert frames[0].quality.usable is True
    assert frames[0].quality.calibration_source.value == "professional_annotation"
    assert [item.object_class for item in frames[0].objects] == [
        ObjectClass.PLAYER,
        ObjectClass.BALL,
    ]
    assert frames[0].objects[0].team_id == 0
    assert frames[1].objects[0].team_id == 1


def test_pitch_localization_benchmark_passes_only_on_measured_positional_accuracy(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "Labels-GameState.json"
    write_labels(labels)
    ground_truth = parse_soccernet_gamestate(labels)
    frames = [
        tracked_frame(
            0,
            box=BoundingBox(x_min=100, y_min=200, x_max=140, y_max=300),
            pitch_x=52.5,
            pitch_y=34.0,
        ),
        tracked_frame(
            1,
            box=BoundingBox(x_min=110, y_min=200, x_max=150, y_max=300),
            pitch_x=55.0,
            pitch_y=34.0,
        ),
    ]

    benchmark = evaluate_pitch_localization(
        frames,
        ground_truth,
        minimum_matches=2,
        minimum_mapping_coverage=1.0,
        maximum_median_error_m=1.0,
        maximum_p95_error_m=1.5,
    )

    assert benchmark.status == "passed"
    assert benchmark.image_matches == 2
    assert benchmark.mapped_matches == 2
    assert benchmark.mapping_coverage == 1.0
    assert benchmark.median_error_m == 0.5
    assert benchmark.p95_error_m == 0.95
    assert benchmark.within_5m_rate == 1.0
    assert benchmark.reasons == ()


def test_ball_benchmark_separates_presence_from_correct_localization(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "Labels-GameState.json"
    write_labels(labels)
    ground_truth = parse_soccernet_gamestate(labels)
    false_ball = TrackedObject(
        track_id=99,
        object_class=ObjectClass.BALL,
        confidence=0.9,
        image_box=BoundingBox(
            x_min=500,
            y_min=500,
            x_max=508,
            y_max=508,
        ),
        image_x=504,
        image_y=508,
        pitch_x=80,
        pitch_y=50,
    )
    frame = TrackFrame(
        match_id="SNGS-033",
        frame_index=0,
        timestamp_s=0,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=1,
            calibration=1,
            visibility=0.5,
            usable=True,
        ),
        objects=(false_ball,),
    )

    benchmark = evaluate_ball_detection(
        [frame],
        ground_truth,
        minimum_ground_truth_frames=1,
        minimum_precision=0.8,
        minimum_recall=0.8,
        maximum_center_error_px=25,
    )

    assert benchmark.status == "failed"
    assert benchmark.ground_truth_ball_frames == 1
    assert benchmark.predicted_ball_frames == 1
    assert benchmark.coobserved_ball_frames == 1
    assert benchmark.image_matched_ball_frames == 0
    assert benchmark.precision == 0
    assert benchmark.recall == 0
    assert benchmark.median_center_error_px is not None
    assert benchmark.reasons == (
        "ball_precision_below_threshold",
        "ball_recall_below_threshold",
    )


def test_pitch_localization_benchmark_rejects_in_bounds_but_collapsed_map(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "Labels-GameState.json"
    write_labels(labels)
    ground_truth = parse_soccernet_gamestate(labels)
    frames = [
        tracked_frame(
            0,
            box=BoundingBox(x_min=100, y_min=200, x_max=140, y_max=300),
            pitch_x=25.0,
            pitch_y=65.0,
        ),
        tracked_frame(
            1,
            box=BoundingBox(x_min=110, y_min=200, x_max=150, y_max=300),
            pitch_x=25.0,
            pitch_y=65.0,
        ),
    ]

    benchmark = evaluate_pitch_localization(
        frames,
        ground_truth,
        minimum_matches=2,
    )

    assert benchmark.status == "failed"
    assert benchmark.image_matches == 2
    assert benchmark.median_error_m is not None
    assert benchmark.median_error_m > 40
    assert "median_pitch_error_above_threshold" in benchmark.reasons


def test_team_classification_benchmark_accepts_arbitrary_cluster_id_order(
    tmp_path: Path,
) -> None:
    from control_room_vision.gamestate import evaluate_team_classification

    labels = tmp_path / "Labels-GameState.json"
    write_labels(labels)
    ground_truth = parse_soccernet_gamestate(labels)
    frames = [
        tracked_frame(
            0,
            box=BoundingBox(x_min=100, y_min=200, x_max=140, y_max=300),
            pitch_x=52.5,
            pitch_y=34.0,
            team_id=1,
        ),
        tracked_frame(
            1,
            box=BoundingBox(x_min=110, y_min=200, x_max=150, y_max=300),
            pitch_x=54.0,
            pitch_y=34.0,
            team_id=0,
        ),
    ]

    benchmark = evaluate_team_classification(
        frames,
        ground_truth,
        minimum_matches=2,
        minimum_classification_coverage=1.0,
        minimum_accuracy=1.0,
    )

    assert benchmark.status == "passed"
    assert benchmark.image_matches == 2
    assert benchmark.classified_matches == 2
    assert benchmark.classification_coverage == 1.0
    assert benchmark.permutation_invariant_accuracy == 1.0
    assert benchmark.reasons == ()
