import json
import sys
from pathlib import Path

from control_room_vision.cli import build_parser, main


def test_cli_identifies_historical_video_replay() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "process",
            "--video",
            "match.mp4",
            "--output",
            "artifacts/demo",
            "--player-model",
            "models/players.pt",
            "--pitch-model",
            "models/pitch.pt",
        ]
    )

    assert arguments.command == "process"
    assert arguments.mode == "historical_video_replay"


def test_validate_cli_accepts_bounded_real_video_run() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "validate",
            "--video",
            "data/raw/video/muvy/clip.mp4",
            "--output",
            "artifacts/validation",
            "--player-model",
            "models/players.pt",
            "--pitch-model",
            "models/pitch.pt",
            "--device",
            "auto",
            "--max-frames",
            "30",
        ]
    )

    assert arguments.command == "validate"
    assert arguments.mode == "historical_video_replay"
    assert arguments.max_frames == 30


def test_pitch_benchmark_cli_accepts_professional_ground_truth() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "benchmark-pitch",
            "--tracks",
            "artifacts/professional/tracks.parquet",
            "--labels",
            "data/raw/soccernet/SNGS-033/Labels-GameState.json",
            "--output",
            "artifacts/professional/pitch-localization.json",
            "--validation-run",
            "artifacts/professional/validation-run.json",
        ]
    )

    assert arguments.command == "benchmark-pitch"
    assert str(arguments.tracks).endswith("tracks.parquet")
    assert str(arguments.labels).endswith("Labels-GameState.json")
    assert str(arguments.validation_run).endswith("validation-run.json")


def test_apply_homographies_cli_accepts_provider_neutral_calibration() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "apply-homographies",
            "--tracks",
            "artifacts/professional/tracks.parquet",
            "--homographies",
            "artifacts/professional/homographies.json",
            "--video",
            "data/raw/video/professional.mp4",
            "--max-temporal-age",
            "4",
            "--output",
            "artifacts/professional/calibrated-tracks.parquet",
            "--validation-run",
            "artifacts/professional/validation-run.json",
        ]
    )

    assert arguments.command == "apply-homographies"
    assert str(arguments.homographies).endswith("homographies.json")
    assert str(arguments.video).endswith("professional.mp4")
    assert arguments.max_temporal_age == 4
    assert str(arguments.validation_run).endswith("validation-run.json")


def test_team_benchmark_cli_accepts_professional_ground_truth() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "benchmark-teams",
            "--tracks",
            "artifacts/professional/tracks.parquet",
            "--labels",
            "data/raw/soccernet/SNGS-033/Labels-GameState.json",
            "--output",
            "artifacts/professional/team-classification.json",
            "--validation-run",
            "artifacts/professional/validation-run.json",
        ]
    )

    assert arguments.command == "benchmark-teams"
    assert str(arguments.output).endswith("team-classification.json")


def test_event_analysis_cli_keeps_provider_input_separate() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "analyze-events",
            "--provider",
            "statsbomb-open",
            "--input",
            "data/raw/statsbomb/events/3749448.json",
            "--match-id",
            "3749448",
            "--match-date",
            "2004-04-09",
            "--focus-team",
            "Arsenal",
            "--opponent",
            "Liverpool",
            "--output",
            "artifacts/intelligence/arsenal-liverpool-2004",
        ]
    )

    assert arguments.command == "analyze-events"
    assert arguments.provider == "statsbomb-open"
    assert arguments.focus_team == "Arsenal"
    assert arguments.match_date.isoformat() == "2004-04-09"


def test_event_analysis_cli_serializes_match_date(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    source = tmp_path / "events.json"
    output = tmp_path / "analysis"
    source.write_text(
        json.dumps(
            [
                {
                    "id": "a1",
                    "index": 1,
                    "period": 1,
                    "timestamp": "00:00:05.000",
                    "minute": 0,
                    "second": 5,
                    "type": {"id": 30, "name": "Pass"},
                    "possession": 1,
                    "possession_team": {"id": 1, "name": "Arsenal"},
                    "play_pattern": {"id": 1, "name": "Regular Play"},
                    "team": {"id": 1, "name": "Arsenal"},
                    "location": [40, 40],
                    "pass": {"end_location": [80, 40]},
                }
            ]
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "control-room-vision",
            "analyze-events",
            "--provider",
            "statsbomb-open",
            "--input",
            str(source),
            "--match-id",
            "match-1",
            "--match-date",
            "2004-04-09",
            "--focus-team",
            "Arsenal",
            "--opponent",
            "Liverpool",
            "--output",
            str(output),
        ],
    )

    main()

    assert json.loads(capsys.readouterr().out)["match_date"] == "2004-04-09"


def test_opponent_profile_cli_accepts_multiple_match_sources() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "profile-opponent",
            "--provider",
            "statsbomb-open",
            "--opponent",
            "Liverpool",
            "--match-source",
            "match-1@2004-01-01=data/raw/statsbomb/events/match-1.json",
            "--match-source",
            "match-2@2004-02-01=data/raw/statsbomb/events/match-2.json",
            "--output",
            "artifacts/intelligence/liverpool-profile",
        ]
    )

    assert arguments.command == "profile-opponent"
    assert arguments.opponent == "Liverpool"
    assert arguments.match_sources == [
        "match-1@2004-01-01=data/raw/statsbomb/events/match-1.json",
        "match-2@2004-02-01=data/raw/statsbomb/events/match-2.json",
    ]


def test_danger_evaluation_cli_requires_chronological_match_sources() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "evaluate-danger",
            "--provider",
            "statsbomb-open",
            "--match-source",
            "m1=events/m1.json",
            "--match-source",
            "m2=events/m2.json",
            "--match-source",
            "m3=events/m3.json",
            "--validation-matches",
            "1",
            "--test-matches",
            "1",
            "--output",
            "artifacts/models/danger-report.json",
        ]
    )

    assert arguments.command == "evaluate-danger"
    assert arguments.match_sources[0] == "m1=events/m1.json"
    assert arguments.validation_matches == 1
    assert arguments.test_matches == 1


def test_alert_evaluation_cli_requires_profile_and_replay_manifests() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "evaluate-alerts",
            "--replay-manifest",
            "artifacts/intelligence/replay/intelligence-run.json",
            "--profile-manifest",
            "artifacts/intelligence/profile/intelligence-run.json",
            "--output",
            "artifacts/evaluation/alerts.json",
            "--sample-every-events",
            "25",
        ]
    )

    assert arguments.command == "evaluate-alerts"
    assert str(arguments.replay_manifest).endswith("intelligence-run.json")
    assert arguments.sample_every_events == 25


def test_replay_alignment_cli_requires_three_named_anchors() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "align-replay",
            "--video-manifest",
            "artifacts/video/validation-run.json",
            "--replay-manifest",
            "artifacts/events/intelligence-run.json",
            "--anchor",
            "kick-off=10.0=0.0",
            "--anchor",
            "restart=310.0=300.1",
            "--anchor",
            "late-half=610.0=600.0",
            "--output",
            "artifacts/alignments/replay-alignment.json",
        ]
    )

    assert arguments.command == "align-replay"
    assert arguments.anchors == [
        "kick-off=10.0=0.0",
        "restart=310.0=300.1",
        "late-half=610.0=600.0",
    ]


def test_replay_alignment_cli_writes_validated_anchor_artifact(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    video = tmp_path / "validation-run.json"
    replay = tmp_path / "intelligence-run.json"
    output = tmp_path / "replay-alignment.json"
    video.write_text(
        json.dumps({"run_id": "video", "match_id": "3749448"})
    )
    replay.write_text(
        json.dumps({"run_id": "events", "match_id": "3749448"})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "control-room-vision",
            "align-replay",
            "--video-manifest",
            str(video),
            "--replay-manifest",
            str(replay),
            "--anchor",
            "kick-off=10=0",
            "--anchor",
            "restart=310=300.1",
            "--anchor",
            "late-half=610=600",
            "--output",
            str(output),
        ],
    )

    main()

    persisted = json.loads(output.read_text())
    printed = json.loads(capsys.readouterr().out)
    assert persisted["status"] == "validated"
    assert "maximum_residual_s" not in persisted
    assert printed["maximum_residual_s"] < 0.1


def test_spatial_reference_cli_requires_explicit_team_direction() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "evaluate-spatial-reference",
            "--labels",
            "data/raw/soccernet/SNGS-033/Labels-GameState.json",
            "--team-zero-label",
            "right",
            "--team-zero-direction",
            "-1",
            "--output",
            "docs/benchmarks/spatial-tactical-reference.json",
        ]
    )

    assert arguments.command == "evaluate-spatial-reference"
    assert arguments.team_zero_label == "right"
    assert arguments.team_zero_direction == -1


def test_spatial_model_benchmark_cli_requires_explicit_team_mapping() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "benchmark-spatial",
            "--tracks",
            "artifacts/model/tracks.parquet",
            "--labels",
            "data/raw/soccernet/SNGS-033/Labels-GameState.json",
            "--model-run-id",
            "model-window",
            "--team-zero-label",
            "right",
            "--team-zero-direction",
            "-1",
            "--output",
            "docs/benchmarks/spatial-model-window.json",
        ]
    )

    assert arguments.command == "benchmark-spatial"
    assert arguments.team_zero_label == "right"
    assert arguments.team_zero_direction == -1
    assert arguments.model_run_id == "model-window"


def test_reclassify_teams_cli_keeps_video_and_track_sources_explicit() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "reclassify-teams",
            "--video",
            "data/raw/video/soccernet/SNGS-033.mp4",
            "--tracks",
            "artifacts/model/tracks.parquet",
            "--output",
            "artifacts/model/tracks-team-refined.parquet",
        ]
    )

    assert arguments.command == "reclassify-teams"
    assert arguments.video == Path(
        "data/raw/video/soccernet/SNGS-033.mp4"
    )


def test_ball_benchmark_cli_requires_model_tracks_and_annotations() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "benchmark-ball",
            "--tracks",
            "artifacts/model/tracks.parquet",
            "--labels",
            "data/raw/soccernet/SNGS-033/Labels-GameState.json",
            "--output",
            "docs/benchmarks/ball-model-window.json",
        ]
    )

    assert arguments.command == "benchmark-ball"
    assert arguments.tracks == Path("artifacts/model/tracks.parquet")


def test_ball_dataset_cli_exposes_chronological_boundaries() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "build-ball-dataset",
            "--labels",
            "data/raw/soccernet/gamestate-2024/SNGS-033/Labels-GameState.json",
            "--frames",
            "data/raw/soccernet/gamestate-2024/SNGS-033/img1",
            "--output",
            "data/processed/ball-detection/SNGS-033",
            "--train-end",
            "499",
            "--validation-end",
            "599",
            "--test-end",
            "750",
        ]
    )

    assert arguments.command == "build-ball-dataset"
    assert arguments.tile_size == 640
    assert arguments.train_end == 499
    assert arguments.validation_end == 599
    assert arguments.test_end == 750


def test_match_separated_ball_dataset_cli_assigns_complete_sequences() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "build-match-separated-ball-dataset",
            "--source-root",
            "data/raw/soccernet/gamestate-2024",
            "--train-sequence",
            "SNGS-021",
            "--train-sequence",
            "SNGS-028",
            "--validation-sequence",
            "SNGS-085",
            "--test-sequence",
            "SNGS-094",
            "--output",
            "data/processed/ball-detection/match-separated-v2",
            "--frame-stride",
            "5",
        ]
    )

    assert arguments.command == "build-match-separated-ball-dataset"
    assert arguments.train_sequences == ["SNGS-021", "SNGS-028"]
    assert arguments.validation_sequences == ["SNGS-085"]
    assert arguments.test_sequences == ["SNGS-094"]
    assert arguments.tile_size == 640
    assert arguments.frame_stride == 5


def test_match_separated_ball_dataset_cli_can_exclude_test_assets() -> None:
    parser = build_parser()

    arguments = parser.parse_args(
        [
            "build-match-separated-ball-dataset",
            "--source-root",
            "data/raw/soccernet/gamestate-2024",
            "--train-sequence",
            "SNGS-021",
            "--validation-sequence",
            "SNGS-091",
            "--training-only",
            "--output",
            "data/processed/ball-detection/match-separated-v7",
        ]
    )

    assert arguments.training_only is True
    assert arguments.test_sequences == []
