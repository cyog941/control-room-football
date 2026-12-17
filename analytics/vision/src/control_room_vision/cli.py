"""Command-line surface for reproducible historical-video processing."""

import argparse
import json
import time
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal, cast

import cv2
import numpy as np
import polars as pl
from numpy.typing import NDArray

from control_room_vision.alert_evaluation import evaluate_tactical_alerts
from control_room_vision.alignment import (
    AlignmentAnchor,
    ReplayAlignment,
    write_replay_alignment,
)
from control_room_vision.assets import sha256_file
from control_room_vision.backends.roboflow_sports import RoboflowSportsBackend
from control_room_vision.ball_dataset import (
    BallDatasetRanges,
    BallDatasetSource,
    BallDatasetSplit,
    build_ball_detection_dataset,
    build_match_separated_ball_dataset,
)
from control_room_vision.benchmark import evaluate_benchmark_file
from control_room_vision.contracts import ObjectClass, TrackFrame
from control_room_vision.events import NormalizedEvent
from control_room_vision.frontier import RouteProfile
from control_room_vision.gamestate import (
    build_reference_track_frames,
    evaluate_ball_detection,
    evaluate_pitch_localization,
    evaluate_team_classification,
    parse_soccernet_gamestate,
)
from control_room_vision.homography_import import (
    apply_ground_homographies,
    apply_ground_homographies_with_temporal_recovery,
    read_ground_homographies,
)
from control_room_vision.intelligence_pipeline import (
    IntelligenceConfig,
    OpponentProfileConfig,
    OpponentProfileMatch,
    analyze_statsbomb_match,
    analyze_statsbomb_opponent,
)
from control_room_vision.model_evaluation import (
    DangerEvaluationConfig,
    evaluate_danger_model,
)
from control_room_vision.persistence import read_track_frames, write_track_frames
from control_room_vision.pipeline import (
    PipelineConfig,
    process_video,
    write_spatial_artifacts,
)
from control_room_vision.pitch import ROBOFLOW_PITCH_TARGETS_M
from control_room_vision.possessions import PossessionSummary, build_possessions
from control_room_vision.providers.statsbomb_open import read_statsbomb_events
from control_room_vision.runtime import select_torch_device
from control_room_vision.spatial_evaluation import evaluate_spatial_reference
from control_room_vision.spatial_model_evaluation import (
    SpatialModelGate,
    evaluate_spatial_model,
)
from control_room_vision.spatial_tactics import AttackingDirection
from control_room_vision.teams import (
    TeamClassifier,
    TrackTeamConsensus,
    reclassify_track_frame,
)
from control_room_vision.validation import (
    ModelArtifact,
    ValidationRun,
    dependency_versions,
    hardware_summary,
    write_validation_run,
)
from control_room_vision.video import iter_frames


def _add_video_arguments(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(mode="historical_video_replay")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--player-model", type=Path, required=True)
    parser.add_argument("--pitch-model", type=Path, required=True)
    parser.add_argument("--ball-model", type=Path)
    parser.add_argument("--match-id")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--classify-teams", action="store_true")


def _iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("date must use YYYY-MM-DD") from error


def build_parser() -> argparse.ArgumentParser:
    """Build the public CLI without importing optional research dependencies."""

    parser = argparse.ArgumentParser(prog="control-room-vision")
    subparsers = parser.add_subparsers(dest="command", required=True)
    process = subparsers.add_parser(
        "process",
        help="Process a historical football video into tactical-state artifacts",
    )
    _add_video_arguments(process)
    validate = subparsers.add_parser(
        "validate",
        help="Run real-video inference and record reproducibility evidence",
    )
    _add_video_arguments(validate)
    benchmark = subparsers.add_parser(
        "benchmark",
        help="Calculate quality metrics from a labelled benchmark summary",
    )
    benchmark.add_argument("--input", type=Path, required=True)
    benchmark.add_argument("--output", type=Path, required=True)
    pitch_benchmark = subparsers.add_parser(
        "benchmark-pitch",
        help="Measure projected player positions against SoccerNet Game State",
    )
    pitch_benchmark.add_argument("--tracks", type=Path, required=True)
    pitch_benchmark.add_argument("--labels", type=Path, required=True)
    pitch_benchmark.add_argument("--output", type=Path, required=True)
    pitch_benchmark.add_argument("--validation-run", type=Path)
    team_benchmark = subparsers.add_parser(
        "benchmark-teams",
        help="Measure team grouping against SoccerNet Game State",
    )
    team_benchmark.add_argument("--tracks", type=Path, required=True)
    team_benchmark.add_argument("--labels", type=Path, required=True)
    team_benchmark.add_argument("--output", type=Path, required=True)
    team_benchmark.add_argument("--validation-run", type=Path)
    ball_benchmark = subparsers.add_parser(
        "benchmark-ball",
        help="Measure published ball detections against SoccerNet Game State",
    )
    ball_benchmark.add_argument("--tracks", type=Path, required=True)
    ball_benchmark.add_argument("--labels", type=Path, required=True)
    ball_benchmark.add_argument("--output", type=Path, required=True)
    ball_benchmark.add_argument("--validation-run", type=Path)
    ball_dataset = subparsers.add_parser(
        "build-ball-dataset",
        help="Build native-resolution ball tiles with chronological isolation",
    )
    ball_dataset.add_argument("--labels", type=Path, required=True)
    ball_dataset.add_argument("--frames", type=Path, required=True)
    ball_dataset.add_argument("--output", type=Path, required=True)
    ball_dataset.add_argument("--tile-size", type=int, default=640)
    ball_dataset.add_argument("--hard-negatives", type=int, default=1)
    ball_dataset.add_argument("--train-start", type=int, default=1)
    ball_dataset.add_argument("--train-end", type=int, default=499)
    ball_dataset.add_argument("--validation-end", type=int, default=599)
    ball_dataset.add_argument("--test-end", type=int, default=750)
    match_ball_dataset = subparsers.add_parser(
        "build-match-separated-ball-dataset",
        help="Build full-grid ball tiles with complete sequences held apart",
    )
    match_ball_dataset.add_argument("--source-root", type=Path, required=True)
    match_ball_dataset.add_argument(
        "--train-sequence",
        dest="train_sequences",
        action="append",
        required=True,
    )
    match_ball_dataset.add_argument(
        "--validation-sequence",
        dest="validation_sequences",
        action="append",
        required=True,
    )
    evaluation_assets = match_ball_dataset.add_mutually_exclusive_group(
        required=True
    )
    evaluation_assets.add_argument(
        "--test-sequence",
        dest="test_sequences",
        action="append",
        default=[],
    )
    evaluation_assets.add_argument(
        "--training-only",
        action="store_true",
        help="Keep all release qualification and test assets outside the dataset",
    )
    match_ball_dataset.add_argument("--output", type=Path, required=True)
    match_ball_dataset.add_argument("--tile-size", type=int, default=640)
    match_ball_dataset.add_argument("--frame-stride", type=int, default=5)
    apply_homographies = subparsers.add_parser(
        "apply-homographies",
        help="Apply provider-neutral ground homographies to tracked detections",
    )
    apply_homographies.add_argument("--tracks", type=Path, required=True)
    apply_homographies.add_argument("--homographies", type=Path, required=True)
    apply_homographies.add_argument("--video", type=Path)
    apply_homographies.add_argument("--max-temporal-age", type=int, default=5)
    apply_homographies.add_argument("--output", type=Path, required=True)
    apply_homographies.add_argument("--validation-run", type=Path)
    analyze_events = subparsers.add_parser(
        "analyze-events",
        help="Build provider-separated possession and sustainable-route artifacts",
    )
    analyze_events.add_argument(
        "--provider",
        choices=("statsbomb-open",),
        required=True,
    )
    analyze_events.add_argument("--input", type=Path, required=True)
    analyze_events.add_argument("--match-id", required=True)
    analyze_events.add_argument("--match-date", type=_iso_date)
    analyze_events.add_argument("--focus-team", required=True)
    analyze_events.add_argument("--opponent", required=True)
    analyze_events.add_argument("--output", type=Path, required=True)
    profile_opponent = subparsers.add_parser(
        "profile-opponent",
        help="Aggregate how multiple sampled teams attacked one opponent",
    )
    profile_opponent.add_argument(
        "--provider",
        choices=("statsbomb-open",),
        required=True,
    )
    profile_opponent.add_argument("--opponent", required=True)
    profile_opponent.add_argument(
        "--match-source",
        dest="match_sources",
        action="append",
        required=True,
        metavar="MATCH_ID=PATH",
    )
    profile_opponent.add_argument("--output", type=Path, required=True)
    evaluate_danger = subparsers.add_parser(
        "evaluate-danger",
        help="Compare danger probabilities on chronological held-out matches",
    )
    evaluate_danger.add_argument(
        "--provider",
        choices=("statsbomb-open",),
        required=True,
    )
    evaluate_danger.add_argument(
        "--match-source",
        dest="match_sources",
        action="append",
        required=True,
        metavar="MATCH_ID=PATH",
    )
    evaluate_danger.add_argument(
        "--validation-matches",
        type=int,
        default=1,
    )
    evaluate_danger.add_argument("--test-matches", type=int, default=1)
    evaluate_danger.add_argument("--output", type=Path, required=True)
    evaluate_alerts = subparsers.add_parser(
        "evaluate-alerts",
        help="Evaluate tactical alerts on a chronological held-out replay",
    )
    evaluate_alerts.add_argument(
        "--replay-manifest",
        type=Path,
        required=True,
    )
    evaluate_alerts.add_argument(
        "--profile-manifest",
        type=Path,
        required=True,
    )
    evaluate_alerts.add_argument("--output", type=Path, required=True)
    evaluate_alerts.add_argument(
        "--sample-every-events",
        type=int,
        default=25,
    )
    evaluate_alerts.add_argument(
        "--max-exposure",
        type=float,
        default=0.2,
    )
    evaluate_alerts.add_argument(
        "--repository-root",
        type=Path,
        default=Path("."),
    )
    align_replay = subparsers.add_parser(
        "align-replay",
        help="Validate a same-match affine fit between video and event time",
    )
    align_replay.add_argument("--video-manifest", type=Path, required=True)
    align_replay.add_argument("--replay-manifest", type=Path, required=True)
    align_replay.add_argument(
        "--anchor",
        dest="anchors",
        action="append",
        required=True,
        metavar="LABEL=VIDEO_SECONDS=EVENT_SECONDS",
    )
    align_replay.add_argument(
        "--method",
        choices=("manual_anchor_fit", "provider_clock_fit"),
        default="manual_anchor_fit",
    )
    align_replay.add_argument("--output", type=Path, required=True)
    spatial_reference = subparsers.add_parser(
        "evaluate-spatial-reference",
        help=(
            "Evaluate transparent tactical rules on professional annotations"
        ),
    )
    spatial_reference.add_argument("--labels", type=Path, required=True)
    spatial_reference.add_argument("--fps", type=float, default=25.0)
    spatial_reference.add_argument("--source-width", type=int, default=1920)
    spatial_reference.add_argument("--source-height", type=int, default=1080)
    spatial_reference.add_argument(
        "--team-zero-label",
        choices=("left", "right"),
        required=True,
    )
    spatial_reference.add_argument(
        "--team-zero-direction",
        type=int,
        choices=(-1, 1),
        required=True,
    )
    spatial_reference.add_argument("--output", type=Path, required=True)
    spatial_benchmark = subparsers.add_parser(
        "benchmark-spatial",
        help=(
            "Compare model-derived tactical states with professional annotations"
        ),
    )
    spatial_benchmark.add_argument("--tracks", type=Path, required=True)
    spatial_benchmark.add_argument("--labels", type=Path, required=True)
    spatial_benchmark.add_argument("--model-run-id", required=True)
    spatial_benchmark.add_argument("--fps", type=float, default=25.0)
    spatial_benchmark.add_argument("--source-width", type=int, default=1920)
    spatial_benchmark.add_argument("--source-height", type=int, default=1080)
    spatial_benchmark.add_argument(
        "--team-zero-label",
        choices=("left", "right"),
        required=True,
    )
    spatial_benchmark.add_argument(
        "--team-zero-direction",
        type=int,
        choices=(-1, 1),
        required=True,
    )
    spatial_benchmark.add_argument("--validation-run", type=Path)
    spatial_benchmark.add_argument("--output", type=Path, required=True)
    reclassify_teams = subparsers.add_parser(
        "reclassify-teams",
        help="Reapply kit classification to persisted image detections",
    )
    reclassify_teams.add_argument("--video", type=Path, required=True)
    reclassify_teams.add_argument("--tracks", type=Path, required=True)
    reclassify_teams.add_argument("--validation-run", type=Path)
    reclassify_teams.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    """Process a historical replay with the configured research backend."""

    parser = build_parser()
    arguments = parser.parse_args()
    if arguments.command == "build-ball-dataset":
        manifest = build_ball_detection_dataset(
            labels_path=arguments.labels,
            frames_root=arguments.frames,
            output_root=arguments.output,
            tile_size=arguments.tile_size,
            hard_negatives_per_training_frame=arguments.hard_negatives,
            ranges=BallDatasetRanges(
                train_start=arguments.train_start,
                train_end=arguments.train_end,
                validation_end=arguments.validation_end,
                test_end=arguments.test_end,
            ),
        )
        print(
            json.dumps(
                {
                    "sequence": manifest.sequence,
                    "dataset_version": manifest.dataset_version,
                    "tile_size": manifest.tile_size,
                    "split_frame_counts": manifest.split_frame_counts,
                    "split_sample_counts": manifest.split_sample_counts,
                    "manifest": str(arguments.output / "manifest.json"),
                    "dataset": str(arguments.output / "dataset.yaml"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "build-match-separated-ball-dataset":
        split_sequences = (
            (BallDatasetSplit.TRAIN, arguments.train_sequences),
            (BallDatasetSplit.VALIDATION, arguments.validation_sequences),
            (BallDatasetSplit.TEST, arguments.test_sequences),
        )
        sources = tuple(
            BallDatasetSource(
                split=split,
                labels_path=(
                    arguments.source_root
                    / sequence
                    / "Labels-GameState.json"
                ),
                frames_root=arguments.source_root / sequence / "img1",
            )
            for split, sequences in split_sequences
            for sequence in sequences
        )
        manifest = build_match_separated_ball_dataset(
            sources=sources,
            output_root=arguments.output,
            tile_size=arguments.tile_size,
            frame_stride=arguments.frame_stride,
            require_test_split=not arguments.training_only,
        )
        print(
            json.dumps(
                {
                    "schema_version": manifest.schema_version,
                    "split_sequences": manifest.split_sequences,
                    "split_frame_counts": manifest.split_frame_counts,
                    "split_sample_counts": manifest.split_sample_counts,
                    "manifest": str(arguments.output / "manifest.json"),
                    "dataset": str(arguments.output / "dataset.yaml"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "reclassify-teams":
        frames = read_track_frames(arguments.tracks)
        capture = cv2.VideoCapture(str(arguments.video))
        if not capture.isOpened():
            raise RuntimeError("video could not be opened")
        classifier = TeamClassifier()
        consensus = TrackTeamConsensus()
        reclassified: list[TrackFrame] = []
        try:
            for frame in frames:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame.frame_index)
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"source frame {frame.frame_index} could not be read"
                    )
                reclassified.append(
                    reclassify_track_frame(
                        cast(NDArray[np.uint8], image),
                        frame,
                        classifier,
                        consensus,
                    )
                )
        finally:
            capture.release()
        write_track_frames(reclassified, arguments.output)
        metrics_path, control_path = write_spatial_artifacts(
            reclassified,
            arguments.output.parent,
        )
        classified_players = sum(
            item.team_id is not None
            for frame in reclassified
            for item in frame.objects
            if item.object_class is ObjectClass.PLAYER
        )
        if arguments.validation_run is not None:
            manifest = json.loads(arguments.validation_run.read_text())
            artifacts = manifest.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ValueError("validation run artifacts must be an object")
            artifacts["tracks"] = str(arguments.output)
            artifacts["metrics"] = str(metrics_path)
            artifacts["pitch_control"] = str(control_path)
            arguments.validation_run.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )
        print(
            json.dumps(
                {
                    "frames": len(reclassified),
                    "classified_players": classified_players,
                    "output": str(arguments.output),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "benchmark-spatial":
        sequence = parse_soccernet_gamestate(arguments.labels)
        team_zero_label = cast(
            Literal["left", "right"],
            arguments.team_zero_label,
        )
        team_zero_direction = cast(
            AttackingDirection,
            arguments.team_zero_direction,
        )
        directions: dict[int, AttackingDirection] = {
            0: team_zero_direction,
            1: -team_zero_direction,
        }
        result = evaluate_spatial_model(
            read_track_frames(arguments.tracks),
            build_reference_track_frames(
                sequence,
                fps=arguments.fps,
                source_width=arguments.source_width,
                source_height=arguments.source_height,
                team_zero_label=team_zero_label,
            ),
            model_run_id=arguments.model_run_id,
            sequence=sequence.name,
            dataset_version=sequence.version,
            attacking_directions=directions,
            gate=SpatialModelGate(),
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(result.model_dump_json(indent=2) + "\n")
        if arguments.validation_run is not None:
            manifest = json.loads(arguments.validation_run.read_text())
            artifacts = manifest.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ValueError("validation run artifacts must be an object")
            artifacts["spatial_model_evaluation"] = str(arguments.output)
            arguments.validation_run.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )
        print(
            json.dumps(
                result.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "evaluate-spatial-reference":
        result = evaluate_spatial_reference(
            parse_soccernet_gamestate(arguments.labels),
            fps=arguments.fps,
            source_width=arguments.source_width,
            source_height=arguments.source_height,
            team_zero_label=cast(
                Literal["left", "right"],
                arguments.team_zero_label,
            ),
            team_zero_attacking_direction=cast(
                AttackingDirection,
                arguments.team_zero_direction,
            ),
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(result.model_dump_json(indent=2) + "\n")
        print(
            json.dumps(
                result.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "align-replay":
        video_payload: object = json.loads(arguments.video_manifest.read_text())
        replay_payload: object = json.loads(arguments.replay_manifest.read_text())
        if not isinstance(video_payload, dict) or not isinstance(replay_payload, dict):
            parser.error("alignment manifests must contain JSON objects")
        video = cast(dict[str, object], video_payload)
        replay = cast(dict[str, object], replay_payload)
        required = {
            "video run ID": video.get("run_id"),
            "video match ID": video.get("match_id"),
            "replay run ID": replay.get("run_id"),
            "replay match ID": replay.get("match_id"),
        }
        if any(not isinstance(value, str) or not value for value in required.values()):
            parser.error("both manifests require run_id and match_id")
        anchors: list[AlignmentAnchor] = []
        for raw_anchor in arguments.anchors:
            label, separator, remainder = raw_anchor.partition("=")
            raw_video, time_separator, raw_event = remainder.partition("=")
            if not separator or not time_separator or not label:
                parser.error(
                    "--anchor must use LABEL=VIDEO_SECONDS=EVENT_SECONDS"
                )
            try:
                anchors.append(
                    AlignmentAnchor(
                        label=label,
                        video_timestamp_s=float(raw_video),
                        event_timestamp_s=float(raw_event),
                    )
                )
            except ValueError as error:
                parser.error(str(error))
        alignment = ReplayAlignment(
            alignment_id=f"{video['run_id']}:{replay['run_id']}",
            video_run_id=cast(str, video["run_id"]),
            replay_run_id=cast(str, replay["run_id"]),
            video_match_id=cast(str, video["match_id"]),
            event_match_id=cast(str, replay["match_id"]),
            method=arguments.method,
            anchors=tuple(anchors),
            validated_at=datetime.now(UTC),
            limitations=(
                "Synchronization is valid only inside the anchored continuous "
                "video segment.",
            ),
        )
        write_replay_alignment(alignment, arguments.output)
        print(
            json.dumps(
                alignment.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "benchmark":
        result = evaluate_benchmark_file(arguments.input, arguments.output)
        print(json.dumps(result.model_dump(), indent=2, sort_keys=True))
        return
    if arguments.command == "benchmark-pitch":
        result = evaluate_pitch_localization(
            read_track_frames(arguments.tracks),
            parse_soccernet_gamestate(arguments.labels),
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(result.model_dump_json(indent=2) + "\n")
        if arguments.validation_run is not None:
            manifest = json.loads(arguments.validation_run.read_text())
            artifacts = manifest.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ValueError("validation run artifacts must be an object")
            artifacts["pitch_localization"] = str(arguments.output)
            arguments.validation_run.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps(result.model_dump(), indent=2, sort_keys=True))
        return
    if arguments.command == "benchmark-ball":
        result = evaluate_ball_detection(
            read_track_frames(arguments.tracks),
            parse_soccernet_gamestate(arguments.labels),
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(result.model_dump_json(indent=2) + "\n")
        if arguments.validation_run is not None:
            manifest = json.loads(arguments.validation_run.read_text())
            artifacts = manifest.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ValueError("validation run artifacts must be an object")
            artifacts["ball_detection"] = str(arguments.output)
            arguments.validation_run.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps(result.model_dump(), indent=2, sort_keys=True))
        return
    if arguments.command == "benchmark-teams":
        result = evaluate_team_classification(
            read_track_frames(arguments.tracks),
            parse_soccernet_gamestate(arguments.labels),
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(result.model_dump_json(indent=2) + "\n")
        if arguments.validation_run is not None:
            manifest = json.loads(arguments.validation_run.read_text())
            artifacts = manifest.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ValueError("validation run artifacts must be an object")
            artifacts["team_classification"] = str(arguments.output)
            arguments.validation_run.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps(result.model_dump(), indent=2, sort_keys=True))
        return
    if arguments.command == "apply-homographies":
        source_frames = read_track_frames(arguments.tracks)
        homographies = read_ground_homographies(arguments.homographies)
        if arguments.video is None:
            frames = apply_ground_homographies(source_frames, homographies)
        else:
            target_indices = {frame.frame_index for frame in source_frames}
            final_index = max(target_indices, default=-1)
            images_by_frame: dict[int, NDArray[np.uint8]] = {}
            for video_frame in iter_frames(arguments.video):
                if video_frame.index > final_index:
                    break
                if video_frame.index in target_indices:
                    images_by_frame[video_frame.index] = video_frame.image
            frames = apply_ground_homographies_with_temporal_recovery(
                source_frames,
                homographies,
                images_by_frame=images_by_frame,
                max_age_frames=arguments.max_temporal_age,
            )
        write_track_frames(frames, arguments.output)
        metrics_path, control_path = write_spatial_artifacts(
            frames,
            arguments.output.parent,
        )
        summary = {
            "frames": len(frames),
            "frames_usable": sum(frame.quality.usable for frame in frames),
            "mapped_objects": sum(
                item.pitch_x is not None for frame in frames for item in frame.objects
            ),
            "output": str(arguments.output),
        }
        if arguments.validation_run is not None:
            manifest = json.loads(arguments.validation_run.read_text())
            artifacts = manifest.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ValueError("validation run artifacts must be an object")
            artifacts["tracks"] = str(arguments.output)
            artifacts["homographies"] = str(arguments.homographies)
            artifacts["metrics"] = str(metrics_path)
            artifacts["pitch_control"] = str(control_path)
            manifest["frames_usable"] = summary["frames_usable"]
            arguments.validation_run.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    if arguments.command == "analyze-events":
        manifest = analyze_statsbomb_match(
            IntelligenceConfig(
                run_id=arguments.output.name,
                match_id=arguments.match_id,
                match_date=arguments.match_date,
                source=arguments.input,
                output=arguments.output,
                focus_team=arguments.focus_team,
                opponent=arguments.opponent,
            )
        )
        print(
            json.dumps(
                manifest.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "profile-opponent":
        matches: list[OpponentProfileMatch] = []
        for match_source in arguments.match_sources:
            reference, separator, source = match_source.partition("=")
            match_id, date_separator, raw_date = reference.partition("@")
            if not separator or not match_id or not source:
                parser.error("--match-source must use MATCH_ID@YYYY-MM-DD=PATH")
            match_date = _iso_date(raw_date) if date_separator else None
            matches.append(
                OpponentProfileMatch(
                    match_id=match_id,
                    match_date=match_date,
                    source=Path(source),
                )
            )
        manifest = analyze_statsbomb_opponent(
            OpponentProfileConfig(
                run_id=arguments.output.name,
                opponent=arguments.opponent,
                matches=tuple(matches),
                output=arguments.output,
            )
        )
        print(
            json.dumps(
                manifest.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command == "evaluate-danger":
        possessions: list[PossessionSummary] = []
        match_order: list[str] = []
        for match_source in arguments.match_sources:
            match_id, separator, source = match_source.partition("=")
            if not separator or not match_id or not source:
                parser.error("--match-source must use MATCH_ID=PATH")
            match_order.append(match_id)
            possessions.extend(
                build_possessions(read_statsbomb_events(Path(source), match_id=match_id))
            )
        report = evaluate_danger_model(
            possessions,
            DangerEvaluationConfig(
                match_order=tuple(match_order),
                validation_match_count=arguments.validation_matches,
                test_match_count=arguments.test_matches,
                output=arguments.output,
            ),
        )
        print(json.dumps(report.model_dump(), indent=2, sort_keys=True))
        return
    if arguments.command == "evaluate-alerts":
        replay_payload = cast(
            dict[str, object],
            json.loads(arguments.replay_manifest.read_text()),
        )
        profile_payload = cast(
            dict[str, object],
            json.loads(arguments.profile_manifest.read_text()),
        )
        replay_artifacts = cast(
            dict[str, object],
            replay_payload.get("artifacts"),
        )
        profile_artifacts = cast(
            dict[str, object],
            profile_payload.get("artifacts"),
        )
        events_path = arguments.repository_root / str(replay_artifacts.get("events"))
        frontier_path = arguments.repository_root / str(profile_artifacts.get("route_frontier"))
        event_payloads: list[str] = (
            pl.read_parquet(events_path).sort("event_index").get_column("payload_json").to_list()
        )
        events = [NormalizedEvent.model_validate_json(payload) for payload in event_payloads]
        frontier_payload = cast(
            list[object],
            json.loads(frontier_path.read_text()),
        )
        profiles = [RouteProfile.model_validate(item) for item in frontier_payload]
        raw_profile_date = profile_payload.get("latest_source_match_date")
        raw_replay_date = replay_payload.get("match_date")
        if not isinstance(raw_profile_date, str) or not isinstance(
            raw_replay_date,
            str,
        ):
            parser.error("both manifests require chronological match dates")
        raw_match_ids: object = profile_payload.get("match_ids")
        if not isinstance(raw_match_ids, list):
            parser.error("profile manifest requires source match IDs")
        match_id_values = cast(list[object], raw_match_ids)
        if not all(isinstance(item, str) for item in match_id_values):
            parser.error("profile manifest requires source match IDs")
        report = evaluate_tactical_alerts(
            events,
            profiles,
            focus_team_name=str(replay_payload.get("focus_team")),
            profile_run_id=str(profile_payload.get("run_id")),
            profile_match_ids=tuple(cast(list[str], match_id_values)),
            profile_latest_match_date=date.fromisoformat(raw_profile_date),
            replay_run_id=str(replay_payload.get("run_id")),
            replay_match_id=str(replay_payload.get("match_id")),
            replay_match_date=date.fromisoformat(raw_replay_date),
            sample_every_events=arguments.sample_every_events,
            max_exposure=arguments.max_exposure,
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(report.model_dump_json(indent=2) + "\n")
        print(
            json.dumps(
                report.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.command not in {"process", "validate"}:
        parser.error("a supported command is required")
    selected_device = select_torch_device(arguments.device)
    backend = RoboflowSportsBackend(
        player_model_path=arguments.player_model,
        pitch_model_path=arguments.pitch_model,
        device=selected_device,
        ball_model_path=arguments.ball_model,
    )
    started = time.perf_counter()
    report = process_video(
        PipelineConfig(
            match_id=arguments.match_id or arguments.video.stem,
            video=arguments.video,
            output=arguments.output,
            backend=backend,
            pitch_targets=ROBOFLOW_PITCH_TARGETS_M,
            team_classifier=TeamClassifier() if arguments.classify_teams else None,
            start_frame=arguments.start_frame,
            frame_stride=arguments.frame_stride,
            max_frames=arguments.max_frames,
        )
    )
    if arguments.command == "validate":
        elapsed = time.perf_counter() - started
        models = [
            ModelArtifact(
                name="players",
                path=str(arguments.player_model),
                sha256=sha256_file(arguments.player_model),
            ),
            ModelArtifact(
                name="pitch",
                path=str(arguments.pitch_model),
                sha256=sha256_file(arguments.pitch_model),
            ),
        ]
        if arguments.ball_model is not None:
            models.append(
                ModelArtifact(
                    name="ball",
                    path=str(arguments.ball_model),
                    sha256=sha256_file(arguments.ball_model),
                )
            )
        run = ValidationRun(
            run_id=arguments.output.name,
            match_id=report.match_id,
            source_path=str(arguments.video),
            source_sha256=sha256_file(arguments.video),
            models=tuple(models),
            requested_device=arguments.device,
            selected_device=selected_device,
            hardware=hardware_summary(),
            dependency_versions=dependency_versions(),
            frames_seen=report.frames_seen,
            frames_usable=report.frames_usable,
            elapsed_s=elapsed,
            processing_fps=report.processing_fps,
            artifacts={
                "tracks": report.tracks_path,
                "metrics": report.metrics_path,
                "pitch_control": report.control_path,
                "radar": report.radar_path,
            },
            status="completed",
        )
        write_validation_run(run, arguments.output / "validation-run.json")
    print(json.dumps(asdict(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
