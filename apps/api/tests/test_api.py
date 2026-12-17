import json
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import httpx
import polars as pl
from control_room_api.main import create_app
from control_room_vision.alignment import AlignmentAnchor, ReplayAlignment
from control_room_vision.contracts import (
    BallEvidenceSource,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.events import EventType, NormalizedEvent
from control_room_vision.persistence import write_track_frames
from starlette.testclient import TestClient


def validation_fixture(tmp_path: Path) -> tuple[Path, Path]:
    repository = tmp_path / "repository"
    artifacts = repository / "artifacts" / "demo"
    source = repository / "data" / "raw" / "video" / "clip.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"video")
    frame = TrackFrame(
        match_id="demo",
        frame_index=12,
        timestamp_s=0.4,
        source_width=1280,
        source_height=720,
        quality=FrameQuality(
            perception=0.9,
            calibration=0.8,
            visibility=0.5,
            usable=True,
        ),
        objects=(
            TrackedObject(
                track_id=900_000,
                object_class=ObjectClass.BALL,
                confidence=0.2,
                image_x=600,
                image_y=400,
                pitch_x=50,
                pitch_y=30,
            ),
        ),
    )
    tracks = artifacts / "tracks.parquet"
    write_track_frames([frame], tracks)
    control = artifacts / "pitch-control.parquet"
    pl.DataFrame(
        [
            {
                "frame_index": 12,
                "timestamp_s": 0.4,
                "available": True,
                "label": "visible-area estimate",
                "visible_players": 14,
                "team_zero_control_share": 0.7,
                "team_one_control_share": 0.3,
            }
        ]
    ).write_parquet(control)
    pitch_validation = artifacts / "pitch-localization.json"
    pitch_validation.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dataset": "SoccerNet Game State",
                "sequence": "SNGS-033",
                "dataset_version": "1.3",
                "status": "passed",
                "image_matches": 40,
                "mapped_matches": 38,
                "mapping_coverage": 0.95,
                "median_error_m": 1.8,
                "p95_error_m": 4.2,
                "within_5m_rate": 0.97,
                "reasons": [],
            }
        )
    )
    team_validation = artifacts / "team-classification.json"
    team_validation.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dataset": "SoccerNet Game State",
                "sequence": "SNGS-033",
                "dataset_version": "1.3",
                "status": "passed",
                "image_matches": 40,
                "classified_matches": 39,
                "classification_coverage": 0.975,
                "permutation_invariant_accuracy": 0.97,
                "team_zero_label": "right",
                "reasons": [],
            }
        )
    )
    spatial_validation = artifacts / "spatial-model-evaluation.json"
    spatial_validation.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "evaluation": "spatial_model_vs_reference",
                "status": "passed",
            }
        )
    )
    (artifacts / "validation-run.json").write_text(
        json.dumps(
            {
                "run_id": "demo",
                "status": "completed",
                "selected_device": "mps",
                "created_at": "2026-07-24T12:00:00Z",
                "frames_seen": 1,
                "frames_usable": 1,
                "source_path": "data/raw/video/clip.mp4",
                "artifacts": {
                    "tracks": "artifacts/demo/tracks.parquet",
                    "pitch_control": "artifacts/demo/pitch-control.parquet",
                    "pitch_localization": (
                        "artifacts/demo/pitch-localization.json"
                    ),
                    "team_classification": (
                        "artifacts/demo/team-classification.json"
                    ),
                    "spatial_model_evaluation": (
                        "artifacts/demo/spatial-model-evaluation.json"
                    ),
                },
            }
        )
    )
    intelligence = repository / "artifacts" / "intelligence" / "arsenal-liverpool"
    intelligence.mkdir(parents=True)
    frontier = intelligence / "route-frontier.json"
    frontier.write_text(
        json.dumps(
            [
                {
                    "schema_version": "1.0",
                    "model_version": "transparent_heuristic_v1",
                    "team_name": "Arsenal",
                    "opponent_name": "Liverpool",
                    "route": "box_access",
                    "sample_size": 21,
                    "mean_shot_generation_probability": 0.5,
                    "mean_estimated_xg_potential": 0.08,
                    "mean_defensive_exposure_probability": 0.18,
                    "observed_shot_rate": 0.38,
                    "observed_xg_per_possession": 0.086,
                    "observed_danger_after_loss_rate": 0.05,
                    "observed_transition_xg_against_per_possession": 0,
                    "on_frontier": True,
                    "dominated_by": [],
                    "limitations": "One-match descriptive fixture.",
                },
                {
                    "schema_version": "1.0",
                    "model_version": "transparent_heuristic_v1",
                    "team_name": "Arsenal",
                    "opponent_name": "Liverpool",
                    "route": "set_piece",
                    "sample_size": 8,
                    "mean_shot_generation_probability": 0.35,
                    "mean_estimated_xg_potential": 0.05,
                    "mean_defensive_exposure_probability": 0.14,
                    "observed_shot_rate": 0.25,
                    "observed_xg_per_possession": 0.02,
                    "observed_danger_after_loss_rate": 0.05,
                    "observed_transition_xg_against_per_possession": 0,
                    "on_frontier": True,
                    "dominated_by": [],
                    "limitations": "One-match descriptive fixture.",
                }
            ]
        )
    )
    events = [
        NormalizedEvent(
            provider="statsbomb_open_data",
            match_id="3749448",
            event_id=f"event-{index}",
            index=index,
            period=1,
            minute=(index * 10) // 60,
            second=(index * 10) % 60,
            timestamp_s=float(index * 10),
            team_id=1,
            team_name="Arsenal",
            possession_id=index,
            possession_team_id=1,
            possession_team_name="Arsenal",
            event_type=EventType.PASS,
            source_type_name="Pass",
            play_pattern="Regular Play",
        )
        for index in range(1, 8)
    ]
    events_path = intelligence / "events.parquet"
    pl.DataFrame(
        [
            {
                "event_index": item.index,
                "payload_json": item.model_dump_json(),
            }
            for item in events
        ]
    ).write_parquet(events_path)
    (intelligence / "intelligence-run.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "run_id": "arsenal-liverpool",
                "mode": "event_data_analysis",
                "provider": "statsbomb_open_data",
                "match_id": "3749448",
                "focus_team": "Arsenal",
                "opponent": "Liverpool",
                "created_at": "2026-07-24T13:00:00Z",
                "source_path": "data/raw/statsbomb/events/3749448.json",
                "source_sha256": "a" * 64,
                "event_count": 3032,
                "possession_count": 198,
                "model_version": "transparent_heuristic_v1",
                "artifacts": {
                    "events": (
                        "artifacts/intelligence/arsenal-liverpool/"
                        "events.parquet"
                    ),
                    "route_frontier": (
                        "artifacts/intelligence/arsenal-liverpool/"
                        "route-frontier.json"
                    )
                },
                "limitations": ["One-match descriptive fixture."],
            }
        )
    )
    profile = repository / "artifacts" / "intelligence" / "liverpool-profile"
    profile.mkdir(parents=True)
    profile_frontier = profile / "route-frontier.json"
    profile_frontier.write_text(frontier.read_text())
    (profile / "intelligence-run.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "run_id": "liverpool-profile",
                "mode": "opponent_profile",
                "provider": "statsbomb_open_data",
                "focus_team": "Opponent sample",
                "opponent": "Liverpool",
                "created_at": "2026-07-24T14:00:00Z",
                "match_ids": ["match-1", "match-2"],
                "match_count": 2,
                "contributing_teams": ["Arsenal", "Chelsea"],
                "event_count": 6000,
                "possession_count": 400,
                "model_version": "transparent_heuristic_v1",
                "artifacts": {
                    "route_frontier": (
                        "artifacts/intelligence/liverpool-profile/"
                        "route-frontier.json"
                    )
                },
                "limitations": ["Multi-match descriptive fixture."],
            }
        )
    )
    model_report = repository / "artifacts" / "models" / "danger" / "model-report.json"
    model_report.parent.mkdir(parents=True)
    model_report.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "model_version": "danger_logistic_v1",
                "target": "opponent_dangerous_state_after_loss",
                "created_at": "2026-07-24T15:00:00Z",
                "selected_model": "logistic",
                "selection_basis": "validation_brier_score",
                "train_match_ids": ["m1", "m2"],
                "validation_match_ids": ["m3"],
                "test_match_ids": ["m4"],
                "logistic_test": {
                    "sample_size": 200,
                    "brier_score": 0.11,
                    "roc_auc": 0.66,
                    "pr_auc": 0.24,
                    "calibration_error": 0.01,
                },
                "heuristic_test": {
                    "sample_size": 200,
                    "brier_score": 0.13,
                    "roc_auc": 0.47,
                    "pr_auc": 0.13,
                    "calibration_error": 0.08,
                },
            }
        )
    )
    return repository, repository / "artifacts"


def test_api_discovers_run_and_serves_synchronized_state(tmp_path: Path) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    runs = client.get("/api/runs")
    frames = client.get("/api/runs/demo/frames")
    control = client.get("/api/runs/demo/control")

    assert runs.status_code == 200
    assert runs.json()[0]["run_id"] == "demo"
    assert runs.json()[0]["mapping_validation"] == "passed"
    assert runs.json()[0]["team_validation"] == "passed"
    assert frames.json()[0]["frame_index"] == 12
    assert frames.json()[0]["quality"]["usable"] is True
    assert control.json()[0]["label"] == "visible-area estimate"


def test_api_health_reports_service_readiness(tmp_path: Path) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "service": "control-room-api",
        "schema_version": "1.0",
    }


def test_api_serves_only_source_file_declared_by_discovered_run(tmp_path: Path) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get("/api/runs/demo/source")
    traversal = client.get("/api/runs/../../outside/source")

    assert response.status_code == 200
    assert response.content == b"video"
    assert traversal.status_code in (404, 422)


def test_api_withholds_event_video_sync_without_validated_alignment(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/replays/arsenal-liverpool/alignment?video_run_id=demo"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["synchronized"] is False


def test_api_publishes_only_same_match_validated_alignment(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    video_manifest = repository / "artifacts/demo/validation-run.json"
    video_payload = json.loads(video_manifest.read_text())
    video_payload["match_id"] = "3749448"
    video_manifest.write_text(json.dumps(video_payload))
    alignment = ReplayAlignment(
        alignment_id="demo-arsenal-liverpool",
        video_run_id="demo",
        replay_run_id="arsenal-liverpool",
        video_match_id="3749448",
        event_match_id="3749448",
        method="manual_anchor_fit",
        anchors=(
            AlignmentAnchor(
                label="kick-off",
                video_timestamp_s=10.0,
                event_timestamp_s=0.0,
            ),
            AlignmentAnchor(
                label="restart",
                video_timestamp_s=310.0,
                event_timestamp_s=300.1,
            ),
            AlignmentAnchor(
                label="late first half",
                video_timestamp_s=610.0,
                event_timestamp_s=600.0,
            ),
        ),
        validated_at=datetime(2026, 7, 25, 12, tzinfo=UTC),
        limitations=("Validated only inside the anchored segment.",),
    )
    alignment_path = (
        repository
        / "artifacts/alignments/demo-arsenal-liverpool/replay-alignment.json"
    )
    alignment_path.parent.mkdir(parents=True)
    alignment_path.write_text(
        json.dumps(
            alignment.model_dump(
                mode="json",
                exclude_computed_fields=True,
            )
        )
    )
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/replays/arsenal-liverpool/alignment?video_run_id=demo"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "validated"
    assert response.json()["synchronized"] is True
    assert response.json()["event_start_s"] == 0.0
    assert response.json()["event_end_s"] == 600.0
    assert response.json()["maximum_residual_s"] < 0.1


def test_api_discovers_opponent_intelligence_and_route_frontier(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    runs = client.get("/api/intelligence")
    run = client.get("/api/intelligence/arsenal-liverpool")
    frontier = client.get("/api/intelligence/arsenal-liverpool/frontier")

    assert runs.status_code == 200
    assert runs.json()[0]["focus_team"] == "Opponent sample"
    assert runs.json()[0]["match_count"] == 2
    assert runs.json()[0]["contributing_teams"] == ["Arsenal", "Chelsea"]
    assert run.json()["opponent"] == "Liverpool"
    assert frontier.json()[0]["route"] == "box_access"
    assert frontier.json()[0]["mean_estimated_xg_potential"] == 0.08


def test_api_exposes_current_model_selection_evidence(tmp_path: Path) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get("/api/models/current")

    assert response.status_code == 200
    assert response.json()["selected_model"] == "logistic"
    assert response.json()["selection_basis"] == "validation_brier_score"
    assert response.json()["logistic_test"]["brier_score"] == 0.11
    assert response.json()["heuristic_test"]["brier_score"] == 0.13


def test_api_builds_falsifiable_hypothesis_inside_selected_risk(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/intelligence/arsenal-liverpool/hypothesis?max_exposure=0.15"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "draft"
    assert response.json()["route"] == "set_piece"
    assert response.json()["risk_ceiling"] == 0.15
    assert response.json()["falsifier"]["minimum_live_possessions"] == 5


def test_api_lists_and_selects_reviewable_hypotheses(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    candidates = client.get(
        "/api/intelligence/arsenal-liverpool/hypotheses?max_exposure=0.20"
    )
    selected = client.get(
        "/api/intelligence/arsenal-liverpool/hypothesis"
        "?max_exposure=0.20&route=set_piece"
    )

    assert candidates.status_code == 200
    assert [item["route"] for item in candidates.json()] == [
        "box_access",
        "set_piece",
    ]
    assert selected.status_code == 200
    assert selected.json()["route"] == "set_piece"


def test_api_replay_snapshot_and_event_page_are_reconnect_safe(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    page = client.get(
        "/api/replays/arsenal-liverpool/events?after_sequence=0&limit=1"
    )
    snapshot = client.get(
        "/api/replays/arsenal-liverpool/snapshot?sequence=1"
    )
    reconnected = client.get(
        "/api/replays/arsenal-liverpool/snapshot?sequence=1"
    )

    assert page.status_code == 200
    assert page.json()[0]["sequence"] == 1
    assert page.json()[0]["event"]["event_id"] == "event-2"
    assert snapshot.status_code == 200
    assert snapshot.json() == reconnected.json()
    assert snapshot.json()["sequence"] == 1
    assert snapshot.json()["timestamp_s"] == 20.0
    assert snapshot.json()["match_to_date"]["event_count"] == 2


def test_api_streams_ordered_replay_frames_and_resumes_after_sequence(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = TestClient(create_app(artifacts, repository))
    query = (
        "?profile_run_id=liverpool-profile"
        "&max_exposure=0.15"
        "&route=set_piece"
        "&interval_ms=0"
        "&heartbeat_ms=1"
    )

    with client.websocket_connect(
        f"/api/replays/arsenal-liverpool/stream{query}&after_sequence=0"
    ) as socket:
        first = socket.receive_json()

    with client.websocket_connect(
        f"/api/replays/arsenal-liverpool/stream{query}&after_sequence=1"
    ) as reconnected:
        resumed = reconnected.receive_json()

    assert first["kind"] == "replay.frame"
    assert first["sequence"] == 1
    assert first["match_id"] == "3749448"
    assert first["payload"]["event"]["event_id"] == "event-2"
    assert first["payload"]["state"]["sequence"] == 1
    assert first["payload"]["hypothesis_status"]["sequence"] == 1
    assert first["payload"]["hypothesis_status"]["hypothesis"]["route"] == (
        "set_piece"
    )
    assert isinstance(first["payload"]["alerts"], list)
    assert resumed["kind"] == "replay.frame"
    assert resumed["sequence"] == 2
    assert resumed["payload"]["event"]["event_id"] == "event-3"


def test_api_stream_emits_completion_then_heartbeat_when_caught_up(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = TestClient(create_app(artifacts, repository))

    with client.websocket_connect(
        "/api/replays/arsenal-liverpool/stream"
        "?profile_run_id=liverpool-profile"
        "&max_exposure=0.15"
        "&after_sequence=6"
        "&interval_ms=0"
        "&heartbeat_ms=1"
    ) as socket:
        completed = socket.receive_json()
        heartbeat = socket.receive_json()

    assert completed["kind"] == "replay.completed"
    assert completed["sequence"] == 7
    assert completed["payload"] == {"event_count": 7}
    assert heartbeat["kind"] == "replay.heartbeat"
    assert heartbeat["sequence"] == 8
    assert heartbeat["payload"] == {"after_sequence": 6}


def test_api_monitors_pre_match_hypothesis_without_using_future_events(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/replays/arsenal-liverpool/hypothesis-status"
        "?profile_run_id=liverpool-profile"
        "&max_exposure=0.15"
        "&sequence=1"
    )

    assert response.status_code == 200
    assert response.json()["sequence"] == 1
    assert response.json()["hypothesis"]["route"] == "set_piece"
    assert response.json()["assessment"]["status"] == "pending"
    assert response.json()["assessment"]["live_possession_count"] == 0
    assert response.json()["assessment"]["minimum_live_possessions"] == 5


def test_api_monitors_the_analyst_selected_hypothesis_route(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/replays/arsenal-liverpool/hypothesis-status"
        "?profile_run_id=liverpool-profile"
        "&max_exposure=0.20"
        "&route=box_access"
        "&sequence=1"
    )

    assert response.status_code == 200
    assert response.json()["hypothesis"]["route"] == "box_access"


def test_api_publishes_bounded_alerts_with_supporting_possessions(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/replays/arsenal-liverpool/alerts"
        "?profile_run_id=liverpool-profile"
        "&max_exposure=0.15"
        "&sequence=6"
    )

    assert response.status_code == 200
    assert len(response.json()) <= 3
    assert response.json()[0]["alert_id"] == "sterile_control:3749448"
    assert response.json()[0]["alert_type"] == "sterile_control"
    assert response.json()[0]["sample_size"] == 6
    assert response.json()[0]["supporting_possession_ids"] == [1, 2, 3, 4, 5, 6]


def test_api_persists_verified_analyst_decision_across_restart(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    decision = client.patch(
        "/api/replays/arsenal-liverpool/alerts/sterile_control:3749448",
        json={
            "status": "dismissed",
            "note": "Structure corrected from the touchline.",
            "sequence": 6,
            "profile_run_id": "liverpool-profile",
            "max_exposure": 0.15,
        },
    )
    restarted = cast(
        httpx.Client,
        TestClient(create_app(artifacts, repository)),
    )
    decisions = restarted.get(
        "/api/replays/arsenal-liverpool/decisions"
    )

    assert decision.status_code == 200
    assert decision.json()["alert_id"] == "sterile_control:3749448"
    assert decision.json()["status"] == "dismissed"
    assert decisions.status_code == 200
    assert decisions.json() == [decision.json()]


def test_api_keeps_decision_attached_after_alert_crosses_time_bucket(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    events = [
        NormalizedEvent(
            provider="statsbomb_open_data",
            match_id="3749448",
            event_id=f"event-{index}",
            index=index,
            period=1,
            minute=(index * 30) // 60,
            second=(index * 30) % 60,
            timestamp_s=float(index * 30),
            team_id=1,
            team_name="Arsenal",
            possession_id=index,
            possession_team_id=1,
            possession_team_name="Arsenal",
            event_type=EventType.PASS,
            source_type_name="Pass",
            play_pattern="Regular Play",
        )
        for index in range(1, 16)
    ]
    pl.DataFrame(
        [
            {
                "event_index": item.index,
                "payload_json": item.model_dump_json(),
            }
            for item in events
        ]
    ).write_parquet(
        repository
        / "artifacts/intelligence/arsenal-liverpool/events.parquet"
    )
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    decision = client.patch(
        "/api/replays/arsenal-liverpool/alerts/sterile_control:3749448",
        json={
            "status": "dismissed",
            "note": "Reviewed once; keep this decision attached.",
            "sequence": 6,
            "profile_run_id": "liverpool-profile",
            "max_exposure": 0.15,
        },
    )
    later_alerts = client.get(
        "/api/replays/arsenal-liverpool/alerts"
        "?profile_run_id=liverpool-profile"
        "&max_exposure=0.15"
        "&sequence=14"
    )
    decisions = client.get("/api/replays/arsenal-liverpool/decisions")

    assert decision.status_code == 200
    assert later_alerts.status_code == 200
    assert later_alerts.json()[0]["alert_id"] == decision.json()["alert_id"]
    assert decisions.json() == [decision.json()]


def test_api_builds_halftime_brief_from_confirmed_alert_evidence(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))
    decision = client.patch(
        "/api/replays/arsenal-liverpool/alerts/sterile_control:3749448",
        json={
            "status": "confirmed",
            "note": "Create more occupation between the lines.",
            "sequence": 6,
            "profile_run_id": "liverpool-profile",
            "max_exposure": 0.15,
        },
    )

    brief = client.get(
        "/api/replays/arsenal-liverpool/halftime"
    )

    assert decision.status_code == 200
    assert brief.status_code == 200
    assert brief.json()["approved_evidence_count"] == 1
    assert brief.json()["dismissed_evidence_count"] == 0
    assert brief.json()["sections"][0]["section_id"] == "possible_responses"
    assert (
        brief.json()["sections"][0]["items"][0]["note"]
        == "Create more occupation between the lines."
    )


def test_api_publishes_coach_insights_for_selected_team(tmp_path: Path) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    team_zero = client.get("/api/runs/demo/coach-insights?our_team_id=0")
    team_one = client.get("/api/runs/demo/coach-insights?our_team_id=1")
    invalid = client.get("/api/runs/demo/coach-insights?our_team_id=2")

    assert team_zero.status_code == 200
    assert team_zero.json()[0]["state"] == "opportunity"
    assert team_zero.json()[0]["review_mode"] == "act"
    assert team_one.json()[0]["state"] == "threat"
    assert invalid.status_code == 422


def test_api_preserves_forecast_provenance_and_monitor_only_coaching(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    forecast = TrackedObject(
        track_id=900_000,
        object_class=ObjectClass.BALL,
        confidence=0.2,
        image_x=604,
        image_y=400,
        pitch_x=51,
        pitch_y=30,
        evidence_source=BallEvidenceSource.FORECAST,
        evidence_age_frames=2,
        evidence_reliability=0.65**2,
    )
    frame = TrackFrame(
        match_id="demo",
        frame_index=12,
        timestamp_s=0.4,
        source_width=1280,
        source_height=720,
        quality=FrameQuality(
            perception=0.9,
            calibration=0.8,
            visibility=0.5,
            usable=True,
        ),
        objects=(forecast,),
    )
    write_track_frames([frame], artifacts / "demo" / "tracks.parquet")
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    frames = client.get("/api/runs/demo/frames")
    insights = client.get("/api/runs/demo/coach-insights?our_team_id=0")

    assert frames.status_code == 200
    assert frames.json()[0]["objects"][0]["evidence_source"] == "forecast"
    assert frames.json()[0]["objects"][0]["evidence_age_frames"] == 2
    assert frames.json()[0]["objects"][0]["evidence_reliability"] == 0.65**2
    assert insights.status_code == 200
    assert insights.json()[0]["review_mode"] == "monitor"
    assert insights.json()[0]["evidence_strength"] == "limited"


def test_api_withholds_spatial_trend_without_enough_model_evidence(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/runs/demo/spatial-trend"
        "?our_team_id=0&attacking_direction=-1"
    )
    invalid_direction = client.get(
        "/api/runs/demo/spatial-trend"
        "?our_team_id=0&attacking_direction=0"
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "unavailable",
        "source": "model_derived_tracking",
        "reason": "insufficient_ball_linked_possession_states",
        "valid_state_count": 0,
        "required_state_count": 25,
        "trend": None,
        "limitations": (
            "Requires professionally validated pitch mapping and team "
            "separation. Visible-player spatial proxy only; it is not xG "
            "and cannot recover off-camera structure."
        ),
    }
    assert invalid_direction.status_code == 422


def test_api_withholds_spatial_trend_without_reference_validation(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    manifest_path = artifacts / "demo" / "validation-run.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["artifacts"]["spatial_model_evaluation"]
    manifest_path.write_text(json.dumps(manifest))
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/runs/demo/spatial-trend"
        "?our_team_id=0&attacking_direction=-1"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["reason"] == "spatial_model_not_validated"


def test_api_publishes_spatial_trend_from_sufficient_model_evidence(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    objects = tuple(
        [
            TrackedObject(
                track_id=index,
                object_class=ObjectClass.PLAYER,
                team_id=0,
                confidence=1,
                image_x=x * 10,
                image_y=y * 10,
                pitch_x=x,
                pitch_y=y,
            )
            for index, (x, y) in enumerate(
                ((60, 34), (45, 20), (35, 34), (25, 48)),
                start=1,
            )
        ]
        + [
            TrackedObject(
                track_id=index,
                object_class=ObjectClass.PLAYER,
                team_id=1,
                confidence=1,
                image_x=x * 10,
                image_y=y * 10,
                pitch_x=x,
                pitch_y=y,
            )
            for index, (x, y) in enumerate(
                ((68, 34), (72, 18), (78, 34), (82, 50)),
                start=10,
            )
        ]
        + [
            TrackedObject(
                track_id=99,
                object_class=ObjectClass.BALL,
                confidence=1,
                image_x=605,
                image_y=340,
                pitch_x=60.5,
                pitch_y=34,
            )
        ]
    )
    frames = [
        TrackFrame(
            match_id="demo",
            frame_index=index,
            timestamp_s=index / 10,
            source_width=1280,
            source_height=720,
            quality=FrameQuality(
                perception=1,
                calibration=1,
                visibility=0.5,
                usable=True,
            ),
            objects=objects,
        )
        for index in range(30)
    ]
    write_track_frames(frames, artifacts / "demo" / "tracks.parquet")
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get(
        "/api/runs/demo/spatial-trend"
        "?our_team_id=0&attacking_direction=1"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "available"
    assert response.json()["source"] == "model_derived_tracking"
    assert response.json()["valid_state_count"] == 30
    assert response.json()["trend"]["sample_size"] == 30
    assert response.json()["trend"]["state"] == "stable"


def test_api_withholds_insight_when_historical_run_has_no_control(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    manifest_path = artifacts / "demo" / "validation-run.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["artifacts"]["pitch_control"]
    manifest_path.write_text(json.dumps(manifest))
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    response = client.get("/api/runs/demo/coach-insights?our_team_id=0")

    assert response.status_code == 200
    assert response.json()[0]["state"] == "no_reliable_view"
    assert response.json()[0]["suggested_review"] is None


def test_api_withholds_tactical_claims_without_professional_mapping_validation(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    manifest_path = artifacts / "demo" / "validation-run.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["artifacts"]["pitch_localization"]
    manifest_path.write_text(json.dumps(manifest))
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    runs = client.get("/api/runs")
    run = client.get("/api/runs/demo")
    insight = client.get("/api/runs/demo/coach-insights?our_team_id=0")

    assert runs.json()[0]["mapping_validation"] == "unvalidated"
    assert run.json()["mapping_validation"] == "unvalidated"
    assert insight.json()[0]["state"] == "no_reliable_view"
    assert (
        insight.json()[0]["explanation"]
        == "This camera map has not passed professional-footage validation."
    )


def test_api_exposes_failed_professional_mapping_benchmark(tmp_path: Path) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    benchmark_path = artifacts / "demo" / "pitch-localization.json"
    benchmark = json.loads(benchmark_path.read_text())
    benchmark["status"] = "failed"
    benchmark["reasons"] = ["mapping_coverage_below_threshold"]
    benchmark_path.write_text(json.dumps(benchmark))
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    run = client.get("/api/runs/demo")
    insight = client.get("/api/runs/demo/coach-insights?our_team_id=0")

    assert run.json()["mapping_validation"] == "failed"
    assert insight.json()[0]["state"] == "no_reliable_view"


def test_api_withholds_team_relative_claims_without_team_validation(
    tmp_path: Path,
) -> None:
    repository, artifacts = validation_fixture(tmp_path)
    manifest_path = artifacts / "demo" / "validation-run.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["artifacts"]["team_classification"]
    manifest_path.write_text(json.dumps(manifest))
    client = cast(httpx.Client, TestClient(create_app(artifacts, repository)))

    run = client.get("/api/runs/demo")
    insight = client.get("/api/runs/demo/coach-insights?our_team_id=0")

    assert run.json()["team_validation"] == "unvalidated"
    assert insight.json()[0]["state"] == "no_reliable_view"
    assert (
        insight.json()[0]["explanation"]
        == "Team separation has not passed professional-footage validation."
    )
