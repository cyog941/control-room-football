"""FastAPI surface for local historical-video validation artifacts."""

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import polars as pl
from control_room_vision.alerts import (
    AlertBudget,
    TacticalAlert,
    defensive_block_change_alert,
    key_player_involvement_shift_alert,
    neutralization_confirmation_alert,
    press_bypass_alert,
    progression_route_shift_alert,
    set_piece_pattern_shift_alert,
    sterile_control_alert,
    transition_exposure_alert,
)
from control_room_vision.alignment import ReplayAlignment
from control_room_vision.events import EventStream, NormalizedEvent
from control_room_vision.frontier import RouteProfile
from control_room_vision.hypotheses import (
    build_route_hypotheses,
    build_route_hypothesis,
    monitor_route_hypothesis,
)
from control_room_vision.live import ReplayEngine, build_live_state
from control_room_vision.persistence import read_track_frames
from control_room_vision.possessions import build_possessions
from control_room_vision.spatial_tactics import (
    AttackingDirection,
    SpatialTacticalState,
    derive_spatial_tactical_state,
    summarize_spatial_trend,
)
from control_room_vision.sustainable import (
    RouteLabel,
    build_sustainable_estimates,
)
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from control_room_api.coach import derive_coach_insight
from control_room_api.decisions import (
    AnalystDecision,
    DecisionRequest,
    DecisionStore,
)
from control_room_api.halftime import build_halftime_brief
from control_room_api.streaming import (
    StreamEnvelope,
    build_stream_frame_payload,
)


class RunStore:
    """Discover and safely read ignored local validation artifacts."""

    def __init__(self, artifacts_root: Path, repository_root: Path) -> None:
        self.artifacts_root = artifacts_root.resolve()
        self.repository_root = repository_root.resolve()

    def _manifests(self) -> dict[str, tuple[Path, dict[str, Any]]]:
        manifests: dict[str, tuple[Path, dict[str, Any]]] = {}
        if not self.artifacts_root.exists():
            return manifests
        for path in self.artifacts_root.rglob("validation-run.json"):
            payload: dict[str, Any] = json.loads(path.read_text())
            run_id = payload.get("run_id")
            if isinstance(run_id, str) and run_id and run_id not in manifests:
                manifests[run_id] = (path, payload)
        return manifests

    def _intelligence_manifests(
        self,
    ) -> dict[str, tuple[Path, dict[str, Any]]]:
        manifests: dict[str, tuple[Path, dict[str, Any]]] = {}
        if not self.artifacts_root.exists():
            return manifests
        for path in self.artifacts_root.rglob("intelligence-run.json"):
            payload: dict[str, Any] = json.loads(path.read_text())
            run_id = payload.get("run_id")
            if isinstance(run_id, str) and run_id and run_id not in manifests:
                manifests[run_id] = (path, payload)
        return manifests

    def run(self, run_id: str) -> tuple[Path, dict[str, Any]]:
        try:
            return self._manifests()[run_id]
        except KeyError as error:
            raise HTTPException(status_code=404, detail="validation run not found") from error

    def intelligence_run(self, run_id: str) -> tuple[Path, dict[str, Any]]:
        try:
            return self._intelligence_manifests()[run_id]
        except KeyError as error:
            raise HTTPException(
                status_code=404,
                detail="intelligence run not found",
            ) from error

    def repository_path(self, relative: object) -> Path:
        if not isinstance(relative, str) or not relative:
            raise HTTPException(status_code=404, detail="artifact path is missing")
        path = (self.repository_root / relative).resolve()
        if not path.is_relative_to(self.repository_root):
            raise HTTPException(status_code=404, detail="artifact path is outside repository")
        if not path.exists():
            raise HTTPException(status_code=404, detail="artifact file not found")
        return path

    def artifact_validation(
        self,
        payload: dict[str, Any],
        artifact_name: str,
    ) -> str:
        """Read passed/failed only from an attached benchmark artifact."""

        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, dict):
            return "unvalidated"
        relative = cast(dict[str, object], artifacts).get(artifact_name)
        if not isinstance(relative, str):
            return "unvalidated"
        try:
            raw_benchmark: object = json.loads(self.repository_path(relative).read_text())
        except (HTTPException, json.JSONDecodeError, OSError):
            return "unvalidated"
        if not isinstance(raw_benchmark, dict):
            return "unvalidated"
        benchmark = cast(dict[str, object], raw_benchmark)
        status = benchmark.get("status")
        if status == "passed" or status == "failed":
            return str(status)
        return "unvalidated"

    def mapping_validation(self, payload: dict[str, Any]) -> str:
        """Return the professional pitch-localization benchmark state."""

        return self.artifact_validation(payload, "pitch_localization")

    def team_validation(self, payload: dict[str, Any]) -> str:
        """Return the professional team-classification benchmark state."""

        return self.artifact_validation(payload, "team_classification")

    def spatial_validation(self, payload: dict[str, Any]) -> str:
        """Return the model-versus-reference spatial benchmark state."""

        return self.artifact_validation(payload, "spatial_model_evaluation")

    def enriched(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Attach the current professional mapping-validation state."""

        return {
            **payload,
            "mapping_validation": self.mapping_validation(payload),
            "team_validation": self.team_validation(payload),
            "spatial_validation": self.spatial_validation(payload),
        }

    def summaries(self) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for _, payload in self._manifests().values():
            summary = {
                key: payload.get(key)
                for key in (
                    "run_id",
                    "match_id",
                    "status",
                    "selected_device",
                    "created_at",
                    "frames_seen",
                    "frames_usable",
                )
            }
            summary["mapping_validation"] = self.mapping_validation(payload)
            summary["team_validation"] = self.team_validation(payload)
            summary["spatial_validation"] = self.spatial_validation(payload)
            summaries.append(summary)
        return sorted(summaries, key=lambda item: str(item.get("created_at")), reverse=True)

    def intelligence_summaries(self) -> list[dict[str, Any]]:
        summaries = [
            {
                key: payload.get(key)
                for key in (
                    "run_id",
                    "mode",
                    "provider",
                    "match_id",
                    "match_date",
                    "focus_team",
                    "opponent",
                    "created_at",
                    "event_count",
                    "possession_count",
                    "model_version",
                    "match_ids",
                    "match_count",
                    "latest_source_match_date",
                    "contributing_teams",
                )
            }
            for _, payload in self._intelligence_manifests().values()
        ]
        return sorted(
            summaries,
            key=lambda item: str(item.get("created_at")),
            reverse=True,
        )

    def intelligence_frontier(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, dict):
            raise HTTPException(
                status_code=404,
                detail="intelligence artifacts are missing",
            )
        relative = cast(dict[str, object], artifacts).get("route_frontier")
        raw: object = json.loads(self.repository_path(relative).read_text())
        if not isinstance(raw, list):
            raise HTTPException(
                status_code=500,
                detail="route frontier must be an array",
            )
        rows: list[dict[str, Any]] = []
        for item in cast(list[object], raw):
            if not isinstance(item, dict):
                raise HTTPException(
                    status_code=500,
                    detail="route frontier row must be an object",
                )
            rows.append(cast(dict[str, Any], item))
        return rows

    def intelligence_events(
        self,
        payload: dict[str, Any],
    ) -> list[NormalizedEvent]:
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, dict):
            raise HTTPException(
                status_code=404,
                detail="intelligence artifacts are missing",
            )
        relative = cast(dict[str, object], artifacts).get("events")
        path = self.repository_path(relative)
        table = pl.read_parquet(path).sort("event_index")
        payloads: list[str] = table.get_column("payload_json").to_list()
        return [NormalizedEvent.model_validate_json(payload) for payload in payloads]

    def current_model_report(self) -> dict[str, Any]:
        """Return the newest persisted model-selection report."""

        reports: list[dict[str, Any]] = []
        if self.artifacts_root.exists():
            for path in self.artifacts_root.rglob("model-report.json"):
                payload: object = json.loads(path.read_text())
                if isinstance(payload, dict):
                    reports.append(cast(dict[str, Any], payload))
        if not reports:
            raise HTTPException(
                status_code=404,
                detail="model report not found",
            )
        return max(
            reports,
            key=lambda item: str(item.get("created_at", "")),
        )

    def replay_alignment(
        self,
        *,
        video_run_id: str,
        replay_run_id: str,
    ) -> dict[str, Any]:
        """Publish synchronization only for a validated same-match fit."""

        _, video_payload = self.run(video_run_id)
        _, replay_payload = self.intelligence_run(replay_run_id)
        video_match_id = video_payload.get("match_id")
        event_match_id = replay_payload.get("match_id")
        unavailable = {
            "schema_version": "1.0",
            "status": "unavailable",
            "synchronized": False,
            "video_run_id": video_run_id,
            "replay_run_id": replay_run_id,
        }
        if not isinstance(video_match_id, str) or not video_match_id:
            return {
                **unavailable,
                "reason": "The video source has no verified match identity.",
            }
        if not isinstance(event_match_id, str) or not event_match_id:
            return {
                **unavailable,
                "reason": "The event replay has no verified match identity.",
            }
        if video_match_id != event_match_id:
            return {
                **unavailable,
                "reason": "The video and event evidence identify different matches.",
            }

        invalid_candidate = False
        for path in self.artifacts_root.rglob("replay-alignment.json"):
            try:
                raw: object = json.loads(path.read_text())
                if not isinstance(raw, dict):
                    continue
                candidate = cast(dict[str, object], raw)
                if (
                    candidate.get("video_run_id") != video_run_id
                    or candidate.get("replay_run_id") != replay_run_id
                ):
                    continue
                alignment = ReplayAlignment.model_validate(candidate)
            except (json.JSONDecodeError, OSError, ValidationError):
                invalid_candidate = True
                continue
            if (
                alignment.video_match_id != video_match_id
                or alignment.event_match_id != event_match_id
            ):
                invalid_candidate = True
                continue
            return {
                **alignment.model_dump(mode="json"),
                "synchronized": True,
            }
        reason = (
            "The available alignment artifact did not pass validation."
            if invalid_candidate
            else "No validated time alignment exists for these evidence sources."
        )
        return {
            **unavailable,
            "reason": reason,
        }


def create_app(
    artifacts_root: Path,
    repository_root: Path,
    web_root: Path | None = None,
) -> FastAPI:
    """Create the local replay API with explicit storage roots."""

    store = RunStore(artifacts_root, repository_root)
    decision_store = DecisionStore(artifacts_root / "decisions")
    application = FastAPI(title="Control Room Analyst Replay", version="0.1.0")

    @application.get("/api/health")
    def get_health() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {
            "status": "ready",
            "service": "control-room-api",
            "schema_version": "1.0",
        }

    @application.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:  # pyright: ignore[reportUnusedFunction]
        return store.summaries()

    @application.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
        _, payload = store.run(run_id)
        return store.enriched(payload)

    @application.get("/api/runs/{run_id}/frames")
    def get_frames(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
    ) -> list[dict[str, Any]]:
        _, payload = store.run(run_id)
        artifacts = payload.get("artifacts", {})
        if not isinstance(artifacts, dict):
            raise HTTPException(status_code=404, detail="run artifacts are missing")
        artifact_map = cast(dict[str, object], artifacts)
        path = store.repository_path(artifact_map.get("tracks"))
        return [frame.model_dump(mode="json") for frame in read_track_frames(path)]

    @application.get("/api/runs/{run_id}/control")
    def get_control(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
    ) -> list[dict[str, Any]]:
        _, payload = store.run(run_id)
        artifacts = payload.get("artifacts", {})
        if not isinstance(artifacts, dict):
            raise HTTPException(status_code=404, detail="run artifacts are missing")
        artifact_map = cast(dict[str, object], artifacts)
        control_path = artifact_map.get("pitch_control")
        if not isinstance(control_path, str):
            return []
        path = store.repository_path(control_path)
        rows: list[dict[str, Any]] = pl.read_parquet(path).to_dicts()
        return rows

    @application.get("/api/runs/{run_id}/coach-insights")
    def get_coach_insights(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        our_team_id: Annotated[int, Query(ge=0, le=1)],
    ) -> list[dict[str, Any]]:
        _, payload = store.run(run_id)
        artifacts = payload.get("artifacts", {})
        if not isinstance(artifacts, dict):
            raise HTTPException(status_code=404, detail="run artifacts are missing")
        artifact_map = cast(dict[str, object], artifacts)
        tracks_path = store.repository_path(artifact_map.get("tracks"))
        frames = read_track_frames(tracks_path)

        control_by_frame: dict[int, dict[str, Any]] = {}
        control_relative = artifact_map.get("pitch_control")
        if isinstance(control_relative, str):
            control_path = store.repository_path(control_relative)
            control_rows: list[dict[str, Any]] = pl.read_parquet(control_path).to_dicts()
            for row in control_rows:
                frame_index = row.get("frame_index")
                if isinstance(frame_index, int):
                    control_by_frame[frame_index] = row

        selected_team = cast(Literal[0, 1], our_team_id)
        mapping_validated = store.mapping_validation(payload) == "passed"
        team_validated = store.team_validation(payload) == "passed"
        return [
            derive_coach_insight(
                frame,
                control_by_frame.get(frame.frame_index),
                our_team_id=selected_team,
                mapping_validated=mapping_validated,
                team_validated=team_validated,
            ).model_dump(mode="json")
            for frame in frames
        ]

    @application.get("/api/runs/{run_id}/spatial-trend")
    def get_spatial_trend(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        our_team_id: Annotated[int, Query(ge=0, le=1)],
        attacking_direction: Annotated[int, Query(ge=-1, le=1)],
    ) -> dict[str, Any]:
        _, payload = store.run(run_id)
        if attacking_direction not in {-1, 1}:
            raise HTTPException(
                status_code=422,
                detail="attacking_direction must be -1 or 1",
            )
        limitations = (
            "Requires professionally validated pitch mapping and team "
            "separation. Visible-player spatial proxy only; it is not xG "
            "and cannot recover off-camera structure."
        )
        if store.mapping_validation(payload) != "passed":
            return {
                "status": "unavailable",
                "source": "model_derived_tracking",
                "reason": "pitch_mapping_not_validated",
                "valid_state_count": 0,
                "required_state_count": 25,
                "trend": None,
                "limitations": limitations,
            }
        if store.team_validation(payload) != "passed":
            return {
                "status": "unavailable",
                "source": "model_derived_tracking",
                "reason": "team_separation_not_validated",
                "valid_state_count": 0,
                "required_state_count": 25,
                "trend": None,
                "limitations": limitations,
            }
        if store.spatial_validation(payload) != "passed":
            return {
                "status": "unavailable",
                "source": "model_derived_tracking",
                "reason": "spatial_model_not_validated",
                "valid_state_count": 0,
                "required_state_count": 25,
                "trend": None,
                "limitations": limitations,
            }
        artifacts = payload.get("artifacts", {})
        if not isinstance(artifacts, dict):
            raise HTTPException(status_code=404, detail="run artifacts are missing")
        artifact_map = cast(dict[str, object], artifacts)
        frames = read_track_frames(
            store.repository_path(artifact_map.get("tracks"))
        )
        selected_team = cast(Literal[0, 1], our_team_id)
        selected_direction = cast(
            AttackingDirection,
            attacking_direction,
        )
        directions: dict[int, AttackingDirection] = {
            selected_team: selected_direction,
            1 - selected_team: -selected_direction,
        }
        states: list[SpatialTacticalState] = []
        previous = None
        for frame in frames:
            state = derive_spatial_tactical_state(
                frame,
                previous,
                attacking_directions=directions,
            )
            if state is not None:
                states.append(state)
            previous = frame
        valid_state_count = sum(
            state.possession_team_id == selected_team for state in states
        )
        trend = summarize_spatial_trend(
            states,
            team_id=selected_team,
        )
        if trend is None:
            return {
                "status": "unavailable",
                "source": "model_derived_tracking",
                "reason": "insufficient_ball_linked_possession_states",
                "valid_state_count": valid_state_count,
                "required_state_count": 25,
                "trend": None,
                "limitations": limitations,
            }
        return {
            "status": "available",
            "source": "model_derived_tracking",
            "reason": None,
            "valid_state_count": valid_state_count,
            "required_state_count": 25,
            "trend": trend.model_dump(mode="json"),
            "limitations": limitations,
        }

    @application.get("/api/runs/{run_id}/source")
    def get_source(run_id: str) -> FileResponse:  # pyright: ignore[reportUnusedFunction]
        _, payload = store.run(run_id)
        return FileResponse(
            store.repository_path(payload.get("source_path")),
            media_type="video/mp4",
        )

    @application.get("/api/intelligence")
    def list_intelligence(  # pyright: ignore[reportUnusedFunction]
    ) -> list[dict[str, Any]]:
        return store.intelligence_summaries()

    @application.get("/api/intelligence/{run_id}")
    def get_intelligence(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
    ) -> dict[str, Any]:
        _, payload = store.intelligence_run(run_id)
        return payload

    @application.get("/api/intelligence/{run_id}/frontier")
    def get_intelligence_frontier(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
    ) -> list[dict[str, Any]]:
        _, payload = store.intelligence_run(run_id)
        return store.intelligence_frontier(payload)

    @application.get("/api/replays/{run_id}/alignment")
    def get_replay_alignment(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        video_run_id: Annotated[str, Query(min_length=1)],
    ) -> dict[str, Any]:
        return store.replay_alignment(
            video_run_id=video_run_id,
            replay_run_id=run_id,
        )

    @application.get("/api/intelligence/{run_id}/hypothesis")
    def get_intelligence_hypothesis(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        max_exposure: Annotated[float, Query(gt=0, le=1)] = 0.2,
        route: RouteLabel | None = None,
    ) -> dict[str, Any]:
        _, payload = store.intelligence_run(run_id)
        profiles = [
            RouteProfile.model_validate(row) for row in store.intelligence_frontier(payload)
        ]
        try:
            hypothesis = build_route_hypothesis(
                profiles,
                max_exposure=max_exposure,
                preferred_route=route,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return hypothesis.model_dump(mode="json")

    @application.get("/api/intelligence/{run_id}/hypotheses")
    def get_intelligence_hypotheses(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        max_exposure: Annotated[float, Query(gt=0, le=1)] = 0.2,
        limit: Annotated[int, Query(ge=1, le=5)] = 3,
    ) -> list[dict[str, Any]]:
        _, payload = store.intelligence_run(run_id)
        profiles = [
            RouteProfile.model_validate(row) for row in store.intelligence_frontier(payload)
        ]
        try:
            hypotheses = build_route_hypotheses(
                profiles,
                max_exposure=max_exposure,
                limit=limit,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return [hypothesis.model_dump(mode="json") for hypothesis in hypotheses]

    @application.get("/api/replays/{run_id}/events")
    def get_replay_events(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        after_sequence: Annotated[int, Query(ge=-1)] = -1,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> list[dict[str, Any]]:
        _, payload = store.intelligence_run(run_id)
        engine = ReplayEngine(
            run_id,
            store.intelligence_events(payload),
        )
        try:
            engine.seek(after_sequence + 1)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        envelopes: list[dict[str, Any]] = []
        for _ in range(limit):
            envelope = engine.step()
            if envelope is None:
                break
            envelopes.append(envelope.model_dump(mode="json"))
        return envelopes

    @application.get("/api/replays/{run_id}/snapshot")
    def get_replay_snapshot(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        sequence: Annotated[int, Query(ge=0)],
    ) -> dict[str, Any]:
        _, payload = store.intelligence_run(run_id)
        events = store.intelligence_events(payload)
        try:
            state = build_live_state(events, sequence=sequence)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return state.model_dump(mode="json")

    @application.get("/api/replays/{run_id}/hypothesis-status")
    def get_replay_hypothesis_status(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        profile_run_id: Annotated[str, Query(min_length=1)],
        sequence: Annotated[int, Query(ge=0)],
        max_exposure: Annotated[float, Query(gt=0, le=1)] = 0.2,
        route: RouteLabel | None = None,
    ) -> dict[str, Any]:
        _, replay_payload = store.intelligence_run(run_id)
        events = store.intelligence_events(replay_payload)
        try:
            state = build_live_state(events, sequence=sequence)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        _, profile_payload = store.intelligence_run(profile_run_id)
        profiles = [
            RouteProfile.model_validate(row) for row in store.intelligence_frontier(profile_payload)
        ]
        try:
            hypothesis = build_route_hypothesis(
                profiles,
                max_exposure=max_exposure,
                preferred_route=route,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        published = events[: sequence + 1]
        current_possession_id = published[-1].possession_id
        summaries = [
            possession
            for possession in build_possessions(
                EventStream(
                    match_id=published[0].match_id,
                    events=tuple(published),
                )
            )
            if possession.possession_id != current_possession_id
        ]
        assessment = monitor_route_hypothesis(
            hypothesis,
            build_sustainable_estimates(summaries),
        )
        return {
            "sequence": sequence,
            "timestamp_s": state.timestamp_s,
            "hypothesis": hypothesis.model_dump(mode="json"),
            "assessment": assessment.model_dump(mode="json"),
        }

    @application.get("/api/replays/{run_id}/alerts")
    def get_replay_alerts(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        profile_run_id: Annotated[str, Query(min_length=1)],
        sequence: Annotated[int, Query(ge=0)],
        max_exposure: Annotated[float, Query(gt=0, le=1)] = 0.2,
        route: RouteLabel | None = None,
    ) -> list[dict[str, Any]]:
        _, replay_payload = store.intelligence_run(run_id)
        events = store.intelligence_events(replay_payload)
        try:
            state = build_live_state(events, sequence=sequence)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        _, profile_payload = store.intelligence_run(profile_run_id)
        profiles = [
            RouteProfile.model_validate(row) for row in store.intelligence_frontier(profile_payload)
        ]
        try:
            hypothesis = build_route_hypothesis(
                profiles,
                max_exposure=max_exposure,
                preferred_route=route,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        published = events[: sequence + 1]
        current_possession_id = published[-1].possession_id
        summaries = [
            possession
            for possession in build_possessions(
                EventStream(
                    match_id=published[0].match_id,
                    events=tuple(published),
                )
            )
            if possession.possession_id != current_possession_id
        ]
        assessment = monitor_route_hypothesis(
            hypothesis,
            build_sustainable_estimates(summaries),
        )
        focus_team_name = replay_payload.get("focus_team")
        if not isinstance(focus_team_name, str) or not focus_team_name:
            raise HTTPException(
                status_code=422,
                detail="replay focus team is missing",
            )
        cutoff = max(0.0, state.timestamp_s - 600.0)
        focus_possession_ids = tuple(
            possession.possession_id
            for possession in summaries
            if possession.team_name == focus_team_name and possession.end_timestamp_s >= cutoff
        )
        candidates = [
            alert
            for alert in (
                transition_exposure_alert(
                    hypothesis,
                    assessment,
                    sequence=sequence,
                    timestamp_s=state.timestamp_s,
                ),
                sterile_control_alert(
                    state,
                    focus_team_name=focus_team_name,
                    supporting_possession_ids=focus_possession_ids,
                ),
                progression_route_shift_alert(
                    summaries,
                    focus_team_name=focus_team_name,
                    sequence=sequence,
                    timestamp_s=state.timestamp_s,
                ),
                press_bypass_alert(
                    summaries,
                    focus_team_name=focus_team_name,
                    sequence=sequence,
                    timestamp_s=state.timestamp_s,
                ),
                neutralization_confirmation_alert(
                    summaries,
                    focus_team_name=focus_team_name,
                    sequence=sequence,
                    timestamp_s=state.timestamp_s,
                ),
                key_player_involvement_shift_alert(
                    published,
                    focus_team_name=focus_team_name,
                    sequence=sequence,
                    timestamp_s=state.timestamp_s,
                ),
                defensive_block_change_alert(
                    published,
                    focus_team_name=focus_team_name,
                    sequence=sequence,
                    timestamp_s=state.timestamp_s,
                ),
                set_piece_pattern_shift_alert(
                    summaries,
                    focus_team_name=focus_team_name,
                    sequence=sequence,
                    timestamp_s=state.timestamp_s,
                ),
            )
            if alert is not None
        ]
        return [
            alert.model_dump(mode="json") for alert in AlertBudget(max_active=3).select(candidates)
        ]

    @application.websocket("/api/replays/{run_id}/stream")
    async def stream_replay(  # pyright: ignore[reportUnusedFunction]
        websocket: WebSocket,
        run_id: str,
        profile_run_id: str,
        after_sequence: int = -1,
        max_exposure: float = 0.2,
        route: RouteLabel | None = None,
        interval_ms: int = 100,
        heartbeat_ms: int = 10_000,
        stride: int = 1,
    ) -> None:
        if after_sequence < -1:
            await websocket.close(
                code=1008,
                reason="after_sequence must be at least -1",
            )
            return
        if not 0 < max_exposure <= 1:
            await websocket.close(
                code=1008,
                reason="max_exposure must be within (0, 1]",
            )
            return
        if not 0 <= interval_ms <= 5_000:
            await websocket.close(
                code=1008,
                reason="interval_ms must be within 0 and 5000",
            )
            return
        if not 1 <= heartbeat_ms <= 60_000:
            await websocket.close(
                code=1008,
                reason="heartbeat_ms must be within 1 and 60000",
            )
            return
        if not 1 <= stride <= 50:
            await websocket.close(code=1008, reason="stride must be within 1 and 50")
            return

        _, replay_payload = store.intelligence_run(run_id)
        _, profile_payload = store.intelligence_run(profile_run_id)
        events = store.intelligence_events(replay_payload)
        if after_sequence >= len(events):
            await websocket.close(
                code=1008,
                reason="after_sequence is outside the event stream",
            )
            return
        match_id = events[0].match_id
        final_timestamp_s = events[-1].timestamp_s
        focus_team_name = replay_payload.get("focus_team")
        if not isinstance(focus_team_name, str) or not focus_team_name:
            await websocket.close(
                code=1008,
                reason="replay focus team is missing",
            )
            return
        profiles = [
            RouteProfile.model_validate(row) for row in store.intelligence_frontier(profile_payload)
        ]
        try:
            hypothesis = build_route_hypothesis(
                profiles,
                max_exposure=max_exposure,
                preferred_route=route,
            )
        except ValueError as error:
            await websocket.close(code=1008, reason=str(error))
            return
        await websocket.accept()
        try:
            sequences = list(range(after_sequence + 1, len(events), stride))
            if sequences and sequences[-1] != len(events) - 1:
                sequences.append(len(events) - 1)
            for sequence in sequences:
                payload = build_stream_frame_payload(
                    events,
                    sequence=sequence,
                    hypothesis=hypothesis,
                    focus_team_name=focus_team_name,
                )
                envelope = StreamEnvelope.create(
                    kind="replay.frame",
                    match_id=match_id,
                    replay_id=run_id,
                    sequence=sequence,
                    timestamp_s=events[sequence].timestamp_s,
                    payload=payload,
                )
                await websocket.send_json(envelope.model_dump(mode="json"))
                await asyncio.sleep(interval_ms / 1_000)

            completed = StreamEnvelope.create(
                kind="replay.completed",
                match_id=match_id,
                replay_id=run_id,
                sequence=len(events),
                timestamp_s=final_timestamp_s,
                payload={"event_count": len(events)},
            )
            await websocket.send_json(completed.model_dump(mode="json"))

            heartbeat_sequence = len(events) + 1
            while True:
                await asyncio.sleep(heartbeat_ms / 1_000)
                heartbeat = StreamEnvelope.create(
                    kind="replay.heartbeat",
                    match_id=match_id,
                    replay_id=run_id,
                    sequence=heartbeat_sequence,
                    timestamp_s=final_timestamp_s,
                    payload={"after_sequence": len(events) - 1},
                )
                await websocket.send_json(heartbeat.model_dump(mode="json"))
                heartbeat_sequence += 1
        except WebSocketDisconnect:
            return

    @application.patch("/api/replays/{run_id}/alerts/{alert_id}")
    def update_alert_decision(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
        alert_id: str,
        request: DecisionRequest,
    ) -> dict[str, Any]:
        alerts = get_replay_alerts(
            run_id,
            request.profile_run_id,
            request.sequence,
            request.max_exposure,
            request.route,
        )
        if not any(alert["alert_id"] == alert_id for alert in alerts):
            raise HTTPException(
                status_code=404,
                detail="alert is not active at the requested replay sequence",
            )
        decision = AnalystDecision.from_request(
            run_id,
            alert_id,
            request,
            TacticalAlert.model_validate(
                next(alert for alert in alerts if alert["alert_id"] == alert_id)
            ),
        )
        return decision_store.save(decision).model_dump(mode="json")

    @application.get("/api/replays/{run_id}/decisions")
    def get_alert_decisions(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
    ) -> list[dict[str, Any]]:
        return [decision.model_dump(mode="json") for decision in decision_store.for_replay(run_id)]

    @application.get("/api/replays/{run_id}/halftime")
    def get_halftime_brief(  # pyright: ignore[reportUnusedFunction]
        run_id: str,
    ) -> dict[str, Any]:
        return build_halftime_brief(
            run_id,
            decision_store.for_replay(run_id),
        ).model_dump(mode="json")

    @application.get("/api/models/current")
    def get_current_model(  # pyright: ignore[reportUnusedFunction]
    ) -> dict[str, Any]:
        return store.current_model_report()

    static_root = web_root or repository_root / "apps" / "web"
    if static_root.exists():
        application.mount("/", StaticFiles(directory=static_root, html=True), name="web")
    return application


_REPOSITORY_ROOT = Path(os.environ.get("CONTROL_ROOM_REPOSITORY_ROOT", Path.cwd()))
_ARTIFACTS_ROOT = Path(
    os.environ.get("CONTROL_ROOM_ARTIFACTS_ROOT", _REPOSITORY_ROOT / "artifacts")
)
app = create_app(_ARTIFACTS_ROOT, _REPOSITORY_ROOT)
