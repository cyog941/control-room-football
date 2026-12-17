import json
from pathlib import Path

from control_room_vision.validation import (
    ModelArtifact,
    ValidationRun,
    write_validation_run,
)


def test_validation_run_records_reproducibility_evidence(tmp_path: Path) -> None:
    run = ValidationRun(
        run_id="muvy-smoke-001",
        match_id="arsenal-liverpool-2004",
        source_path="data/raw/video/muvy/clip.mp4",
        source_sha256="a" * 64,
        models=(
            ModelArtifact(name="players", path="models/players.pt", sha256="b" * 64),
            ModelArtifact(name="pitch", path="models/pitch.pt", sha256="c" * 64),
        ),
        requested_device="auto",
        selected_device="mps",
        hardware="Apple M4, 16 GB",
        dependency_versions={"torch": "2.7.1", "ultralytics": "8.3.0"},
        frames_seen=10,
        frames_usable=8,
        elapsed_s=2.5,
        processing_fps=4.0,
        artifacts={"tracks": "artifacts/run/tracks.parquet"},
        status="completed",
    )
    path = tmp_path / "validation-run.json"

    write_validation_run(run, path)

    payload = json.loads(path.read_text())
    assert payload["mode"] == "historical_video_replay"
    assert payload["match_id"] == "arsenal-liverpool-2004"
    assert payload["selected_device"] == "mps"
    assert payload["models"][0]["sha256"] == "b" * 64
    assert payload["status"] == "completed"


def test_failed_validation_run_can_record_failure_without_metrics() -> None:
    run = ValidationRun(
        run_id="failed-run",
        source_path="data/raw/video/clip.mp4",
        source_sha256="d" * 64,
        requested_device="mps",
        selected_device="mps",
        hardware="Apple M4",
        status="failed",
        failure="model could not load",
    )

    assert run.frames_seen == 0
    assert run.failure == "model could not load"
