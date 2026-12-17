"""Machine-readable evidence for real-video validation runs."""

import json
import platform
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ValidationModel(BaseModel):
    """Immutable base for validation evidence."""

    model_config = ConfigDict(frozen=True)


class ModelArtifact(ValidationModel):
    """One external model used by a validation run."""

    name: str = Field(min_length=1)
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ValidationRun(ValidationModel):
    """Reproducibility and outcome record for one historical replay."""

    schema_version: Literal["1.1"] = "1.1"
    mode: Literal["historical_video_replay"] = "historical_video_replay"
    run_id: str = Field(min_length=1)
    match_id: str | None = Field(default=None, min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_path: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    models: tuple[ModelArtifact, ...] = ()
    requested_device: str = Field(min_length=1)
    selected_device: Literal["mps", "cuda", "cpu"]
    hardware: str = Field(min_length=1)
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    frames_seen: int = Field(default=0, ge=0)
    frames_usable: int = Field(default=0, ge=0)
    elapsed_s: float | None = Field(default=None, ge=0)
    processing_fps: float | None = Field(default=None, ge=0)
    artifacts: dict[str, str] = Field(default_factory=dict)
    status: Literal["completed", "failed"]
    failure: str | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.frames_usable > self.frames_seen:
            raise ValueError("frames_usable cannot exceed frames_seen")
        if self.status == "failed" and not self.failure:
            raise ValueError("failed runs must record a failure")
        if self.status == "completed" and self.failure is not None:
            raise ValueError("completed runs cannot record a failure")
        return self


def dependency_versions(
    packages: tuple[str, ...] = ("torch", "ultralytics", "supervision", "opencv-python-headless"),
) -> dict[str, str]:
    """Return installed versions without importing large dependencies."""

    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def hardware_summary() -> str:
    """Return stable, non-sensitive hardware context for benchmark evidence."""

    return f"{platform.system()} {platform.release()}, {platform.machine()}"


def write_validation_run(run: ValidationRun, path: Path) -> None:
    """Persist one validation record as deterministic JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(run.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    )
