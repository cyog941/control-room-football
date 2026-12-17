"""Provenance and integrity contracts for local validation assets."""

import hashlib
import json
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator


class AssetKind(StrEnum):
    """External asset categories used by the validation pipeline."""

    FOOTAGE = "footage"
    MODEL = "model"
    ANNOTATIONS = "annotations"


class UseScope(StrEnum):
    """Permitted use recorded for an asset."""

    PUBLIC_ATTRIBUTED = "public_attributed"
    RESEARCH_ONLY = "research_only"
    PRIVATE_VALIDATION = "private_validation"


def _validate_relative_path(value: str, *, field_name: str) -> str:
    if not value or "\\" in value:
        raise ValueError(f"{field_name} must be a non-empty POSIX relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field_name} must stay below its declared root")
    return value


class AssetRecord(BaseModel):
    """One immutable external asset with licensing and integrity metadata."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    kind: AssetKind
    source_url: HttpUrl
    download_url: HttpUrl
    archive_member: str | None = None
    licence: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    local_path: str
    use_scope: UseScope

    @field_validator("local_path")
    @classmethod
    def validate_local_path(cls, value: str) -> str:
        return _validate_relative_path(value, field_name="local_path")

    @field_validator("archive_member")
    @classmethod
    def validate_archive_member(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_relative_path(value, field_name="archive_member")


class AssetManifest(BaseModel):
    """Versioned collection of assets required by a validation run."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    assets: tuple[AssetRecord, ...]

    @model_validator(mode="after")
    def reject_duplicate_names(self) -> Self:
        names = [asset.name for asset in self.assets]
        if len(names) != len(set(names)):
            raise ValueError("asset names must be unique")
        return self


def load_asset_manifest(path: Path) -> AssetManifest:
    """Load and validate a JSON asset manifest."""

    return AssetManifest.model_validate(json.loads(path.read_text()))


def resolve_local_asset_path(repository_root: Path, asset: AssetRecord) -> Path:
    """Resolve an asset path and prove it remains under the repository root."""

    root = repository_root.resolve()
    candidate = (root / asset.local_path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"asset path escapes repository root: {asset.local_path}")
    return candidate


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest for a local file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def assert_checksum(path: Path, expected_sha256: str) -> None:
    """Raise when a local asset does not match its recorded digest."""

    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"checksum mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
