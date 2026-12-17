import hashlib
import json
from pathlib import Path

import pytest
from control_room_vision.assets import (
    AssetManifest,
    AssetRecord,
    assert_checksum,
    load_asset_manifest,
    resolve_local_asset_path,
)
from pydantic import ValidationError


def test_manifest_round_trip_preserves_provenance(tmp_path: Path) -> None:
    manifest_path = tmp_path / "assets.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "assets": [
                    {
                        "name": "muvy-validation-clip",
                        "kind": "footage",
                        "source_url": "https://zenodo.org/records/13883315",
                        "download_url": (
                            "https://zenodo.org/records/13883315/files/MUVY_v01.zip"
                        ),
                        "archive_member": (
                            "MUVY_v01/sport_events/soccer/soccer_event_08/"
                            "cam_01_S08/vid_nSlzNETOri0.mp4"
                        ),
                        "licence": "CC-BY-4.0",
                        "attribution": "Pessoa et al., MUVY, Zenodo (2024)",
                        "sha256": "a" * 64,
                        "local_path": "data/raw/video/muvy/validation.mp4",
                        "use_scope": "public_attributed",
                    }
                ],
            }
        )
    )

    manifest = load_asset_manifest(manifest_path)

    assert manifest.schema_version == "1.0"
    assert manifest.assets[0].archive_member is not None
    assert manifest.assets[0].use_scope == "public_attributed"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", "not-a-checksum"),
        ("local_path", "../outside.mp4"),
        ("archive_member", "/absolute/member.mp4"),
        ("attribution", ""),
    ],
)
def test_asset_record_rejects_unsafe_or_incomplete_provenance(
    field: str,
    value: str,
) -> None:
    values = {
        "name": "clip",
        "kind": "footage",
        "source_url": "https://example.test/record",
        "download_url": "https://example.test/archive.zip",
        "archive_member": "soccer/clip.mp4",
        "licence": "CC-BY-4.0",
        "attribution": "Dataset authors",
        "sha256": "b" * 64,
        "local_path": "data/raw/video/clip.mp4",
        "use_scope": "public_attributed",
    }
    values[field] = value

    with pytest.raises(ValidationError):
        AssetRecord.model_validate(values)


def test_local_asset_path_must_stay_below_repository_root(tmp_path: Path) -> None:
    asset = AssetRecord(
        name="weights",
        kind="model",
        source_url="https://example.test/model",
        download_url="https://example.test/model.pt",
        licence="research-only",
        attribution="Model authors",
        sha256="c" * 64,
        local_path="models/player.pt",
        use_scope="research_only",
    )

    assert resolve_local_asset_path(tmp_path, asset) == tmp_path / "models/player.pt"


def test_checksum_verification_detects_modified_asset(tmp_path: Path) -> None:
    path = tmp_path / "clip.bin"
    path.write_bytes(b"original")
    checksum = hashlib.sha256(b"original").hexdigest()

    assert_checksum(path, checksum)
    path.write_bytes(b"modified")

    with pytest.raises(ValueError, match="checksum mismatch"):
        assert_checksum(path, checksum)


def test_manifest_rejects_duplicate_asset_names() -> None:
    item = {
        "name": "duplicate",
        "kind": "model",
        "source_url": "https://example.test/model",
        "download_url": "https://example.test/model.pt",
        "licence": "research-only",
        "attribution": "Model authors",
        "sha256": "d" * 64,
        "local_path": "models/model.pt",
        "use_scope": "research_only",
    }

    with pytest.raises(ValidationError, match="asset names must be unique"):
        AssetManifest.model_validate({"assets": [item, item]})
