#!/usr/bin/env python3
"""Download validation assets without checking footage or weights into Git."""

import argparse
import binascii
import shutil
import struct
import sys
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import (  # noqa: E402
    AssetRecord,
    assert_checksum,
    load_asset_manifest,
    resolve_local_asset_path,
)

_CENTRAL_HEADER = struct.Struct("<4s6H3L5H2L")
_LOCAL_HEADER = struct.Struct("<4s5H3L2H")
_ZIP64_END = struct.Struct("<4sQ2H2L4Q")
_ZIP64_LOCATOR = struct.Struct("<4sLQL")


@dataclass(frozen=True)
class RemoteZipMember:
    name: str
    compression: int
    crc32: int
    compressed_size: int
    uncompressed_size: int
    local_header_offset: int


def _range_request(url: str, start: int, end: int) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
        if response.status != 206:
            raise RuntimeError(f"server ignored byte range for {url}")
    expected = end - start + 1
    if len(payload) != expected:
        raise RuntimeError(f"short byte range: expected {expected}, received {len(payload)}")
    return payload


def _content_length(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=120) as response:
        value = response.headers.get("Content-Length")
    if value is None:
        raise RuntimeError(f"missing Content-Length for {url}")
    return int(value)


def _zip64_values(extra: bytes) -> list[int]:
    offset = 0
    while offset + 4 <= len(extra):
        identifier, size = struct.unpack_from("<HH", extra, offset)
        payload = extra[offset + 4 : offset + 4 + size]
        if identifier == 0x0001:
            return [
                struct.unpack_from("<Q", payload, item_offset)[0]
                for item_offset in range(0, len(payload), 8)
                if item_offset + 8 <= len(payload)
            ]
        offset += 4 + size
    return []


def list_remote_zip_members(url: str) -> list[RemoteZipMember]:
    """Read only the ZIP central directory through HTTP byte ranges."""

    size = _content_length(url)
    tail_start = max(0, size - 65_557)
    tail = _range_request(url, tail_start, size - 1)
    locator_position = tail.rfind(b"PK\x06\x07")
    if locator_position < 0:
        raise RuntimeError("ZIP64 locator not found")
    _, _, zip64_end_offset, _ = _ZIP64_LOCATOR.unpack_from(tail, locator_position)
    zip64_end = _range_request(
        url,
        zip64_end_offset,
        zip64_end_offset + _ZIP64_END.size - 1,
    )
    (
        signature,
        _record_size,
        _made_by,
        _needed,
        _disk,
        _directory_disk,
        _disk_entries,
        _total_entries,
        central_size,
        central_offset,
    ) = _ZIP64_END.unpack(zip64_end)
    if signature != b"PK\x06\x06":
        raise RuntimeError("invalid ZIP64 end record")
    directory = _range_request(
        url,
        central_offset,
        central_offset + central_size - 1,
    )

    members: list[RemoteZipMember] = []
    position = 0
    while position + _CENTRAL_HEADER.size <= len(directory):
        fields = _CENTRAL_HEADER.unpack_from(directory, position)
        if fields[0] != b"PK\x01\x02":
            raise RuntimeError("invalid central-directory entry")
        name_length, extra_length, comment_length = fields[10:13]
        name_start = position + _CENTRAL_HEADER.size
        name_end = name_start + name_length
        extra_end = name_end + extra_length
        name = directory[name_start:name_end].decode("utf-8")
        extra = directory[name_end:extra_end]
        uncompressed_size, compressed_size, local_offset = fields[9], fields[8], fields[16]
        zip64 = iter(_zip64_values(extra))
        if uncompressed_size == 0xFFFFFFFF:
            uncompressed_size = next(zip64)
        if compressed_size == 0xFFFFFFFF:
            compressed_size = next(zip64)
        if local_offset == 0xFFFFFFFF:
            local_offset = next(zip64)
        members.append(
            RemoteZipMember(
                name=name,
                compression=fields[4],
                crc32=fields[7],
                compressed_size=compressed_size,
                uncompressed_size=uncompressed_size,
                local_header_offset=local_offset,
            )
        )
        position = extra_end + comment_length
    return members


def extract_remote_zip_member(
    url: str,
    member: RemoteZipMember,
    destination: Path,
) -> None:
    header = _range_request(
        url,
        member.local_header_offset,
        member.local_header_offset + _LOCAL_HEADER.size - 1,
    )
    fields = _LOCAL_HEADER.unpack(header)
    if fields[0] != b"PK\x03\x04":
        raise RuntimeError(f"invalid local header for {member.name}")
    name_length, extra_length = fields[-2:]
    data_offset = member.local_header_offset + _LOCAL_HEADER.size + name_length + extra_length
    compressed = _range_request(
        url,
        data_offset,
        data_offset + member.compressed_size - 1,
    )
    if member.compression == 0:
        payload = compressed
    elif member.compression == 8:
        payload = zlib.decompress(compressed, -15)
    else:
        raise RuntimeError(f"unsupported ZIP compression method: {member.compression}")
    if len(payload) != member.uncompressed_size:
        raise RuntimeError(f"uncompressed size mismatch for {member.name}")
    if binascii.crc32(payload) & 0xFFFFFFFF != member.crc32:
        raise RuntimeError(f"CRC mismatch for {member.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(destination)


def _download_direct(asset: AssetRecord, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(str(asset.download_url))
    with (
        urllib.request.urlopen(request, timeout=120) as response,
        temporary.open("wb") as output,
    ):
        shutil.copyfileobj(response, output)
    temporary.replace(destination)


def download_asset(repository_root: Path, asset: AssetRecord) -> Path:
    """Download one direct asset or one selected remote ZIP member."""

    destination = resolve_local_asset_path(repository_root, asset)
    if destination.exists():
        assert_checksum(destination, asset.sha256)
        return destination
    if asset.archive_member is None:
        _download_direct(asset, destination)
    else:
        members = {
            member.name: member
            for member in list_remote_zip_members(str(asset.download_url))
        }
        try:
            member = members[asset.archive_member]
        except KeyError as error:
            raise RuntimeError(f"archive member not found: {asset.archive_member}") from error
        extract_remote_zip_member(str(asset.download_url), member, destination)
    assert_checksum(destination, asset.sha256)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPOSITORY_ROOT / "config/assets/real-video-validation.example.json",
    )
    parser.add_argument("--asset", action="append", default=[])
    arguments = parser.parse_args()
    manifest = load_asset_manifest(arguments.manifest)
    selected = set(arguments.asset)
    assets = [asset for asset in manifest.assets if not selected or asset.name in selected]
    unknown = selected - {asset.name for asset in assets}
    if unknown:
        parser.error(f"unknown assets: {', '.join(sorted(unknown))}")
    for asset in assets:
        path = download_asset(REPOSITORY_ROOT, asset)
        print(f"verified {asset.name}: {path.relative_to(REPOSITORY_ROOT)}")


if __name__ == "__main__":
    main()
