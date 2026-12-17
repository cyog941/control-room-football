#!/usr/bin/env python3
"""Selectively download one official SoccerNet Game State validation sequence."""

import argparse
import json
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.soccernet_assets import sequence_member_names  # noqa: E402
from download_validation_assets import (  # noqa: E402
    RemoteZipMember,
    extract_remote_zip_member,
    list_remote_zip_members,
)

ARCHIVE_URL = "https://exrcsdrive.kaust.edu.sa/public.php/webdav/valid.zip"
ARCHIVE_ROOT = "https://exrcsdrive.kaust.edu.sa/public.php/webdav/"
PUBLIC_SHARE_USER = "iOJmJH6rYnx7mOS"
PUBLIC_DATASET_PASSWORD = "SoccerNet"
DATASET_PAGE = "https://github.com/SoccerNet/sn-gamestate"


def _install_public_archive_auth() -> None:
    password_manager = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    password_manager.add_password(
        None,
        ARCHIVE_ROOT,
        PUBLIC_SHARE_USER,
        PUBLIC_DATASET_PASSWORD,
    )
    urllib.request.install_opener(
        urllib.request.build_opener(
            urllib.request.HTTPBasicAuthHandler(password_manager)
        )
    )


def _destination_for_member(sequence_root: Path, member_name: str) -> Path:
    relative = Path(member_name).relative_to(sequence_root.name)
    if relative.name == "Labels-GameState.json":
        return sequence_root / relative.name
    return sequence_root / relative


def _extract_selected_members(
    sequence_root: Path,
    members: list[RemoteZipMember],
    *,
    workers: int,
) -> None:
    pending = [
        member
        for member in members
        if not _destination_for_member(sequence_root, member.name).exists()
    ]
    if not pending:
        print("all selected SoccerNet members already exist")
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                extract_remote_zip_member,
                ARCHIVE_URL,
                member,
                _destination_for_member(sequence_root, member.name),
            ): member.name
            for member in pending
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            future.result()
            if completed == len(pending) or completed % 25 == 0:
                print(f"downloaded {completed}/{len(pending)} selected files")


def _compile_video(
    frames_root: Path,
    output: Path,
    *,
    start_frame: int,
    frame_count: int,
    frame_rate: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(frame_rate),
            "-start_number",
            str(start_frame),
            "-i",
            str(frames_root / "%06d.jpg"),
            "-frames:v",
            str(frame_count),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default="SNGS-033")
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--frame-count", type=int, default=750)
    parser.add_argument("--frame-rate", type=int, default=25)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    if arguments.workers <= 0:
        parser.error("--workers must be positive")
    if arguments.frame_rate <= 0:
        parser.error("--frame-rate must be positive")

    requested_names = sequence_member_names(
        arguments.sequence,
        start_frame=arguments.start_frame,
        frame_count=arguments.frame_count,
    )
    _install_public_archive_auth()
    available = {
        member.name: member
        for member in list_remote_zip_members(ARCHIVE_URL)
    }
    missing = [name for name in requested_names if name not in available]
    if missing:
        parser.error(f"archive members are missing: {', '.join(missing[:3])}")

    sequence_root = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "soccernet"
        / "gamestate-2024"
        / arguments.sequence
    )
    _extract_selected_members(
        sequence_root,
        [available[name] for name in requested_names],
        workers=arguments.workers,
    )
    video_path = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "video"
        / "soccernet"
        / f"{arguments.sequence}.mp4"
    )
    _compile_video(
        sequence_root / "img1",
        video_path,
        start_frame=arguments.start_frame,
        frame_count=arguments.frame_count,
        frame_rate=arguments.frame_rate,
    )
    provenance = {
        "schema_version": "1.0",
        "dataset": "SoccerNet Game State",
        "dataset_version": "1.3",
        "sequence": arguments.sequence,
        "source_url": DATASET_PAGE,
        "download_url": ARCHIVE_URL,
        "split": "valid",
        "start_frame": arguments.start_frame,
        "frame_count": arguments.frame_count,
        "frame_rate": arguments.frame_rate,
        "licence": "SoccerNet research dataset terms",
        "use_scope": "research_only",
        "video_path": str(video_path.relative_to(REPOSITORY_ROOT)),
        "video_sha256": sha256_file(video_path),
        "labels_path": str(
            (sequence_root / "Labels-GameState.json").relative_to(REPOSITORY_ROOT)
        ),
    }
    provenance_path = sequence_root / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print(f"verified professional clip: {video_path.relative_to(REPOSITORY_ROOT)}")
    print(f"recorded provenance: {provenance_path.relative_to(REPOSITORY_ROOT)}")


if __name__ == "__main__":
    main()
