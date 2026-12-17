import json
import subprocess
import sys
from pathlib import Path

from control_room_vision.assets import sha256_file
from control_room_vision.contracts import (
    BoundingBox,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
)
from control_room_vision.persistence import (
    read_track_frames,
    write_track_frames,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def settings_payload() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "experiment_id": "ball-occlusion-v1-two-frame-causal",
        "allocation": {
            "development_sequences": ["evaluation"],
            "qualification_sequence": "SNGS-097",
            "test_sequence": "SNGS-098",
        },
        "config": {
            "maximum_age_frames": 2,
            "maximum_speed_mps": 45.0,
            "reliability_decay": 0.65,
            "maximum_homography_age_frames": 4,
        },
        "gate": {},
    }


def player(
    track_id: int,
    *,
    team_id: int,
    pitch_x: float,
    pitch_y: float,
) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        object_class=ObjectClass.PLAYER,
        team_id=team_id,
        confidence=1,
        image_x=pitch_x * 10,
        image_y=pitch_y * 10,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
    )


def ball(frame_index: int) -> TrackedObject:
    pitch_x = 50 + frame_index
    return TrackedObject(
        track_id=99,
        object_class=ObjectClass.BALL,
        confidence=1,
        image_box=BoundingBox(
            x_min=pitch_x * 10 - 2,
            y_min=336,
            x_max=pitch_x * 10 + 2,
            y_max=340,
        ),
        image_x=pitch_x * 10,
        image_y=340,
        pitch_x=pitch_x,
        pitch_y=34,
    )


def model_frames() -> list[TrackFrame]:
    players = (
        player(1, team_id=0, pitch_x=50, pitch_y=34),
        player(2, team_id=0, pitch_x=40, pitch_y=20),
        player(3, team_id=0, pitch_x=30, pitch_y=34),
        player(4, team_id=0, pitch_x=20, pitch_y=48),
        player(10, team_id=1, pitch_x=60, pitch_y=34),
        player(11, team_id=1, pitch_x=70, pitch_y=18),
        player(12, team_id=1, pitch_x=80, pitch_y=34),
        player(13, team_id=1, pitch_x=90, pitch_y=50),
    )
    return [
        TrackFrame(
            match_id="evaluation",
            frame_index=frame_index,
            timestamp_s=frame_index / 25,
            source_width=1920,
            source_height=1080,
            quality=FrameQuality(
                perception=1,
                calibration=1,
                visibility=0.5,
                usable=True,
            ),
            objects=(
                (*players, ball(frame_index))
                if frame_index < 2
                else players
            ),
        )
        for frame_index in range(7)
    ]


def write_labels(path: Path, *, sequence_name: str = "evaluation") -> None:
    images = [
        {"image_id": frame_index, "file_name": f"{frame_index + 1:06d}.jpg"}
        for frame_index in range(7)
    ]
    annotations: list[dict[str, object]] = []
    team_zero = ((1, 50, 34), (2, 40, 20), (3, 30, 34), (4, 20, 48))
    team_one = ((10, 60, 34), (11, 70, 18), (12, 80, 34), (13, 90, 50))
    annotation_id = 1
    for frame_index in range(7):
        for team, members in (("right", team_zero), ("left", team_one)):
            for track_id, pitch_x, pitch_y in members:
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": frame_index,
                        "track_id": track_id,
                        "supercategory": "object",
                        "attributes": {"role": "player", "team": team},
                        "bbox_image": {
                            "x": pitch_x * 10 - 3,
                            "y": pitch_y * 10 - 8,
                            "w": 6,
                            "h": 8,
                        },
                        "bbox_pitch": {
                            "x_bottom_middle": pitch_x - 52.5,
                            "y_bottom_middle": pitch_y - 34,
                        },
                    }
                )
                annotation_id += 1
        pitch_x = 50 + frame_index
        annotations.append(
            {
                "id": annotation_id,
                "image_id": frame_index,
                "track_id": 99,
                "supercategory": "object",
                "attributes": {"role": "ball", "team": None},
                "bbox_image": {
                    "x": pitch_x * 10 - 2,
                    "y": 336,
                    "w": 4,
                    "h": 4,
                },
                "bbox_pitch": {
                    "x_bottom_middle": pitch_x - 52.5,
                    "y_bottom_middle": 0,
                },
            }
        )
        annotation_id += 1
    path.write_text(
        json.dumps(
            {
                "info": {"version": "1.3", "name": sequence_name},
                "images": images,
                "annotations": annotations,
            }
        )
    )


def test_evaluate_script_writes_recovered_tracks_and_evidence(
    tmp_path: Path,
) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(settings_payload()))
    tracks = tmp_path / "tracks.parquet"
    write_track_frames(model_frames(), tracks)
    labels = tmp_path / "labels.json"
    write_labels(labels)
    homographies = tmp_path / "homographies.json"
    homographies.write_text(
        GroundHomographySequence(
            provider="test",
            coordinate_system="pitch_center_metres",
            projections=tuple(
                FrameGroundHomography(
                    frame_index=frame_index,
                    ground_homography=(
                        (10, 0, 525),
                        (0, 10, 340),
                        (0, 0, 1),
                    ),
                )
                for frame_index in range(7)
            ),
        ).model_dump_json()
    )
    output_tracks = tmp_path / "recovered.parquet"
    output_evidence = tmp_path / "evaluation.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(REPOSITORY_ROOT / "scripts/evaluate_ball_occlusion_policy.py"),
            "--phase",
            "development",
            "--settings",
            str(settings),
            "--observed-tracks",
            str(tracks),
            "--homographies",
            str(homographies),
            "--labels",
            str(labels),
            "--team-zero-label",
            "right",
            "--team-zero-direction",
            "1",
            "--model-run-id",
            "script-evaluation",
            "--output-tracks",
            str(output_tracks),
            "--output-evaluation",
            str(output_evidence),
        ],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    recovered = read_track_frames(output_tracks)
    evidence = json.loads(output_evidence.read_text())
    assert sum(
        any(
            item.object_class is ObjectClass.BALL
            and item.evidence_source.value == "forecast"
            for item in frame.objects
        )
        for frame in recovered
    ) == 2
    assert evidence["model_run_id"] == "script-evaluation"
    assert evidence["forecast_metrics"]["opportunities"] == 5
    assert evidence["forecast_metrics"]["published"] == 2


def test_freeze_script_writes_hash_bound_policy_and_rejects_leakage(
    tmp_path: Path,
) -> None:
    settings = tmp_path / "development-contract.json"
    settings.write_text(json.dumps(settings_payload()))
    development = tmp_path / "development.json"
    development.write_text('{"status":"passed"}\n')
    v7_contract = tmp_path / "v7.json"
    v7_contract.write_text('{"experiment":"v7"}\n')
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    recovery_source = tmp_path / "recovery.py"
    recovery_source.write_text("def recover(): return None\n")
    output = tmp_path / "policy.json"

    command = [
        sys.executable,
        str(REPOSITORY_ROOT / "scripts/freeze_ball_occlusion_policy.py"),
        "--repository-root",
        str(tmp_path),
        "--development-contract",
        str(settings),
        "--development-evidence",
        str(development),
        "--v7-contract",
        str(v7_contract),
        "--v7-checkpoint",
        str(checkpoint),
        "--recovery-source",
        str(recovery_source),
        "--output",
        str(output),
    ]
    completed = subprocess.run(
        command,
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    policy = json.loads(output.read_text())
    assert policy["v7_contract_sha256"] == sha256_file(v7_contract)
    assert policy["v7_checkpoint_sha256"] == sha256_file(checkpoint)
    assert policy["recovery_source_sha256"] == sha256_file(recovery_source)
    assert policy["development_evidence_sha256"] == sha256_file(development)

    tracks = tmp_path / "qualification-tracks.parquet"
    write_track_frames(model_frames(), tracks)
    labels = tmp_path / "qualification-labels.json"
    write_labels(labels, sequence_name="SNGS-097")
    homographies = tmp_path / "qualification-homographies.json"
    homographies.write_text(
        GroundHomographySequence(
            provider="test",
            coordinate_system="pitch_center_metres",
            projections=tuple(
                FrameGroundHomography(
                    frame_index=frame_index,
                    ground_homography=(
                        (10, 0, 525),
                        (0, 10, 340),
                        (0, 0, 1),
                    ),
                )
                for frame_index in range(7)
            ),
        ).model_dump_json()
    )
    recovered = tmp_path / "qualification-recovered.parquet"
    evaluation = tmp_path / "qualification-evaluation.json"
    gate_evidence = tmp_path / "qualification-gate.json"
    qualification = subprocess.run(
        [
            sys.executable,
            str(REPOSITORY_ROOT / "scripts/evaluate_ball_occlusion_policy.py"),
            "--phase",
            "validation",
            "--settings",
            str(output),
            "--observed-tracks",
            str(tracks),
            "--homographies",
            str(homographies),
            "--labels",
            str(labels),
            "--team-zero-label",
            "right",
            "--team-zero-direction",
            "1",
            "--model-run-id",
            "script-qualification",
            "--v7-contract",
            str(v7_contract),
            "--v7-checkpoint",
            str(checkpoint),
            "--recovery-source",
            str(recovery_source),
            "--development-evidence",
            str(development),
            "--output-tracks",
            str(recovered),
            "--output-evaluation",
            str(evaluation),
            "--output-gate-evidence",
            str(gate_evidence),
        ],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert qualification.returncode == 0, qualification.stderr
    frozen_gate = json.loads(gate_evidence.read_text())
    assert frozen_gate["phase"] == "validation"
    assert frozen_gate["sequence"] == "SNGS-097"
    assert frozen_gate["contract_sha256"] == sha256_file(output)
    assert frozen_gate["evaluation_sha256"] == sha256_file(evaluation)

    leaked = (
        tmp_path
        / "data/raw/soccernet/gamestate-2024/SNGS-097"
        / "Labels-GameState.json"
    )
    leaked.parent.mkdir(parents=True)
    leaked.write_text("{}")
    leaked_output = tmp_path / "leaked-policy.json"
    leaked_run = subprocess.run(
        [*command[:-1], str(leaked_output)],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert leaked_run.returncode != 0
    assert "held-out sequence exists" in leaked_run.stderr
    assert not leaked_output.exists()
