#!/usr/bin/env python3
"""Evaluate the fixed causal ball-occlusion policy on persisted tracks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Literal, cast

from pydantic import TypeAdapter

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_occlusion import (  # noqa: E402
    BallOcclusionConfig,
    recover_ball_occlusions,
)
from control_room_vision.ball_occlusion_development import (  # noqa: E402
    evaluate_ball_occlusion_development,
)
from control_room_vision.ball_occlusion_evaluation import (  # noqa: E402
    BallOcclusionGate,
    evaluate_ball_occlusion_recovery,
)
from control_room_vision.ball_occlusion_policy import (  # noqa: E402
    BallOcclusionGateEvidence,
    BallOcclusionPolicyLineage,
    authorize_ball_occlusion_qualification,
    authorize_ball_occlusion_test,
    write_ball_occlusion_gate_evidence,
)
from control_room_vision.contracts import (  # noqa: E402
    BallEvidenceSource,
    ObjectClass,
)
from control_room_vision.gamestate import (  # noqa: E402
    build_reference_track_frames,
    parse_soccernet_gamestate,
)
from control_room_vision.homography_import import (  # noqa: E402
    read_ground_homographies,
)
from control_room_vision.persistence import (  # noqa: E402
    read_track_frames,
    write_track_frames,
)
from control_room_vision.spatial_tactics import (  # noqa: E402
    AttackingDirection,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("development", "validation", "test"),
        required=True,
    )
    parser.add_argument(
        "--settings",
        "--contract",
        dest="settings",
        type=Path,
        required=True,
    )
    parser.add_argument("--observed-tracks", type=Path)
    parser.add_argument("--homographies", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument(
        "--team-zero-label",
        choices=("left", "right"),
    )
    parser.add_argument(
        "--team-zero-direction",
        choices=(-1, 1),
        type=int,
    )
    parser.add_argument("--model-run-id")
    parser.add_argument("--v7-contract", type=Path)
    parser.add_argument("--v7-checkpoint", type=Path)
    parser.add_argument("--recovery-source", type=Path)
    parser.add_argument("--development-evidence", type=Path)
    parser.add_argument("--qualification-evidence", type=Path)
    parser.add_argument("--qualification-evidence-sha256")
    parser.add_argument(
        "--camera-cut-frame",
        action="append",
        default=[],
        type=int,
    )
    parser.add_argument("--output-tracks", type=Path)
    parser.add_argument("--output-evaluation", type=Path)
    parser.add_argument("--output-gate-evidence", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--output-tracks-root",
        type=Path,
        default=Path(
            "artifacts/ball-training/"
            "yolo26n-p2-match-separated-v7/"
            "ball-occlusion-v1-development"
        ),
    )
    return parser


def _load_settings(
    path: Path,
) -> tuple[BallOcclusionConfig, BallOcclusionGate, str]:
    payload = TypeAdapter(dict[str, object]).validate_json(path.read_text())
    experiment_id = payload.get("experiment_id")
    if experiment_id != "ball-occlusion-v1-two-frame-causal":
        raise ValueError("unexpected ball occlusion experiment")
    config = BallOcclusionConfig.model_validate(payload.get("config", {}))
    gate = BallOcclusionGate.model_validate(payload.get("gate", {}))
    return config, gate, "ball-occlusion-v1-two-frame-causal"


def _require_inputs(paths: tuple[Path, ...]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"ball occlusion inputs are missing: {', '.join(missing)}"
        )


def _authorize_phase(
    arguments: argparse.Namespace,
) -> BallOcclusionPolicyLineage | None:
    lineage_paths = (
        arguments.v7_contract,
        arguments.v7_checkpoint,
        arguments.recovery_source,
        arguments.development_evidence,
    )
    if arguments.phase == "development":
        if any(path is not None for path in lineage_paths) or (
            arguments.qualification_evidence is not None
            or arguments.qualification_evidence_sha256 is not None
            or arguments.output_gate_evidence is not None
        ):
            raise ValueError(
                "development phase must not receive held-out authorization"
            )
        return None
    if any(path is None for path in lineage_paths):
        raise ValueError(
            "held-out phases require v7 contract, checkpoint, recovery "
            "source, and development evidence"
        )
    if arguments.output_gate_evidence is None:
        raise ValueError("held-out phases require gate evidence output")
    v7_contract, checkpoint, recovery_source, development = cast(
        tuple[Path, Path, Path, Path],
        lineage_paths,
    )
    if arguments.phase == "validation":
        if (
            arguments.qualification_evidence is not None
            or arguments.qualification_evidence_sha256 is not None
        ):
            raise ValueError(
                "validation phase must not receive qualification evidence"
            )
        return authorize_ball_occlusion_qualification(
            contract_path=arguments.settings,
            v7_contract_path=v7_contract,
            v7_checkpoint_path=checkpoint,
            recovery_source_path=recovery_source,
            development_evidence_path=development,
        )
    if (
        arguments.qualification_evidence is None
        or arguments.qualification_evidence_sha256 is None
    ):
        raise ValueError(
            "test phase requires frozen qualification evidence and hash"
        )
    return authorize_ball_occlusion_test(
        contract_path=arguments.settings,
        v7_contract_path=v7_contract,
        v7_checkpoint_path=checkpoint,
        recovery_source_path=recovery_source,
        development_evidence_path=development,
        qualification_evidence_path=arguments.qualification_evidence,
        qualification_evidence_sha256=(
            arguments.qualification_evidence_sha256
        ),
    )


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.phase == "development" and arguments.output is not None:
        if arguments.output.exists():
            raise FileExistsError(
                f"development evidence already exists: {arguments.output}"
            )
        evidence = evaluate_ball_occlusion_development(
            contract_path=arguments.settings,
            repository_root=REPOSITORY_ROOT,
            output_tracks_root=arguments.output_tracks_root,
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(
                evidence.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        print(
            json.dumps(
                evidence.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
        )
        return
    required_explicit = (
        arguments.observed_tracks,
        arguments.homographies,
        arguments.labels,
        arguments.team_zero_label,
        arguments.team_zero_direction,
        arguments.model_run_id,
        arguments.output_tracks,
        arguments.output_evaluation,
    )
    if any(value is None for value in required_explicit):
        raise ValueError(
            "single-source evaluation requires tracks, homographies, labels, "
            "team mapping, run ID, and both outputs"
        )
    (
        observed_tracks,
        homographies_path,
        labels_path,
        team_zero_label,
        team_zero_direction_value,
        model_run_id,
        output_tracks,
        output_evaluation,
    ) = cast(
        tuple[Path, Path, Path, str, int, str, Path, Path],
        required_explicit,
    )
    outputs = (
        output_tracks,
        output_evaluation,
        *(
            (arguments.output_gate_evidence,)
            if arguments.output_gate_evidence is not None
            else ()
        ),
    )
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            f"ball occlusion outputs already exist: {', '.join(existing)}"
        )
    inputs = (
        arguments.settings,
        observed_tracks,
        homographies_path,
        labels_path,
    )
    _require_inputs(inputs)
    lineage = _authorize_phase(arguments)
    config, gate, experiment_id = _load_settings(arguments.settings)
    observed_frames = read_track_frames(observed_tracks)
    if not observed_frames:
        raise ValueError("observed tracks contain no frames")
    homographies = read_ground_homographies(homographies_path)
    sequence = parse_soccernet_gamestate(labels_path)
    if lineage is not None:
        authorized_sequence = (
            lineage.qualification_sequence
            if arguments.phase == "validation"
            else lineage.test_sequence
        )
        if sequence.name != authorized_sequence:
            raise ValueError("sequence differs from held-out authorization")
    source_widths = {frame.source_width for frame in observed_frames}
    source_heights = {frame.source_height for frame in observed_frames}
    if len(source_widths) != 1 or len(source_heights) != 1:
        raise ValueError("observed frame dimensions must remain constant")
    frame_deltas = [
        current.timestamp_s - previous.timestamp_s
        for previous, current in zip(
            observed_frames,
            observed_frames[1:],
            strict=False,
        )
        if current.timestamp_s > previous.timestamp_s
    ]
    if not frame_deltas:
        raise ValueError("at least two chronological track frames are required")
    fps = len(frame_deltas) / sum(frame_deltas)
    reference_frames = build_reference_track_frames(
        sequence,
        fps=fps,
        source_width=next(iter(source_widths)),
        source_height=next(iter(source_heights)),
        team_zero_label=cast(
            Literal["left", "right"],
            team_zero_label,
        ),
    )
    started = perf_counter()
    recovered_frames = recover_ball_occlusions(
        frames=observed_frames,
        homographies=homographies,
        camera_cut_frames=set(arguments.camera_cut_frame),
        config=config,
    )
    elapsed_ms = (perf_counter() - started) * 1000
    runtime_ms_per_frame = elapsed_ms / len(observed_frames)
    team_zero_direction = cast(
        AttackingDirection,
        team_zero_direction_value,
    )
    evaluation = evaluate_ball_occlusion_recovery(
        observed_frames=observed_frames,
        recovered_frames=recovered_frames,
        sequence=sequence,
        reference_frames=reference_frames,
        model_run_id=model_run_id,
        attacking_directions={
            0: team_zero_direction,
            1: -team_zero_direction,
        },
        config=config,
        gate=gate,
        runtime_ms_per_frame=runtime_ms_per_frame,
    )
    observed_count = sum(
        item.object_class is ObjectClass.BALL
        and item.evidence_source is BallEvidenceSource.OBSERVED
        for frame in observed_frames
        for item in frame.objects
    )
    forecast_count = sum(
        item.object_class is ObjectClass.BALL
        and item.evidence_source is BallEvidenceSource.FORECAST
        for frame in recovered_frames
        for item in frame.objects
    )
    payload = evaluation.model_dump(mode="json")
    payload.update(
        {
            "phase": arguments.phase,
            "experiment_id": experiment_id,
            "input_sha256": {
                "settings": sha256_file(arguments.settings),
                "observed_tracks": sha256_file(observed_tracks),
                "homographies": sha256_file(homographies_path),
                "labels": sha256_file(labels_path),
            },
            "observed_ball_count": observed_count,
            "forecast_ball_count": forecast_count,
        }
    )
    output_tracks.parent.mkdir(parents=True, exist_ok=True)
    output_evaluation.parent.mkdir(parents=True, exist_ok=True)
    write_track_frames(recovered_frames, output_tracks)
    output_evaluation.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    if lineage is not None and arguments.output_gate_evidence is not None:
        evidence = BallOcclusionGateEvidence(
            run_id=model_run_id,
            phase=cast(Literal["validation", "test"], arguments.phase),
            experiment_id=lineage.contract.experiment_id,
            contract_sha256=lineage.contract_sha256,
            development_evidence_sha256=(
                lineage.contract.development_evidence_sha256
            ),
            sequence=sequence.name,
            status=evaluation.status,
            reasons=evaluation.reasons,
            evaluation_sha256=sha256_file(output_evaluation),
        )
        write_ball_occlusion_gate_evidence(
            evidence,
            arguments.output_gate_evidence,
        )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
