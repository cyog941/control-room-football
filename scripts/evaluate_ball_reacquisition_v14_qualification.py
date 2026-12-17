#!/usr/bin/env python3
"""Run the frozen v14 verifier consensus on untouched SNGS081."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import torch
from torch.utils.data import DataLoader

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.assets import sha256_file  # noqa: E402
from control_room_vision.ball_policy_selection import (  # noqa: E402
    read_ball_candidate_cache,
)
from control_room_vision.ball_reacquisition_consensus_release import (  # noqa: E402
    BallReacquisitionConsensusQualificationContract,
    BallReacquisitionConsensusQualificationEvidence,
    score_consensus_qualification_events,
)
from control_room_vision.ball_reacquisition_dataset import (  # noqa: E402
    BallReacquisitionSequenceManifest,
    build_ball_reacquisition_examples,
    build_ball_reacquisition_manifest,
    expand_ball_truth_temporally,
    write_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_ensemble import (  # noqa: E402
    BallReacquisitionConsensusContract,
)
from control_room_vision.ball_reacquisition_model import (  # noqa: E402
    BallReacquisitionTensorDataset,
    BallReacquisitionVerifierNetwork,
    ScalarNormalization,
    load_pretrained_visual_state,
)
from control_room_vision.ball_reacquisition_verifier import (  # noqa: E402
    BallReacquisitionVerifierArchitecture,
    BallReacquisitionVerifierContract,
)
from control_room_vision.ball_spatial_filter import (  # noqa: E402
    filter_ball_candidates_to_pitch,
)
from control_room_vision.gamestate import (  # noqa: E402
    parse_soccernet_ball_image_truth,
)
from control_room_vision.homography_import import (  # noqa: E402
    read_ground_homographies,
)
from control_room_vision.spatial_ball_policy import (  # noqa: E402
    SpatialBallPolicyExperimentContract,
)
from control_room_vision.validation import (  # noqa: E402
    dependency_versions,
    hardware_summary,
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _require_hash(path: Path, expected: str, *, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    if sha256_file(path) != expected:
        raise ValueError(f"{label} hash differs")


def _mapping(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} is not a mapping")
    return cast(dict[str, object], value)


def _string(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} is not a string")
    return value


def _device(requested: str) -> torch.device:
    if requested == "mps":
        if not torch.backends.mps.is_available():  # pyright: ignore[reportUnknownMemberType]
            raise ValueError("MPS was requested but is unavailable")
        return torch.device("mps")
    return torch.device("cpu")


def _test_is_sealed(sequence: str) -> None:
    labels_root = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "soccernet"
        / "gamestate-2024"
        / sequence
    )
    video = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "video"
        / "soccernet"
        / f"{sequence}.mp4"
    )
    if labels_root.exists() or video.exists():
        raise ValueError(f"test sequence is already local: {sequence}")


def _load_checkpoint(
    *,
    path: Path,
    role: Literal["scratch", "pretrained"],
    contract: BallReacquisitionConsensusQualificationContract,
) -> tuple[
    dict[str, Any],
    BallReacquisitionVerifierArchitecture,
    ScalarNormalization,
]:
    checkpoint = cast(
        dict[str, Any],
        torch.load(  # pyright: ignore[reportUnknownMemberType]
            path,
            map_location="cpu",
            weights_only=True,
        ),
    )
    expected_threshold = (
        contract.scratch_probability_threshold
        if role == "scratch"
        else contract.pretrained_probability_threshold
    )
    if (
        checkpoint.get("experiment_id") != contract.experiment_id
        or checkpoint.get("component_role") != role
        or checkpoint.get("consensus_contract_sha256")
        != contract.consensus_contract_sha256
        or checkpoint.get("selection_evidence_sha256")
        != contract.consensus_evidence_sha256
        or checkpoint.get("probability_threshold") != expected_threshold
        or checkpoint.get("minimum_normalized_candidate_area")
        != contract.minimum_normalized_candidate_area
    ):
        raise ValueError(f"{role} checkpoint policy differs")
    architecture = BallReacquisitionVerifierArchitecture.model_validate(
        checkpoint.get("architecture")
    )
    if (
        role == "scratch"
        and architecture.visual_encoder != "scratch_cnn"
    ) or (
        role == "pretrained"
        and architecture.visual_encoder
        != "mobilenet_v3_small_dual_scale"
    ):
        raise ValueError(f"{role} checkpoint architecture differs")
    normalization = ScalarNormalization.model_validate(
        checkpoint.get("normalization")
    )
    return checkpoint, architecture, normalization


def _predict(
    *,
    checkpoint: dict[str, Any],
    architecture: BallReacquisitionVerifierArchitecture,
    normalization: ScalarNormalization,
    manifest: BallReacquisitionSequenceManifest,
    device: torch.device,
    batch_size: int,
) -> tuple[float, ...]:
    model = BallReacquisitionVerifierNetwork(
        architecture,
        pretrained_state_dict=load_pretrained_visual_state(
            architecture,
            repository_root=REPOSITORY_ROOT,
        ),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    dataset = BallReacquisitionTensorDataset(
        manifests=(manifest,),
        repository_root=REPOSITORY_ROOT,
        normalization=normalization,
        crop_size_px=architecture.crop_size_px,
        image_normalization=architecture.image_normalization,
        augment=False,
        cache_images=False,
        reacquisition_only=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    probabilities: list[float] = []
    with torch.no_grad():
        for images, features, _labels in loader:
            values = cast(
                list[float],
                torch.sigmoid(  # pyright: ignore[reportUnknownMemberType]
                    model(images.to(device), features.to(device))
                )
                .cpu()
                .tolist(),
            )
            probabilities.extend(values)
    return tuple(probabilities)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--candidate-cache", type=Path, required=True)
    parser.add_argument("--homographies", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("mps", "cpu"),
        default="mps",
    )
    arguments = parser.parse_args()
    contract_path = _resolve(arguments.contract)
    candidate_cache_path = _resolve(arguments.candidate_cache)
    homographies_path = _resolve(arguments.homographies)
    manifest_path = _resolve(arguments.manifest)
    output_path = _resolve(arguments.output)
    for target in (manifest_path, output_path):
        if target.exists():
            raise FileExistsError(
                f"qualification output already exists: {target}"
            )
    contract = (
        BallReacquisitionConsensusQualificationContract.model_validate_json(
            contract_path.read_text()
        )
    )
    if contract.qualification_access_status != (
        "authorized_not_downloaded_not_inspected"
    ):
        raise ValueError("qualification contract does not authorize access")
    _test_is_sealed(contract.test_sequence)

    consensus_path = _resolve(contract.consensus_contract_path)
    selection_path = _resolve(contract.consensus_evidence_path)
    training_path = _resolve(contract.final_training_evidence_path)
    scratch_path = _resolve(contract.scratch_checkpoint_path)
    pretrained_path = _resolve(contract.pretrained_checkpoint_path)
    spatial_path = _resolve(contract.base_spatial_contract_path)
    detector_path = _resolve(
        contract.candidate_protocol.detector_checkpoint_path
    )
    for path, expected, label in (
        (
            consensus_path,
            contract.consensus_contract_sha256,
            "consensus contract",
        ),
        (
            selection_path,
            contract.consensus_evidence_sha256,
            "consensus evidence",
        ),
        (
            training_path,
            contract.final_training_evidence_sha256,
            "final training evidence",
        ),
        (
            scratch_path,
            contract.scratch_checkpoint_sha256,
            "scratch checkpoint",
        ),
        (
            pretrained_path,
            contract.pretrained_checkpoint_sha256,
            "pretrained checkpoint",
        ),
        (
            spatial_path,
            contract.base_spatial_contract_sha256,
            "base spatial contract",
        ),
        (
            detector_path,
            contract.candidate_protocol.detector_checkpoint_sha256,
            "proposal detector checkpoint",
        ),
    ):
        _require_hash(path, expected, label=label)

    consensus = BallReacquisitionConsensusContract.model_validate_json(
        consensus_path.read_text()
    )
    selection = cast(
        dict[str, object],
        json.loads(selection_path.read_text()),
    )
    training = cast(
        dict[str, object],
        json.loads(training_path.read_text()),
    )
    if (
        selection.get("status") != "passed"
        or selection.get("contract_sha256")
        != contract.consensus_contract_sha256
        or training.get("status") != "trained_development_only"
        or training.get("contract_sha256")
        != contract.consensus_contract_sha256
        or training.get("selection_evidence_sha256")
        != contract.consensus_evidence_sha256
    ):
        raise ValueError("qualification consensus lineage differs")
    for role, expected_hash in (
        ("scratch", contract.scratch_checkpoint_sha256),
        ("pretrained", contract.pretrained_checkpoint_sha256),
    ):
        component = _mapping(training, role)
        if _string(component, "checkpoint_sha256") != expected_hash:
            raise ValueError(f"{role} training checkpoint hash differs")

    pretrained_cv_path = _resolve(
        consensus.pretrained_cross_validation_path
    )
    _require_hash(
        pretrained_cv_path,
        consensus.pretrained_cross_validation_sha256,
        label="pretrained cross-validation evidence",
    )
    pretrained_cv = cast(
        dict[str, object],
        json.loads(pretrained_cv_path.read_text()),
    )
    verifier_contract_path = _resolve(
        _string(pretrained_cv, "contract_path")
    )
    _require_hash(
        verifier_contract_path,
        _string(pretrained_cv, "contract_sha256"),
        label="v13 verifier contract",
    )
    verifier_contract = (
        BallReacquisitionVerifierContract.model_validate_json(
            verifier_contract_path.read_text()
        )
    )
    spatial_contract = (
        SpatialBallPolicyExperimentContract.model_validate_json(
            spatial_path.read_text()
        )
    )
    if (
        verifier_contract.experiment_id
        != "ball-reacquisition-verifier-v13"
        or verifier_contract.base_policy_contract_sha256
        != contract.base_spatial_contract_sha256
        or verifier_contract.checkpoint_sha256
        != contract.candidate_protocol.detector_checkpoint_sha256
    ):
        raise ValueError("qualification base-policy lineage differs")

    sequence_root = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "soccernet"
        / "gamestate-2024"
        / contract.qualification_sequence
    )
    frames_root = sequence_root / "img1"
    labels_path = sequence_root / "Labels-GameState.json"
    provenance_path = sequence_root / "provenance.json"
    video_path = (
        REPOSITORY_ROOT
        / "data"
        / "raw"
        / "video"
        / "soccernet"
        / f"{contract.qualification_sequence}.mp4"
    )
    for source in (frames_root, labels_path, provenance_path, video_path):
        if not source.exists():
            raise FileNotFoundError(
                f"qualification asset is missing: {source}"
            )
    provenance = json.loads(provenance_path.read_text())
    if (
        provenance.get("sequence") != contract.qualification_sequence
        or provenance.get("start_frame") != contract.first_source_frame
        or provenance.get("frame_count") != contract.frame_count
        or provenance.get("frame_rate") != contract.frame_rate
        or provenance.get("dataset_version") != contract.dataset_version
        or provenance.get("split") != contract.dataset_split
        or provenance.get("video_sha256") != sha256_file(video_path)
    ):
        raise ValueError("qualification acquisition differs from contract")

    cache = read_ball_candidate_cache(candidate_cache_path)
    candidate_protocol = contract.candidate_protocol
    expected_source_indices = tuple(
        range(
            contract.first_source_frame,
            contract.first_source_frame + contract.frame_count,
        )
    )
    if (
        cache.sequence != contract.qualification_sequence
        or cache.checkpoint_sha256
        != candidate_protocol.detector_checkpoint_sha256
        or cache.candidate_floor != candidate_protocol.candidate_floor
        or cache.tile_size != candidate_protocol.tile_size
        or cache.maximum_detections
        != candidate_protocol.maximum_detections
        or cache.source_frame_indices != expected_source_indices
    ):
        raise ValueError("qualification candidate cache differs")

    homographies = read_ground_homographies(homographies_path)
    generation = homographies.generation
    calibration = contract.calibration_protocol
    if generation is None:
        raise ValueError("qualification calibration provenance is missing")
    if (
        homographies.provider != calibration.provider
        or generation.source_video_sha256 != sha256_file(video_path)
        or generation.calibration_checkout_commit
        != calibration.checkout_commit
        or generation.keypoint_weights_sha256
        != calibration.keypoint_weights_sha256
        or generation.line_weights_sha256
        != calibration.line_weights_sha256
        or generation.start_frame != calibration.start_frame
        or generation.sample_count != calibration.sample_count
        or generation.frame_stride != calibration.frame_stride
        or generation.device != calibration.device
        or generation.keypoint_threshold
        != calibration.keypoint_threshold
        or generation.line_threshold != calibration.line_threshold
        or generation.maximum_reprojection_error
        != calibration.maximum_reprojection_error
        or generation.pnl_refine != calibration.pnl_refine
    ):
        raise ValueError("qualification calibration generation differs")
    expected_projection_indices = {
        calibration.start_frame
        + offset * calibration.frame_stride
        for offset in range(calibration.sample_count)
    }
    observed_projection_indices = {
        projection.frame_index for projection in homographies.projections
    }
    if not observed_projection_indices <= expected_projection_indices:
        raise ValueError("qualification calibration has undeclared frames")
    calibration_coverage = (
        len(observed_projection_indices) / calibration.sample_count
    )

    frame_indices = tuple(index - 1 for index in expected_source_indices)
    first_frame = cv2.imread(
        str(frames_root / f"{contract.first_source_frame:06d}.jpg"),
        cv2.IMREAD_COLOR,
    )
    if first_frame is None:
        raise ValueError("qualification source frame could not be read")
    frame_height, frame_width = first_frame.shape[:2]
    truth_source_indices = tuple(
        range(
            max(0, frame_indices[0] - 1),
            frame_indices[-1] + 2,
        )
    )
    raw_truth = parse_soccernet_ball_image_truth(
        labels_path,
        frame_indices=truth_source_indices,
    )
    truth = expand_ball_truth_temporally(
        raw_truth,
        frame_indices=frame_indices,
        radius_frames=contract.image_truth_temporal_radius_frames,
    )
    spatial = spatial_contract.spatial_filter_policy
    filtered_candidates = filter_ball_candidates_to_pitch(
        cache.candidates_by_frame,
        homographies,
        pitch_margin_m=spatial.pitch_margin_m,
        maximum_homography_age_frames=(
            spatial.maximum_homography_age_frames
        ),
    )
    architecture = verifier_contract.architecture
    examples = build_ball_reacquisition_examples(
        sequence=contract.qualification_sequence,
        candidates_by_frame=filtered_candidates,
        truth_by_frame=truth,
        temporal_config=(
            spatial_contract.frozen_temporal_policy.temporal_config()
        ),
        frame_width=int(frame_width),
        frame_height=int(frame_height),
        candidate_confidence_floor=(
            verifier_contract.training.candidate_confidence_floor
        ),
        maximum_center_error_px=contract.maximum_center_error_px,
        minimum_context_px=architecture.minimum_context_px,
        context_scale=architecture.context_scale,
        wide_minimum_context_px=architecture.wide_minimum_context_px,
        wide_context_scale=architecture.wide_context_scale,
    )
    manifest = build_ball_reacquisition_manifest(
        experiment_id="ball-reacquisition-verifier-v14",
        experiment_contract_sha256=sha256_file(contract_path),
        sequence=contract.qualification_sequence,
        frames_root=str(frames_root.relative_to(REPOSITORY_ROOT)),
        frame_width=int(frame_width),
        frame_height=int(frame_height),
        examples=examples,
    )
    write_ball_reacquisition_manifest(manifest, manifest_path)

    event_examples = tuple(
        example for example in manifest.examples if example.reacquisition_event
    )
    event_score = None
    if event_examples:
        scratch, scratch_architecture, scratch_normalization = (
            _load_checkpoint(
                path=scratch_path,
                role="scratch",
                contract=contract,
            )
        )
        pretrained, pretrained_architecture, pretrained_normalization = (
            _load_checkpoint(
                path=pretrained_path,
                role="pretrained",
                contract=contract,
            )
        )
        device = _device(arguments.device)
        scratch_probabilities = _predict(
            checkpoint=scratch,
            architecture=scratch_architecture,
            normalization=scratch_normalization,
            manifest=manifest,
            device=device,
            batch_size=verifier_contract.training.batch_size,
        )
        pretrained_probabilities = _predict(
            checkpoint=pretrained,
            architecture=pretrained_architecture,
            normalization=pretrained_normalization,
            manifest=manifest,
            device=device,
            batch_size=verifier_contract.training.batch_size,
        )
        labels = cast(
            tuple[Literal[0, 1], ...],
            tuple(example.label for example in event_examples),
        )
        areas = tuple(
            (
                (example.candidate.box.x_max - example.candidate.box.x_min)
                * (
                    example.candidate.box.y_max
                    - example.candidate.box.y_min
                )
            )
            / (manifest.frame_width * manifest.frame_height)
            for example in event_examples
        )
        event_score = score_consensus_qualification_events(
            source_frame_indices=tuple(
                example.source_frame_index for example in event_examples
            ),
            scratch_probabilities=scratch_probabilities,
            pretrained_probabilities=pretrained_probabilities,
            normalized_candidate_areas=areas,
            labels=labels,
            scratch_probability_threshold=(
                contract.scratch_probability_threshold
            ),
            pretrained_probability_threshold=(
                contract.pretrained_probability_threshold
            ),
            minimum_normalized_candidate_area=(
                contract.minimum_normalized_candidate_area
            ),
        )

    event_count = len(event_examples)
    positive_count = sum(example.label for example in event_examples)
    negative_count = event_count - positive_count
    reasons: list[str] = []
    if calibration_coverage < calibration.minimum_sample_coverage:
        reasons.append("calibration_sample_coverage_below_gate")
    if event_count < contract.minimum_event_count:
        reasons.append("reacquisition_event_count_below_gate")
    if positive_count < contract.minimum_positive_event_count:
        reasons.append("positive_reacquisition_event_count_below_gate")
    if negative_count < contract.minimum_negative_event_count:
        reasons.append("negative_reacquisition_event_count_below_gate")
    metrics = event_score.metrics if event_score is not None else None
    if metrics is None or metrics.precision < contract.minimum_precision:
        reasons.append("precision_below_gate")
    if metrics is None or metrics.recall < contract.minimum_recall:
        reasons.append("recall_below_gate")
    passed = not reasons
    evidence = BallReacquisitionConsensusQualificationEvidence(
        status="passed" if passed else "failed",
        contract_path=str(arguments.contract),
        contract_sha256=sha256_file(contract_path),
        source_video_path=str(video_path.relative_to(REPOSITORY_ROOT)),
        source_video_sha256=sha256_file(video_path),
        labels_path=str(labels_path.relative_to(REPOSITORY_ROOT)),
        labels_sha256=sha256_file(labels_path),
        candidate_cache_path=str(arguments.candidate_cache),
        candidate_cache_sha256=sha256_file(candidate_cache_path),
        homographies_path=str(arguments.homographies),
        homographies_sha256=sha256_file(homographies_path),
        manifest_path=str(arguments.manifest),
        manifest_sha256=sha256_file(manifest_path),
        calibration_projection_count=len(observed_projection_indices),
        calibration_sample_coverage=calibration_coverage,
        candidate_frame_count=sum(
            bool(candidates)
            for candidates in cache.candidates_by_frame.values()
        ),
        event_count=event_count,
        positive_event_count=positive_count,
        negative_event_count=negative_count,
        metrics=metrics,
        event_predictions=(
            event_score.predictions if event_score is not None else ()
        ),
        scratch_probability_threshold=(
            contract.scratch_probability_threshold
        ),
        pretrained_probability_threshold=(
            contract.pretrained_probability_threshold
        ),
        minimum_normalized_candidate_area=(
            contract.minimum_normalized_candidate_area
        ),
        minimum_precision=contract.minimum_precision,
        minimum_recall=contract.minimum_recall,
        minimum_event_count=contract.minimum_event_count,
        minimum_positive_event_count=(
            contract.minimum_positive_event_count
        ),
        minimum_negative_event_count=(
            contract.minimum_negative_event_count
        ),
        minimum_calibration_sample_coverage=(
            calibration.minimum_sample_coverage
        ),
        reasons=tuple(reasons),
        test_access_status=(
            "authorized_not_downloaded"
            if passed
            else "not_downloaded_not_inspected"
        ),
        dependency_versions=dependency_versions(),
        hardware=hardware_summary(),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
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


if __name__ == "__main__":
    main()
