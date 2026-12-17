import pytest
from control_room_vision.ball_reacquisition_consensus_release import (
    BallReacquisitionConsensusQualificationContract,
    BallReacquisitionConsensusQualificationEvidence,
    score_consensus_qualification_events,
)
from control_room_vision.ball_reacquisition_release import (
    BallReacquisitionCalibrationProtocol,
    BallReacquisitionCandidateProtocol,
)


def _contract() -> BallReacquisitionConsensusQualificationContract:
    return BallReacquisitionConsensusQualificationContract(
        consensus_contract_path="consensus.json",
        consensus_contract_sha256="a" * 64,
        consensus_evidence_path="selection.json",
        consensus_evidence_sha256="b" * 64,
        final_training_evidence_path="training.json",
        final_training_evidence_sha256="c" * 64,
        scratch_checkpoint_path="scratch.pt",
        scratch_checkpoint_sha256="d" * 64,
        pretrained_checkpoint_path="pretrained.pt",
        pretrained_checkpoint_sha256="e" * 64,
        base_spatial_contract_path="spatial.json",
        base_spatial_contract_sha256="f" * 64,
        candidate_protocol=BallReacquisitionCandidateProtocol(
            detector_checkpoint_path="detector.pt",
            detector_checkpoint_sha256="1" * 64,
        ),
        calibration_protocol=BallReacquisitionCalibrationProtocol(
            checkout_path="pnl",
            checkout_commit="2" * 40,
            keypoint_weights_path="keypoints.pt",
            keypoint_weights_sha256="3" * 64,
            line_weights_path="lines.pt",
            line_weights_sha256="4" * 64,
        ),
    )


def test_v14_qualification_contract_freezes_consensus_release_gate() -> None:
    contract = _contract()

    assert contract.qualification_sequence == "SNGS-081"
    assert contract.test_sequence == "SNGS-083"
    assert contract.scratch_probability_threshold == 0.07
    assert contract.pretrained_probability_threshold == 0.05
    assert contract.image_truth_temporal_radius_frames == 1


def test_v14_qualification_contract_rejects_threshold_change() -> None:
    with pytest.raises(ValueError, match="release gate must remain frozen"):
        _contract().model_copy(
            update={"pretrained_probability_threshold": 0.1},
        ).model_validate(
            {
                **_contract().model_dump(mode="json"),
                "pretrained_probability_threshold": 0.1,
            }
        )


def test_consensus_qualification_requires_both_models_and_size() -> None:
    score = score_consensus_qualification_events(
        source_frame_indices=(10, 20, 30, 40),
        scratch_probabilities=(0.9, 0.01, 0.9, 0.9),
        pretrained_probabilities=(0.9, 0.9, 0.01, 0.9),
        normalized_candidate_areas=(0.2, 0.2, 0.2, 0.01),
        labels=(1, 0, 0, 0),
        scratch_probability_threshold=0.07,
        pretrained_probability_threshold=0.05,
        minimum_normalized_candidate_area=0.1,
    )

    assert tuple(item.accepted for item in score.predictions) == (
        True,
        False,
        False,
        False,
    )
    assert score.metrics.precision == 1
    assert score.metrics.recall == 1


def test_passing_qualification_requires_test_authorization() -> None:
    score = score_consensus_qualification_events(
        source_frame_indices=(1, 2, 3, 4, 5),
        scratch_probabilities=(0.9, 0.9, 0.9, 0.01, 0.01),
        pretrained_probabilities=(0.9,) * 5,
        normalized_candidate_areas=(0.2,) * 5,
        labels=(1, 1, 1, 0, 0),
        scratch_probability_threshold=0.07,
        pretrained_probability_threshold=0.05,
        minimum_normalized_candidate_area=0.1,
    )

    with pytest.raises(ValueError, match="test authorization"):
        BallReacquisitionConsensusQualificationEvidence(
            status="passed",
            contract_path="contract.json",
            contract_sha256="a" * 64,
            source_video_path="video.mp4",
            source_video_sha256="b" * 64,
            labels_path="labels.json",
            labels_sha256="c" * 64,
            candidate_cache_path="candidates.json.gz",
            candidate_cache_sha256="d" * 64,
            homographies_path="homographies.json",
            homographies_sha256="e" * 64,
            manifest_path="manifest.json.gz",
            manifest_sha256="f" * 64,
            calibration_projection_count=150,
            calibration_sample_coverage=1,
            candidate_frame_count=5,
            event_count=5,
            positive_event_count=3,
            negative_event_count=2,
            metrics=score.metrics,
            event_predictions=score.predictions,
            reasons=(),
            test_access_status="not_downloaded_not_inspected",
            dependency_versions={"torch": "test"},
            hardware="test",
        )
