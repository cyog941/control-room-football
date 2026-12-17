import pytest
from control_room_vision.ball_reacquisition_verifier import (
    BallReacquisitionVerifierArchitecture,
    BallReacquisitionVerifierContract,
    BallReacquisitionVerifierSource,
    BallReacquisitionVerifierTraining,
)


def _source(sequence: str) -> BallReacquisitionVerifierSource:
    return BallReacquisitionVerifierSource(
        sequence=sequence,
        labels_path=f"{sequence}/labels.json",
        labels_sha256="a" * 64,
        frames_root=f"{sequence}/img1",
        first_source_frame=1,
        frame_count=750,
        candidate_cache_path=f"{sequence}/candidates.json.gz",
        candidate_cache_sha256="b" * 64,
        homographies_path=f"{sequence}/homographies.json",
        homographies_sha256="c" * 64,
    )


def test_verifier_contract_requires_each_source_in_exactly_one_fold() -> None:
    contract = BallReacquisitionVerifierContract(
        base_policy_contract_path="base.json",
        base_policy_contract_sha256="d" * 64,
        checkpoint_path="best.pt",
        checkpoint_sha256="e" * 64,
        sources=(_source("A"), _source("B")),
        cross_validation_folds=(("A",), ("B",)),
        qualification_sequence="Q",
        test_sequence="T",
    )

    assert contract.cross_validation_folds == (("A",), ("B",))
    assert contract.architecture.scalar_feature_names == (
        "detector_log_confidence",
        "predicted_distance_ratio",
        "last_distance_ratio",
        "prior_velocity_ratio",
        "confidence_margin",
        "normalized_image_y",
    )


def test_verifier_contract_rejects_duplicate_fold_membership() -> None:
    with pytest.raises(
        ValueError,
        match="exactly once across cross-validation folds",
    ):
        BallReacquisitionVerifierContract(
            base_policy_contract_path="base.json",
            base_policy_contract_sha256="d" * 64,
            checkpoint_path="best.pt",
            checkpoint_sha256="e" * 64,
            sources=(_source("A"), _source("B")),
            cross_validation_folds=(("A",), ("A", "B")),
            qualification_sequence="Q",
            test_sequence="T",
        )


def test_verifier_contract_keeps_release_gates_out_of_development() -> None:
    with pytest.raises(
        ValueError,
        match="qualification and test sequences must remain held out",
    ):
        BallReacquisitionVerifierContract(
            base_policy_contract_path="base.json",
            base_policy_contract_sha256="d" * 64,
            checkpoint_path="best.pt",
            checkpoint_sha256="e" * 64,
            sources=(_source("A"), _source("Q")),
            cross_validation_folds=(("A",), ("Q",)),
            qualification_sequence="Q",
            test_sequence="T",
        )


def test_verifier_contract_freezes_leakage_safe_training_policy() -> None:
    contract = BallReacquisitionVerifierContract(
        base_policy_contract_path="base.json",
        base_policy_contract_sha256="d" * 64,
        checkpoint_path="best.pt",
        checkpoint_sha256="e" * 64,
        sources=(_source("A"), _source("B")),
        cross_validation_folds=(("A",), ("B",)),
        qualification_sequence="Q",
        test_sequence="T",
    )

    assert contract.architecture.image_color_space == "rgb"
    assert contract.architecture.image_normalization == "unit_interval"
    assert contract.training.training_example_policy == (
        "all_candidates_weighted_loss"
    )
    assert contract.training.evaluation_example_policy == (
        "reacquisition_events_only"
    )
    assert contract.training.class_weight_policy == (
        "per_fold_balanced_binary_cross_entropy"
    )
    assert contract.training.horizontal_flip_probability == 0.5
    assert contract.training.brightness_jitter == 0.1
    assert contract.training.contrast_jitter == 0.1
    assert contract.training.threshold_selection_policy == (
        "maximize_minimum_fold_recall_subject_to_every_fold_gates_then_"
        "pooled_f1"
    )
    assert contract.training.cross_validation_gate_scope == (
        "every_fold_and_pooled_oof"
    )
    assert contract.training.decision_thresholds == tuple(
        index / 20 for index in range(1, 20)
    )


def test_v10_contract_uses_image_truth_independent_of_pitch_validity() -> None:
    contract = BallReacquisitionVerifierContract(
        experiment_id="ball-reacquisition-verifier-v10",
        image_truth_policy="bbox_image_independent_of_pitch_validity",
        base_policy_contract_path="base.json",
        base_policy_contract_sha256="d" * 64,
        checkpoint_path="best.pt",
        checkpoint_sha256="e" * 64,
        sources=(_source("A"), _source("B")),
        cross_validation_folds=(("A",), ("B",)),
        qualification_sequence="Q",
        test_sequence="T",
    )

    assert contract.experiment_id == "ball-reacquisition-verifier-v10"
    assert (
        contract.image_truth_policy
        == "bbox_image_independent_of_pitch_validity"
    )


def test_v12_contract_requires_temporal_truth_and_predecessor_failure() -> None:
    contract = BallReacquisitionVerifierContract(
        experiment_id="ball-reacquisition-verifier-v12",
        image_truth_policy=(
            "bbox_image_independent_of_pitch_validity_plus_or_minus_one_frame"
        ),
        image_truth_temporal_radius_frames=1,
        predecessor_failure_evidence_path="v11-failure.json",
        predecessor_failure_evidence_sha256="f" * 64,
        base_policy_contract_path="base.json",
        base_policy_contract_sha256="d" * 64,
        checkpoint_path="best.pt",
        checkpoint_sha256="e" * 64,
        sources=(_source("A"), _source("B")),
        cross_validation_folds=(("A",), ("B",)),
        qualification_sequence="Q-new",
        test_sequence="T",
    )

    assert contract.image_truth_temporal_radius_frames == 1
    assert contract.predecessor_failure_evidence_sha256 == "f" * 64


def test_v13_contract_freezes_pretrained_dual_scale_encoder() -> None:
    contract = BallReacquisitionVerifierContract(
        experiment_id="ball-reacquisition-verifier-v13",
        image_truth_policy=(
            "bbox_image_independent_of_pitch_validity_plus_or_minus_one_frame"
        ),
        image_truth_temporal_radius_frames=1,
        predecessor_failure_evidence_path="v12-failure.json",
        predecessor_failure_evidence_sha256="f" * 64,
        base_policy_contract_path="base.json",
        base_policy_contract_sha256="d" * 64,
        checkpoint_path="best.pt",
        checkpoint_sha256="e" * 64,
        architecture=BallReacquisitionVerifierArchitecture(
            visual_encoder="mobilenet_v3_small_dual_scale",
            image_normalization="imagenet",
            wide_minimum_context_px=128,
            wide_context_scale=12,
            pretrained_visual_weights=True,
            pretrained_visual_weights_path="mobilenet.pth",
            pretrained_visual_weights_sha256="1" * 64,
            pretrained_visual_weights_url="https://download.pytorch.org/model",
            fine_tuning_policy="pretrained_all_layers_trainable",
        ),
        training=BallReacquisitionVerifierTraining(
            training_strategy=(
                "pretrained_full_finetune_balanced_binary_cross_entropy"
            ),
            batch_size=64,
            learning_rate=0.0003,
        ),
        sources=(_source("A"), _source("B")),
        cross_validation_folds=(("A",), ("B",)),
        qualification_sequence="Q-new",
        test_sequence="T",
    )

    assert contract.architecture.pretrained_visual_weights
    assert contract.architecture.image_normalization == "imagenet"
    assert contract.architecture.wide_context_scale == 12
    assert contract.training.batch_size == 64
    assert contract.training.learning_rate == 0.0003


def test_v13_training_rejects_scratch_batch_size() -> None:
    with pytest.raises(
        ValueError,
        match="verifier training policy must remain frozen",
    ):
        BallReacquisitionVerifierTraining(
            training_strategy=(
                "pretrained_full_finetune_balanced_binary_cross_entropy"
            ),
            batch_size=128,
            learning_rate=0.0003,
        )
