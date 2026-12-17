from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from control_room_vision.ball_reacquisition_dataset import (
    build_ball_reacquisition_examples,
    build_ball_reacquisition_manifest,
)
from control_room_vision.ball_reacquisition_model import (
    BallReacquisitionTensorDataset,
    BallReacquisitionVerifierNetwork,
    ScalarNormalization,
    fit_scalar_normalization,
)
from control_room_vision.ball_reacquisition_verifier import (
    BallReacquisitionVerifierArchitecture,
)
from control_room_vision.ball_tracking import BallTemporalConfig
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)
from torchvision.models import mobilenet_v3_small


def _candidate(x: float, y: float, confidence: float) -> ImageDetection:
    return ImageDetection(
        object_class=ObjectClass.BALL,
        confidence=confidence,
        box=BoundingBox(
            x_min=x - 4,
            y_min=y - 4,
            x_max=x + 4,
            y_max=y + 4,
        ),
    )


def _config() -> BallTemporalConfig:
    return BallTemporalConfig(
        activation_threshold=0.1,
        continuation_threshold=0.001,
        maximum_displacement_px_per_sample=80,
        nominal_frame_step=5,
        maximum_gap_samples=1,
        continuity_weight=1,
        use_velocity=True,
    )


def _pretrained_architecture() -> BallReacquisitionVerifierArchitecture:
    return BallReacquisitionVerifierArchitecture(
        visual_encoder="mobilenet_v3_small_dual_scale",
        image_normalization="imagenet",
        wide_minimum_context_px=128,
        wide_context_scale=12,
        pretrained_visual_weights=True,
        pretrained_visual_weights_path="mobilenet.pth",
        pretrained_visual_weights_sha256="1" * 64,
        pretrained_visual_weights_url="https://download.pytorch.org/model",
        fine_tuning_policy="pretrained_all_layers_trainable",
    )


def test_owned_verifier_outputs_one_logit_per_candidate() -> None:
    torch.manual_seed(7)
    model = BallReacquisitionVerifierNetwork(
        BallReacquisitionVerifierArchitecture()
    )

    logits = model(
        torch.rand(3, 3, 96, 96),
        torch.rand(3, 6),
    )

    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_pretrained_dual_scale_verifier_outputs_one_logit_per_candidate() -> None:
    torch.manual_seed(7)
    pretrained = mobilenet_v3_small(weights=None).state_dict()
    model = BallReacquisitionVerifierNetwork(
        _pretrained_architecture(),
        pretrained_state_dict=pretrained,
    )

    logits = model(
        torch.rand(2, 6, 96, 96),
        torch.rand(2, 6),
    )

    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_pretrained_dual_scale_verifier_rejects_single_crop() -> None:
    model = BallReacquisitionVerifierNetwork(
        _pretrained_architecture(),
        pretrained_state_dict=mobilenet_v3_small(weights=None).state_dict(),
    )

    with pytest.raises(ValueError, match="dual RGB crops"):
        model(torch.rand(2, 3, 96, 96), torch.rand(2, 6))


def test_owned_verifier_rejects_wrong_feature_shape() -> None:
    model = BallReacquisitionVerifierNetwork(
        BallReacquisitionVerifierArchitecture()
    )

    with pytest.raises(ValueError, match="six scalar features"):
        model(torch.rand(2, 3, 96, 96), torch.rand(2, 5))


def test_scalar_normalization_uses_population_statistics() -> None:
    normalization = fit_scalar_normalization(
        (
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
            (3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
        )
    )

    assert normalization.mean == (2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
    assert normalization.standard_deviation == (1.0,) * 6
    assert normalization.normalize((3, 4, 5, 6, 7, 8)) == (1.0,) * 6


def test_tensor_dataset_loads_rgb_crop_and_scalar_features(
    tmp_path: Path,
) -> None:
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    image = np.zeros((96, 160, 3), dtype=np.uint8)
    image[:64, :64] = (10, 20, 30)
    assert cv2.imwrite(str(frames_root / "000001.jpg"), image)
    examples = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={0: (_candidate(4, 4, 0.9),)},
        truth_by_frame={0: ()},
        temporal_config=_config(),
        frame_width=160,
        frame_height=96,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
    )
    manifest = build_ball_reacquisition_manifest(
        experiment_contract_sha256="a" * 64,
        sequence="SNGS-test",
        frames_root=str(frames_root),
        frame_width=160,
        frame_height=96,
        examples=examples,
    )
    normalization = ScalarNormalization(
        mean=(0, 0, 0, 0, 0, 0),
        standard_deviation=(1, 1, 1, 1, 1, 1),
    )
    dataset = BallReacquisitionTensorDataset(
        manifests=(manifest,),
        repository_root=tmp_path,
        normalization=normalization,
        crop_size_px=96,
        augment=False,
    )

    crop, features, label = dataset[0]

    assert crop.shape == (3, 96, 96)
    assert crop.dtype is torch.float32
    assert torch.allclose(
        crop[:, 20, 20],
        torch.tensor([30, 20, 10], dtype=torch.float32) / 255,
        atol=0.02,
    )
    assert tuple(features.tolist()) == pytest.approx(
        examples[0].features.as_tuple()
    )
    assert label.item() == 0


def test_tensor_dataset_can_cache_source_crops_in_memory(
    tmp_path: Path,
) -> None:
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    frame_path = frames_root / "000001.jpg"
    assert cv2.imwrite(
        str(frame_path),
        np.zeros((96, 160, 3), dtype=np.uint8),
    )
    examples = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={0: (_candidate(40, 40, 0.9),)},
        truth_by_frame={0: ()},
        temporal_config=_config(),
        frame_width=160,
        frame_height=96,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
    )
    manifest = build_ball_reacquisition_manifest(
        experiment_contract_sha256="a" * 64,
        sequence="SNGS-test",
        frames_root=str(frames_root),
        frame_width=160,
        frame_height=96,
        examples=examples,
    )
    dataset = BallReacquisitionTensorDataset(
        manifests=(manifest,),
        repository_root=tmp_path,
        normalization=ScalarNormalization(
            mean=(0, 0, 0, 0, 0, 0),
            standard_deviation=(1, 1, 1, 1, 1, 1),
        ),
        crop_size_px=96,
        augment=False,
        cache_images=True,
    )

    first = dataset[0][0]
    frame_path.unlink()
    second = dataset[0][0]

    assert torch.equal(first, second)


def test_tensor_dataset_loads_dual_crops_with_imagenet_normalization(
    tmp_path: Path,
) -> None:
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    image = np.full((160, 160, 3), (10, 20, 30), dtype=np.uint8)
    assert cv2.imwrite(str(frames_root / "000001.jpg"), image)
    examples = build_ball_reacquisition_examples(
        sequence="SNGS-test",
        candidates_by_frame={0: (_candidate(80, 80, 0.9),)},
        truth_by_frame={0: ()},
        temporal_config=_config(),
        frame_width=160,
        frame_height=160,
        candidate_confidence_floor=0.05,
        maximum_center_error_px=25,
        minimum_context_px=64,
        context_scale=6,
        wide_minimum_context_px=128,
        wide_context_scale=12,
    )
    manifest = build_ball_reacquisition_manifest(
        experiment_id="ball-reacquisition-verifier-v13",
        experiment_contract_sha256="a" * 64,
        sequence="SNGS-test",
        frames_root=str(frames_root),
        frame_width=160,
        frame_height=160,
        examples=examples,
    )
    dataset = BallReacquisitionTensorDataset(
        manifests=(manifest,),
        repository_root=tmp_path,
        normalization=ScalarNormalization(
            mean=(0, 0, 0, 0, 0, 0),
            standard_deviation=(1, 1, 1, 1, 1, 1),
        ),
        crop_size_px=96,
        image_normalization="imagenet",
        augment=False,
    )

    crops, _, _ = dataset[0]

    assert crops.shape == (6, 96, 96)
    expected_rgb = torch.tensor([30, 20, 10], dtype=torch.float32) / 255
    expected = (
        expected_rgb - torch.tensor([0.485, 0.456, 0.406])
    ) / torch.tensor([0.229, 0.224, 0.225])
    assert torch.allclose(crops[:3, 20, 20], expected, atol=0.02)
    assert torch.allclose(crops[3:, 20, 20], expected, atol=0.02)

    scratch_dataset = BallReacquisitionTensorDataset(
        manifests=(manifest,),
        repository_root=tmp_path,
        normalization=ScalarNormalization(
            mean=(0, 0, 0, 0, 0, 0),
            standard_deviation=(1, 1, 1, 1, 1, 1),
        ),
        crop_size_px=96,
        image_normalization="unit_interval",
        augment=False,
    )

    scratch_crop, _, _ = scratch_dataset[0]

    assert scratch_crop.shape == (3, 96, 96)
