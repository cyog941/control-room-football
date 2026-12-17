"""Neural verifier for ambiguous ball reacquisition candidates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Self, cast

import cv2
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor, nn
from torch.utils.data import Dataset
from torchvision.models import (  # pyright: ignore[reportMissingTypeStubs]
    mobilenet_v3_small,
)

from control_room_vision.assets import sha256_file
from control_room_vision.ball_reacquisition_dataset import (
    BallReacquisitionCrop,
    BallReacquisitionExample,
    BallReacquisitionSequenceManifest,
)
from control_room_vision.ball_reacquisition_verifier import (
    BallReacquisitionVerifierArchitecture,
)


class ScalarNormalization(BaseModel):
    """Training-fold statistics for the six causal scalar features."""

    model_config = ConfigDict(frozen=True)

    mean: tuple[float, float, float, float, float, float]
    standard_deviation: tuple[
        float,
        float,
        float,
        float,
        float,
        float,
    ]

    @model_validator(mode="after")
    def validate_standard_deviation(self) -> Self:
        if any(value <= 0 for value in self.standard_deviation):
            raise ValueError("feature standard deviations must be positive")
        return self

    def normalize(
        self,
        values: Sequence[float],
    ) -> tuple[float, float, float, float, float, float]:
        """Apply training-only z-score statistics in frozen feature order."""

        if len(values) != 6:
            raise ValueError("normalization requires six scalar features")
        normalized = tuple(
            (float(value) - mean) / standard_deviation
            for value, mean, standard_deviation in zip(
                values,
                self.mean,
                self.standard_deviation,
                strict=True,
            )
        )
        return (
            normalized[0],
            normalized[1],
            normalized[2],
            normalized[3],
            normalized[4],
            normalized[5],
        )


def fit_scalar_normalization(
    rows: Sequence[Sequence[float]],
) -> ScalarNormalization:
    """Fit population statistics only from the caller's training fold."""

    if not rows:
        raise ValueError("cannot normalize an empty training fold")
    values = np.asarray(rows, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError("normalization requires six scalar features")
    mean = values.mean(axis=0)
    standard_deviation = values.std(axis=0)
    standard_deviation[standard_deviation < 1e-9] = 1
    return ScalarNormalization(
        mean=(
            float(mean[0]),
            float(mean[1]),
            float(mean[2]),
            float(mean[3]),
            float(mean[4]),
            float(mean[5]),
        ),
        standard_deviation=(
            float(standard_deviation[0]),
            float(standard_deviation[1]),
            float(standard_deviation[2]),
            float(standard_deviation[3]),
            float(standard_deviation[4]),
            float(standard_deviation[5]),
        ),
    )


class BallReacquisitionVerifierNetwork(nn.Module):
    """Compact image-plus-motion classifier with a frozen visual design."""

    def __init__(
        self,
        architecture: BallReacquisitionVerifierArchitecture,
        *,
        pretrained_state_dict: Mapping[str, Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        if architecture.visual_encoder == "scratch_cnn":
            if pretrained_state_dict is not None:
                raise ValueError(
                    "scratch verifier cannot load pretrained state"
                )
            first, second, visual_features = (
                architecture.convolution_channels
            )
            self.visual_encoder = nn.Sequential(
                nn.Conv2d(3, first, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.MaxPool2d(kernel_size=2),
                nn.Conv2d(first, second, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.MaxPool2d(kernel_size=2),
                nn.Conv2d(
                    second,
                    visual_features,
                    kernel_size=3,
                    padding=1,
                ),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(output_size=1),
            )
            classifier_visual_features = visual_features
        else:
            if pretrained_state_dict is None:
                raise ValueError(
                    "pretrained verifier requires the frozen visual state"
                )
            mobilenet = mobilenet_v3_small(weights=None)
            mobilenet.load_state_dict(pretrained_state_dict, strict=True)
            self.visual_encoder = nn.Sequential(
                mobilenet.features,
                mobilenet.avgpool,
            )
            first_classifier = cast(nn.Linear, mobilenet.classifier[0])
            visual_features = first_classifier.in_features
            classifier_visual_features = visual_features * 2
        self.classifier = nn.Sequential(
            nn.Linear(
                classifier_visual_features
                + architecture.scalar_feature_count,
                architecture.hidden_features,
            ),
            nn.SiLU(),
            nn.Dropout(architecture.dropout),
            nn.Linear(architecture.hidden_features, 1),
        )

    def forward(self, images: Tensor, scalar_features: Tensor) -> Tensor:
        """Return one uncalibrated truth logit for each detector proposal."""

        crop_size = self.architecture.crop_size_px
        expected_channels = (
            6
            if self.architecture.visual_encoder
            == "mobilenet_v3_small_dual_scale"
            else 3
        )
        if images.ndim != 4 or images.shape[1:] != (
            expected_channels,
            crop_size,
            crop_size,
        ):
            description = (
                "dual RGB crops"
                if expected_channels == 6
                else "RGB crops"
            )
            raise ValueError(
                f"verifier images must be {description} "
                "with frozen dimensions"
            )
        if (
            scalar_features.ndim != 2
            or scalar_features.shape[1]
            != self.architecture.scalar_feature_count
        ):
            raise ValueError("verifier requires six scalar features")
        if images.shape[0] != scalar_features.shape[0]:
            raise ValueError("image and scalar batches must have equal length")
        if expected_channels == 6:
            batch_size = int(images.shape[0])
            encoded = self.visual_encoder(
                torch.cat((images[:, :3], images[:, 3:]), dim=0)
            ).flatten(start_dim=1)
            close_visual = encoded[:batch_size]
            wide_visual = encoded[batch_size:]
            visual = torch.cat((close_visual, wide_visual), dim=1)
        else:
            visual = self.visual_encoder(images).flatten(start_dim=1)
        combined = torch.cat((visual, scalar_features), dim=1)
        return self.classifier(combined).squeeze(1)


def load_pretrained_visual_state(
    architecture: BallReacquisitionVerifierArchitecture,
    *,
    repository_root: Path,
) -> Mapping[str, Tensor] | None:
    """Load only the hash-bound upstream state required by the architecture."""

    if not architecture.pretrained_visual_weights:
        return None
    declared_path = architecture.pretrained_visual_weights_path
    expected_sha256 = architecture.pretrained_visual_weights_sha256
    if declared_path is None or expected_sha256 is None:
        raise ValueError("pretrained visual weight lineage is incomplete")
    path = Path(declared_path)
    resolved = path if path.is_absolute() else repository_root / path
    if not resolved.is_file():
        raise FileNotFoundError(f"pretrained visual weights missing: {resolved}")
    if sha256_file(resolved) != expected_sha256:
        raise ValueError("pretrained visual weights hash differs")
    state = torch.load(  # pyright: ignore[reportUnknownMemberType]
        resolved,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(state, Mapping):
        raise ValueError("pretrained visual weights are not a state mapping")
    return cast(Mapping[str, Tensor], state)


class BallReacquisitionTensorDataset(
    Dataset[tuple[Tensor, Tensor, Tensor]]
):
    """Load licensed source crops on demand without copying match frames."""

    def __init__(
        self,
        *,
        manifests: tuple[BallReacquisitionSequenceManifest, ...],
        repository_root: Path,
        normalization: ScalarNormalization,
        crop_size_px: int,
        image_normalization: Literal[
            "unit_interval",
            "imagenet",
        ] = "unit_interval",
        augment: bool,
        cache_images: bool = False,
        reacquisition_only: bool = False,
        horizontal_flip_probability: float = 0.5,
        brightness_jitter: float = 0.1,
        contrast_jitter: float = 0.1,
    ) -> None:
        if crop_size_px <= 0:
            raise ValueError("crop size must be positive")
        if not 0 <= horizontal_flip_probability <= 1:
            raise ValueError("flip probability must be between zero and one")
        if brightness_jitter < 0 or contrast_jitter < 0:
            raise ValueError("image jitter must be non-negative")
        self.normalization = normalization
        self.crop_size_px = crop_size_px
        self.image_normalization = image_normalization
        self.augment = augment
        self.cache_images = cache_images
        self._image_cache: dict[int, Tensor] = {}
        self.horizontal_flip_probability = horizontal_flip_probability
        self.brightness_jitter = brightness_jitter
        self.contrast_jitter = contrast_jitter
        items: list[tuple[Path, BallReacquisitionExample]] = []
        for manifest in manifests:
            declared_root = Path(manifest.frames_root)
            frames_root = (
                declared_root
                if declared_root.is_absolute()
                else repository_root / declared_root
            )
            items.extend(
                (frames_root, example)
                for example in manifest.examples
                if not reacquisition_only or example.reacquisition_event
            )
        self.items = tuple(items)

    def __len__(self) -> int:
        return len(self.items)

    def _augment(self, image: Tensor) -> Tensor:
        if (
            torch.rand(()).item()
            < self.horizontal_flip_probability
        ):
            image = image.flip(dims=(2,))
        if self.brightness_jitter:
            brightness = 1 + (
                (torch.rand(()).item() * 2 - 1)
                * self.brightness_jitter
            )
            image = image * brightness
        if self.contrast_jitter:
            contrast = 1 + (
                (torch.rand(()).item() * 2 - 1)
                * self.contrast_jitter
            )
            channel_mean = image.mean(dim=(1, 2), keepdim=True)
            image = channel_mean + ((image - channel_mean) * contrast)
        return image.clamp(0, 1)

    def _crop_tensor(
        self,
        image: np.ndarray,
        *,
        crop: BallReacquisitionCrop,
    ) -> Tensor:
        contextual = image[
            crop.y_min : crop.y_max,
            crop.x_min : crop.x_max,
        ]
        resized = cv2.resize(
            contextual,
            (self.crop_size_px, self.crop_size_px),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(  # pyright: ignore[reportUnknownMemberType]
            np.ascontiguousarray(rgb.transpose(2, 0, 1))
        )

    def _normalize_image(self, image: Tensor) -> Tensor:
        image = image.to(dtype=torch.float32).div(255)
        if self.augment:
            image = self._augment(image)
        if self.image_normalization == "imagenet":
            channel_count = int(image.shape[0])
            if channel_count not in {3, 6}:
                raise ValueError("ImageNet normalization requires RGB crops")
            repeats = channel_count // 3
            mean = torch.tensor(
                [0.485, 0.456, 0.406] * repeats,
                dtype=image.dtype,
            ).view(channel_count, 1, 1)
            standard_deviation = torch.tensor(
                [0.229, 0.224, 0.225] * repeats,
                dtype=image.dtype,
            ).view(channel_count, 1, 1)
            image = (image - mean) / standard_deviation
        return image

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        frames_root, example = self.items[index]
        image_tensor = self._image_cache.get(index)
        if image_tensor is None:
            frame_path = (
                frames_root / f"{example.source_frame_index:06d}.jpg"
            )
            image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(
                    f"could not read source frame: {frame_path}"
                )
            crops = [self._crop_tensor(image, crop=example.crop)]
            if (
                self.image_normalization == "imagenet"
                and example.wide_crop is not None
            ):
                crops.append(
                    self._crop_tensor(image, crop=example.wide_crop)
                )
            image_tensor = torch.cat(crops, dim=0)
            if self.image_normalization == "imagenet" and len(crops) != 2:
                raise ValueError(
                    "pretrained verifier requires close and wide crops"
                )
            if self.cache_images:
                self._image_cache[index] = image_tensor
        image_tensor = self._normalize_image(image_tensor)
        scalar_tensor = torch.tensor(
            self.normalization.normalize(example.features.as_tuple()),
            dtype=torch.float32,
        )
        label_tensor = torch.tensor(
            float(example.label),
            dtype=torch.float32,
        )
        return image_tensor, scalar_tensor, label_tensor
