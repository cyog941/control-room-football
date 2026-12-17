"""Perspective-aware fusion for complementary ball verifiers."""

from __future__ import annotations

from dataclasses import dataclass
from math import log, sqrt
from typing import Literal, Self, cast

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor, nn
from torch.nn import functional as F

from control_room_vision.ball_reacquisition_training import (
    BinaryClassificationMetrics,
    binary_classification_metrics,
)
from control_room_vision.contracts import BoundingBox

FUSION_FEATURE_NAMES = (
    "scratch_logit",
    "pretrained_logit",
    "log_normalized_candidate_area",
    "normalized_image_y",
    "perspective_interaction",
    "absolute_log_aspect_ratio",
)


class BallReacquisitionFusionModel(BaseModel):
    """Immutable base for fusion inputs and evidence."""

    model_config = ConfigDict(frozen=True)


class BallReacquisitionFusionFeatures(BallReacquisitionFusionModel):
    """Six auditable inputs to the linear fusion layer."""

    scratch_logit: float
    pretrained_logit: float
    log_normalized_candidate_area: float
    normalized_image_y: float = Field(ge=0, le=1)
    perspective_interaction: float
    absolute_log_aspect_ratio: float = Field(ge=0)

    def as_tuple(self) -> tuple[
        float,
        float,
        float,
        float,
        float,
        float,
    ]:
        """Return features in the frozen model order."""

        return (
            self.scratch_logit,
            self.pretrained_logit,
            self.log_normalized_candidate_area,
            self.normalized_image_y,
            self.perspective_interaction,
            self.absolute_log_aspect_ratio,
        )


class BallReacquisitionFusionRow(BallReacquisitionFusionModel):
    """One match-identified fusion example."""

    sequence: str = Field(min_length=1)
    source_frame_index: int = Field(ge=1)
    scratch_probability: float = Field(ge=0, le=1)
    pretrained_probability: float = Field(ge=0, le=1)
    features: BallReacquisitionFusionFeatures
    label: Literal[0, 1]


class FusionNormalization(BallReacquisitionFusionModel):
    """Training-fold-only standardization for the six fusion features."""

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
            raise ValueError(
                "fusion feature standard deviations must be positive"
            )
        return self

    def normalize(
        self,
        values: tuple[float, float, float, float, float, float],
    ) -> tuple[float, float, float, float, float, float]:
        """Apply training-fold statistics in frozen feature order."""

        normalized = tuple(
            (value - mean) / standard_deviation
            for value, mean, standard_deviation in zip(
                values,
                self.mean,
                self.standard_deviation,
                strict=True,
            )
        )
        return cast(
            tuple[float, float, float, float, float, float],
            normalized,
        )


class BallReacquisitionFusionFoldPredictions(
    BallReacquisitionFusionModel
):
    """One fusion model's predictions on match-held-out rows."""

    fold_index: int = Field(ge=0)
    training_sequences: tuple[str, ...] = Field(min_length=1)
    held_out_sequences: tuple[str, ...] = Field(min_length=1)
    probabilities: tuple[float, ...] = Field(min_length=1)
    labels: tuple[Literal[0, 1], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_fold(self) -> Self:
        if set(self.training_sequences) & set(self.held_out_sequences):
            raise ValueError("fusion fold contains sequence leakage")
        if len(self.probabilities) != len(self.labels):
            raise ValueError(
                "fusion fold probabilities and labels differ in length"
            )
        if any(not 0 <= value <= 1 for value in self.probabilities):
            raise ValueError(
                "fusion fold probabilities must be between zero and one"
            )
        return self


class BallReacquisitionFusionThresholdScore(
    BallReacquisitionFusionModel
):
    """Pooled and every-fold metrics at one decision threshold."""

    threshold: float = Field(ge=0, le=1)
    pooled: BinaryClassificationMetrics
    folds: tuple[BinaryClassificationMetrics, ...] = Field(min_length=1)


class BallReacquisitionFusionNetwork(nn.Module):
    """One linear logit over the six standardized fusion features."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(len(FUSION_FEATURE_NAMES), 1)

    def forward(self, features: Tensor) -> Tensor:
        """Return one uncalibrated fusion logit per row."""

        if (
            features.ndim != 2
            or features.shape[1] != len(FUSION_FEATURE_NAMES)
        ):
            raise ValueError("fusion model requires six input features")
        return self.linear(features).squeeze(1)


@dataclass(frozen=True)
class TrainedBallReacquisitionFusion:
    """In-memory deterministic fusion result."""

    model: BallReacquisitionFusionNetwork
    normalization: FusionNormalization
    final_loss: float
    training_example_count: int
    positive_example_count: int
    negative_example_count: int


def _logit(probability: float) -> float:
    clipped = min(max(probability, 0.0001), 0.9999)
    return log(clipped / (1 - clipped))


def build_fusion_row(
    *,
    sequence: str,
    source_frame_index: int,
    scratch_probability: float,
    pretrained_probability: float,
    candidate_box: BoundingBox,
    frame_width: int,
    frame_height: int,
    label: Literal[0, 1],
) -> BallReacquisitionFusionRow:
    """Build the frozen perspective-aware feature vector."""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("fusion frame dimensions must be positive")
    width = max(candidate_box.x_max - candidate_box.x_min, 1e-9)
    height = max(candidate_box.y_max - candidate_box.y_min, 1e-9)
    normalized_area = (width * height) / (frame_width * frame_height)
    log_area = log(max(normalized_area, 1e-9))
    image_y = (
        (candidate_box.y_min + candidate_box.y_max) / 2
    ) / frame_height
    scratch_logit = _logit(scratch_probability)
    pretrained_logit = _logit(pretrained_probability)
    return BallReacquisitionFusionRow(
        sequence=sequence,
        source_frame_index=source_frame_index,
        scratch_probability=scratch_probability,
        pretrained_probability=pretrained_probability,
        features=BallReacquisitionFusionFeatures(
            scratch_logit=scratch_logit,
            pretrained_logit=pretrained_logit,
            log_normalized_candidate_area=log_area,
            normalized_image_y=image_y,
            perspective_interaction=log_area * image_y,
            absolute_log_aspect_ratio=abs(log(width / height)),
        ),
        label=label,
    )


def fit_fusion_normalization(
    rows: tuple[BallReacquisitionFusionRow, ...],
) -> FusionNormalization:
    """Fit population statistics only from explicitly supplied rows."""

    if not rows:
        raise ValueError("cannot normalize empty fusion rows")
    columns = tuple(
        tuple(row.features.as_tuple()[index] for row in rows)
        for index in range(len(FUSION_FEATURE_NAMES))
    )
    means = tuple(sum(column) / len(column) for column in columns)
    deviations = tuple(
        sqrt(
            sum((value - mean) ** 2 for value in column) / len(column)
        )
        for column, mean in zip(columns, means, strict=True)
    )
    safe_deviations = tuple(
        value if value >= 1e-9 else 1.0 for value in deviations
    )
    return FusionNormalization(
        mean=cast(
            tuple[float, float, float, float, float, float],
            means,
        ),
        standard_deviation=cast(
            tuple[float, float, float, float, float, float],
            safe_deviations,
        ),
    )


def _feature_tensor(
    rows: tuple[BallReacquisitionFusionRow, ...],
    normalization: FusionNormalization,
) -> Tensor:
    return torch.tensor(
        [
            normalization.normalize(row.features.as_tuple())
            for row in rows
        ],
        dtype=torch.float64,
    )


def train_fusion_model(
    *,
    rows: tuple[BallReacquisitionFusionRow, ...],
    seed: int = 41,
    l2_penalty: float = 0.1,
) -> TrainedBallReacquisitionFusion:
    """Fit the deterministic seven-parameter fusion model."""

    if not rows:
        raise ValueError("fusion training requires rows")
    if l2_penalty < 0:
        raise ValueError("fusion L2 penalty must be non-negative")
    positives = sum(row.label for row in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        raise ValueError("fusion training requires both classes")
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
    normalization = fit_fusion_normalization(rows)
    features = _feature_tensor(rows, normalization)
    labels = torch.tensor(
        [float(row.label) for row in rows],
        dtype=torch.float64,
    )
    model = BallReacquisitionFusionNetwork().to(dtype=torch.float64)
    positive_weight = torch.tensor(
        negatives / positives,
        dtype=torch.float64,
    )
    optimizer = torch.optim.LBFGS(  # pyright: ignore[reportUnknownMemberType]
        model.parameters(),
        max_iter=200,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        logits = model(features)
        data_loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=positive_weight,
        )
        penalty = l2_penalty * model.linear.weight.square().sum()
        loss = data_loss + penalty
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        return loss

    optimizer.step(closure)  # pyright: ignore[reportUnknownMemberType]
    model.eval()
    with torch.no_grad():
        logits = model(features)
        data_loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=positive_weight,
        )
        penalty = l2_penalty * model.linear.weight.square().sum()
        final_loss = float((data_loss + penalty).item())
    return TrainedBallReacquisitionFusion(
        model=model,
        normalization=normalization,
        final_loss=final_loss,
        training_example_count=len(rows),
        positive_example_count=positives,
        negative_example_count=negatives,
    )


def predict_fusion_probabilities(
    *,
    trained: TrainedBallReacquisitionFusion,
    rows: tuple[BallReacquisitionFusionRow, ...],
) -> tuple[float, ...]:
    """Predict probabilities using frozen training-fold normalization."""

    if not rows:
        return ()
    features = _feature_tensor(rows, trained.normalization)
    trained.model.eval()
    with torch.no_grad():
        values = cast(
            list[float],
            torch.sigmoid(  # pyright: ignore[reportUnknownMemberType]
                trained.model(features)
            ).tolist(),
        )
    return tuple(float(value) for value in values)


def score_fusion_threshold(
    *,
    folds: tuple[BallReacquisitionFusionFoldPredictions, ...],
    threshold: float,
) -> BallReacquisitionFusionThresholdScore:
    """Score one threshold on every fold and pooled predictions."""

    if not folds:
        raise ValueError("fusion threshold scoring requires folds")
    metrics = tuple(
        binary_classification_metrics(
            probabilities=fold.probabilities,
            labels=fold.labels,
            threshold=threshold,
        )
        for fold in folds
    )
    pooled_probabilities = tuple(
        probability
        for fold in folds
        for probability in fold.probabilities
    )
    pooled_labels = cast(
        tuple[Literal[0, 1], ...],
        tuple(label for fold in folds for label in fold.labels),
    )
    return BallReacquisitionFusionThresholdScore(
        threshold=threshold,
        pooled=binary_classification_metrics(
            probabilities=pooled_probabilities,
            labels=pooled_labels,
            threshold=threshold,
        ),
        folds=metrics,
    )


def select_fusion_threshold(
    *,
    folds: tuple[BallReacquisitionFusionFoldPredictions, ...],
    thresholds: tuple[float, ...],
    minimum_precision: float,
    minimum_recall: float,
) -> BallReacquisitionFusionThresholdScore:
    """Select only a threshold passing pooled and every-fold gates."""

    scores = tuple(
        score_fusion_threshold(folds=folds, threshold=threshold)
        for threshold in thresholds
    )
    passing = tuple(
        score
        for score in scores
        if score.pooled.precision >= minimum_precision
        and score.pooled.recall >= minimum_recall
        and all(
            fold.precision >= minimum_precision
            and fold.recall >= minimum_recall
            for fold in score.folds
        )
    )
    if not passing:
        raise ValueError("no fusion threshold passes every fold")
    return max(
        passing,
        key=lambda score: (
            min(fold.recall for fold in score.folds),
            score.pooled.f1,
            min(fold.precision for fold in score.folds),
            score.pooled.precision,
            score.threshold,
        ),
    )
