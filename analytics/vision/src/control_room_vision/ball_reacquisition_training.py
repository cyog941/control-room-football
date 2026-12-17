"""Leakage-safe training and threshold selection for the owned verifier."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self, cast

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor, nn
from torch.utils.data import DataLoader

from control_room_vision.ball_reacquisition_dataset import (
    BallReacquisitionSequenceManifest,
)
from control_room_vision.ball_reacquisition_model import (
    BallReacquisitionTensorDataset,
    BallReacquisitionVerifierNetwork,
    ScalarNormalization,
    fit_scalar_normalization,
    load_pretrained_visual_state,
)
from control_room_vision.ball_reacquisition_verifier import (
    BallReacquisitionVerifierArchitecture,
)


class BallReacquisitionTrainingModel(BaseModel):
    """Immutable base for neural-verifier development evidence."""

    model_config = ConfigDict(frozen=True)


class BinaryClassificationMetrics(BallReacquisitionTrainingModel):
    """Candidate-level decision metrics at one frozen threshold."""

    threshold: float = Field(ge=0, le=1)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    true_negatives: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)


class BallReacquisitionFoldPredictions(BallReacquisitionTrainingModel):
    """Out-of-fold probabilities from one match-held-out model."""

    fold_index: int = Field(ge=0)
    held_out_sequences: tuple[str, ...] = Field(min_length=1)
    probabilities: tuple[float, ...] = Field(min_length=1)
    labels: tuple[Literal[0, 1], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_predictions(self) -> Self:
        if len(self.probabilities) != len(self.labels):
            raise ValueError("fold probabilities and labels differ in length")
        if any(not 0 <= value <= 1 for value in self.probabilities):
            raise ValueError("fold probabilities must be between zero and one")
        return self


class BallReacquisitionThresholdScore(BallReacquisitionTrainingModel):
    """Pooled and per-fold metrics for one candidate decision threshold."""

    threshold: float = Field(ge=0, le=1)
    pooled: BinaryClassificationMetrics
    folds: tuple[BinaryClassificationMetrics, ...] = Field(min_length=1)


@dataclass(frozen=True)
class TrainedBallReacquisitionFold:
    """In-memory fold result plus out-of-fold event predictions."""

    model: BallReacquisitionVerifierNetwork
    normalization: ScalarNormalization
    best_epoch: int
    best_validation_loss: float
    probabilities: tuple[float, ...]
    labels: tuple[Literal[0, 1], ...]
    training_example_count: int
    validation_example_count: int


@dataclass(frozen=True)
class TrainedFinalBallReacquisitionVerifier:
    """Final development-only model fitted for the frozen epoch count."""

    model: BallReacquisitionVerifierNetwork
    normalization: ScalarNormalization
    epochs_completed: int
    training_losses: tuple[float, ...]
    training_example_count: int
    positive_example_count: int
    negative_example_count: int


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]


def _validation_loss(
    *,
    model: BallReacquisitionVerifierNetwork,
    loader: DataLoader[tuple[Tensor, Tensor, Tensor]],
    device: torch.device,
    criterion: nn.BCEWithLogitsLoss,
) -> float:
    total_loss = 0.0
    example_count = 0
    model.eval()
    with torch.no_grad():
        for images, features, labels in loader:
            images = images.to(device)
            features = features.to(device)
            labels = labels.to(device)
            logits = model(images, features)
            total_loss += float(criterion(logits, labels).item())
            example_count += int(labels.shape[0])
    if not example_count:
        raise ValueError("validation fold contains no examples")
    return total_loss / example_count


def train_ball_reacquisition_fold(
    *,
    training_manifests: tuple[BallReacquisitionSequenceManifest, ...],
    validation_manifests: tuple[BallReacquisitionSequenceManifest, ...],
    architecture: BallReacquisitionVerifierArchitecture,
    repository_root: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    horizontal_flip_probability: float,
    brightness_jitter: float,
    contrast_jitter: float,
    progress: Callable[[int, float], None] | None = None,
) -> TrainedBallReacquisitionFold:
    """Train one fold and return predictions only for held-out failure events."""

    if not training_manifests or not validation_manifests:
        raise ValueError("training and validation manifests are required")
    if epochs <= 0 or patience <= 0 or batch_size <= 0:
        raise ValueError("training schedule values must be positive")
    training_examples = tuple(
        example
        for manifest in training_manifests
        for example in manifest.examples
    )
    if not training_examples:
        raise ValueError("training fold contains no examples")
    positives = sum(example.label for example in training_examples)
    negatives = len(training_examples) - positives
    if not positives or not negatives:
        raise ValueError("training fold requires both candidate classes")
    normalization = fit_scalar_normalization(
        tuple(example.features.as_tuple() for example in training_examples)
    )
    training_dataset = BallReacquisitionTensorDataset(
        manifests=training_manifests,
        repository_root=repository_root,
        normalization=normalization,
        crop_size_px=architecture.crop_size_px,
        image_normalization=architecture.image_normalization,
        augment=True,
        cache_images=True,
        horizontal_flip_probability=horizontal_flip_probability,
        brightness_jitter=brightness_jitter,
        contrast_jitter=contrast_jitter,
    )
    validation_dataset = BallReacquisitionTensorDataset(
        manifests=validation_manifests,
        repository_root=repository_root,
        normalization=normalization,
        crop_size_px=architecture.crop_size_px,
        image_normalization=architecture.image_normalization,
        augment=False,
        cache_images=True,
    )
    validation_event_flags = tuple(
        example.reacquisition_event
        for _, example in validation_dataset.items
    )
    if not any(validation_event_flags):
        raise ValueError("validation fold contains no reacquisition events")

    _seed_everything(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    training_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    model = BallReacquisitionVerifierNetwork(
        architecture,
        pretrained_state_dict=load_pretrained_visual_state(
            architecture,
            repository_root=repository_root,
        ),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    positive_weight = torch.tensor(
        negatives / positives,
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    validation_labels = tuple(
        example.label for _, example in validation_dataset.items
    )
    validation_positives = sum(validation_labels)
    validation_negatives = len(validation_labels) - validation_positives
    if not validation_positives or not validation_negatives:
        raise ValueError("validation fold requires both candidate classes")
    validation_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            validation_negatives / validation_positives,
            dtype=torch.float32,
            device=device,
        ),
        reduction="sum",
    )
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    best_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for images, features, labels in training_loader:
            images = images.to(device)
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images, features), labels)
            loss.backward()
            optimizer.step()  # pyright: ignore[reportUnknownMemberType]
        validation_loss = _validation_loss(
            model=model,
            loader=validation_loader,
            device=device,
            criterion=validation_criterion,
        )
        if progress is not None:
            progress(epoch, validation_loss)
        if validation_loss < best_loss - 1e-8:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break
    if best_state is None:
        raise RuntimeError("fold training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    all_probabilities: list[float] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for images, features, labels in validation_loader:
            logits = model(images.to(device), features.to(device))
            probability_values = cast(
                list[float],
                torch.sigmoid(logits).cpu().tolist(),  # pyright: ignore[reportUnknownMemberType]
            )
            label_values = cast(
                list[float],
                labels.tolist(),  # pyright: ignore[reportUnknownMemberType]
            )
            all_probabilities.extend(probability_values)
            all_labels.extend(int(value) for value in label_values)
    event_probabilities = tuple(
        probability
        for probability, is_event in zip(
            all_probabilities,
            validation_event_flags,
            strict=True,
        )
        if is_event
    )
    event_labels = cast(
        tuple[Literal[0, 1], ...],
        tuple(
            label
            for label, is_event in zip(
                all_labels,
                validation_event_flags,
                strict=True,
            )
            if is_event
        ),
    )
    return TrainedBallReacquisitionFold(
        model=model,
        normalization=normalization,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        probabilities=event_probabilities,
        labels=event_labels,
        training_example_count=len(training_dataset),
        validation_example_count=len(validation_dataset),
    )


def train_final_ball_reacquisition_verifier(
    *,
    manifests: tuple[BallReacquisitionSequenceManifest, ...],
    architecture: BallReacquisitionVerifierArchitecture,
    repository_root: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    horizontal_flip_probability: float,
    brightness_jitter: float,
    contrast_jitter: float,
    progress: Callable[[int, float], None] | None = None,
) -> TrainedFinalBallReacquisitionVerifier:
    """Train once on every development example for an already-fixed schedule."""

    if not manifests:
        raise ValueError("final training manifests are required")
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("final training schedule values must be positive")
    examples = tuple(
        example for manifest in manifests for example in manifest.examples
    )
    if not examples:
        raise ValueError("final training contains no examples")
    positives = sum(example.label for example in examples)
    negatives = len(examples) - positives
    if not positives or not negatives:
        raise ValueError("final training requires both candidate classes")
    normalization = fit_scalar_normalization(
        tuple(example.features.as_tuple() for example in examples)
    )
    dataset = BallReacquisitionTensorDataset(
        manifests=manifests,
        repository_root=repository_root,
        normalization=normalization,
        crop_size_px=architecture.crop_size_px,
        image_normalization=architecture.image_normalization,
        augment=True,
        cache_images=True,
        horizontal_flip_probability=horizontal_flip_probability,
        brightness_jitter=brightness_jitter,
        contrast_jitter=contrast_jitter,
    )

    _seed_everything(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    model = BallReacquisitionVerifierNetwork(
        architecture,
        pretrained_state_dict=load_pretrained_visual_state(
            architecture,
            repository_root=repository_root,
        ),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            negatives / positives,
            dtype=torch.float32,
            device=device,
        )
    )
    training_losses: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        example_count = 0
        for images, features, labels in loader:
            images = images.to(device)
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images, features), labels)
            loss.backward()
            optimizer.step()  # pyright: ignore[reportUnknownMemberType]
            batch_count = int(labels.shape[0])
            total_loss += float(loss.item()) * batch_count
            example_count += batch_count
        if example_count != len(dataset):
            raise RuntimeError("final training did not consume every example")
        epoch_loss = total_loss / example_count
        training_losses.append(epoch_loss)
        if progress is not None:
            progress(epoch, epoch_loss)
    model.eval()
    return TrainedFinalBallReacquisitionVerifier(
        model=model,
        normalization=normalization,
        epochs_completed=epochs,
        training_losses=tuple(training_losses),
        training_example_count=len(dataset),
        positive_example_count=positives,
        negative_example_count=negatives,
    )


def binary_classification_metrics(
    *,
    probabilities: tuple[float, ...],
    labels: tuple[Literal[0, 1], ...],
    threshold: float,
) -> BinaryClassificationMetrics:
    """Score independent verifier decisions without hidden smoothing."""

    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels differ in length")
    if not probabilities:
        raise ValueError("classification metrics require examples")
    if not 0 <= threshold <= 1:
        raise ValueError("decision threshold must be between zero and one")
    decisions = tuple(value >= threshold for value in probabilities)
    true_positives = sum(
        decision and label == 1
        for decision, label in zip(decisions, labels, strict=True)
    )
    false_positives = sum(
        decision and label == 0
        for decision, label in zip(decisions, labels, strict=True)
    )
    false_negatives = sum(
        not decision and label == 1
        for decision, label in zip(decisions, labels, strict=True)
    )
    true_negatives = sum(
        not decision and label == 0
        for decision, label in zip(decisions, labels, strict=True)
    )
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )
    return BinaryClassificationMetrics(
        threshold=threshold,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        true_negatives=true_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def score_reacquisition_threshold(
    *,
    folds: tuple[BallReacquisitionFoldPredictions, ...],
    threshold: float,
) -> BallReacquisitionThresholdScore:
    """Score one threshold on every fold and pooled OOF predictions."""

    if not folds:
        raise ValueError("threshold scoring requires cross-validation folds")
    fold_metrics = tuple(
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
    return BallReacquisitionThresholdScore(
        threshold=threshold,
        pooled=binary_classification_metrics(
            probabilities=pooled_probabilities,
            labels=pooled_labels,
            threshold=threshold,
        ),
        folds=fold_metrics,
    )


def select_robust_reacquisition_threshold(
    *,
    folds: tuple[BallReacquisitionFoldPredictions, ...],
    thresholds: tuple[float, ...],
    minimum_precision: float,
    minimum_recall: float,
) -> BallReacquisitionThresholdScore:
    """Choose the strongest threshold only after every fold passes both gates."""

    scores = tuple(
        score_reacquisition_threshold(folds=folds, threshold=threshold)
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
        raise ValueError(
            "no threshold passes every cross-validation fold"
        )
    return max(
        passing,
        key=lambda score: (
            min(fold.recall for fold in score.folds),
            score.pooled.f1,
            min(fold.precision for fold in score.folds),
            score.pooled.recall,
            score.threshold,
        ),
    )
