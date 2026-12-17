"""Leakage-safe configuration and evidence for compact ball-detector training."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.assets import sha256_file


class BallTrainingModel(BaseModel):
    """Immutable base for training configuration and evidence."""

    model_config = ConfigDict(frozen=True)


class BallTrainingConfig(BallTrainingModel):
    """One reproducible training run that selects checkpoints on validation."""

    run_id: str = Field(min_length=1)
    dataset_yaml: Path
    dataset_manifest: Path
    pretrained_weights: Path
    output_root: Path
    architecture: str = Field(default="yolo26n-p2.yaml", min_length=1)
    initialization_mode: Literal[
        "architecture_transfer", "checkpoint_continue"
    ] = "architecture_transfer"
    epochs: int = Field(default=12, ge=1)
    patience: int = Field(default=5, ge=0)
    batch_size: int = Field(default=8, ge=1)
    image_size: int = Field(default=640, ge=64)
    device: Literal["mps", "cuda", "cpu"] = "mps"
    workers: int = Field(default=0, ge=0)
    seed: int = Field(default=41, ge=0)

    def model_source(self) -> Path | str:
        """Return the model definition that Ultralytics must instantiate."""

        if self.initialization_mode == "checkpoint_continue":
            return self.pretrained_weights
        return self.architecture

    @property
    def requires_architecture_transfer(self) -> bool:
        """Whether weights must be mapped onto a newly built architecture."""

        return self.initialization_mode == "architecture_transfer"

    def ultralytics_arguments(self) -> dict[str, object]:
        """Return the frozen training call without exposing the test split."""

        return {
            "data": str(self.dataset_yaml),
            "epochs": self.epochs,
            "batch": self.batch_size,
            "imgsz": self.image_size,
            "device": self.device,
            "workers": self.workers,
            "project": str(self.output_root),
            "name": self.run_id,
            "exist_ok": False,
            "optimizer": "AdamW",
            "lr0": 0.001,
            "lrf": 0.01,
            "weight_decay": 0.0005,
            "mosaic": 0.5,
            "translate": 0.2,
            "scale": 0.25,
            "fliplr": 0.5,
            "close_mosaic": 3,
            "warmup_epochs": 2.0,
            "patience": self.patience,
            "save_period": 1,
            "seed": self.seed,
            "deterministic": False,
            "cache": False,
            "plots": False,
            "val": True,
            "split": "val",
            "verbose": False,
        }


class BallValidationMetrics(BallTrainingModel):
    """Validation-only checkpoint-selection evidence."""

    epoch: int = Field(ge=1)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    map50: float = Field(ge=0, le=1)
    map50_95: float = Field(ge=0, le=1)


class BallTrainingEvidence(BallTrainingModel):
    """Machine-readable proof of one completed training run."""

    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    architecture: str = Field(min_length=1)
    initialization_mode: Literal[
        "architecture_transfer", "checkpoint_continue"
    ] = "architecture_transfer"
    dataset_manifest_path: str = Field(min_length=1)
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pretrained_weights_path: str = Field(min_length=1)
    pretrained_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    best_checkpoint_path: str = Field(min_length=1)
    best_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_arguments: dict[str, object]
    checkpoint_selection: Literal["validation_mAP50-95"] = "validation_mAP50-95"
    selected_validation: BallValidationMetrics
    test_status: Literal["not_evaluated"] = "not_evaluated"
    dependency_versions: dict[str, str]
    hardware: str = Field(min_length=1)


def select_best_validation_epoch(results_csv: Path) -> BallValidationMetrics:
    """Choose an epoch solely by the validation mAP50-95 column."""

    with results_csv.open(newline="") as source:
        rows = tuple(csv.DictReader(source))
    if not rows:
        raise ValueError("training results contain no validation epochs")

    required = (
        "epoch",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    )
    missing = [column for column in required if column not in rows[0]]
    if missing:
        raise ValueError(
            f"training results are missing columns: {', '.join(missing)}"
        )
    selected = max(
        rows,
        key=lambda row: float(row["metrics/mAP50-95(B)"]),
    )
    return BallValidationMetrics(
        epoch=int(float(selected["epoch"])),
        precision=float(selected["metrics/precision(B)"]),
        recall=float(selected["metrics/recall(B)"]),
        map50=float(selected["metrics/mAP50(B)"]),
        map50_95=float(selected["metrics/mAP50-95(B)"]),
    )


def build_ball_training_evidence(
    *,
    config: BallTrainingConfig,
    results_csv: Path,
    best_checkpoint: Path,
    dependency_versions: dict[str, str],
    hardware: str,
) -> BallTrainingEvidence:
    """Build evidence without reading or scoring the test split."""

    return BallTrainingEvidence(
        run_id=config.run_id,
        architecture=config.architecture,
        initialization_mode=config.initialization_mode,
        dataset_manifest_path=str(config.dataset_manifest),
        dataset_manifest_sha256=sha256_file(config.dataset_manifest),
        pretrained_weights_path=str(config.pretrained_weights),
        pretrained_weights_sha256=sha256_file(config.pretrained_weights),
        best_checkpoint_path=str(best_checkpoint),
        best_checkpoint_sha256=sha256_file(best_checkpoint),
        training_arguments=config.ultralytics_arguments(),
        selected_validation=select_best_validation_epoch(results_csv),
        dependency_versions=dependency_versions,
        hardware=hardware,
    )


def write_ball_training_evidence(
    evidence: BallTrainingEvidence,
    path: Path,
) -> None:
    """Persist training evidence as stable JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            evidence.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
