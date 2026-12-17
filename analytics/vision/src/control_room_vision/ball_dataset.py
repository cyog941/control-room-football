"""Leakage-safe tiled dataset preparation for broadcast-football ball detection."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.assets import sha256_file


class BallDatasetSplit(StrEnum):
    """Chronological dataset partitions."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class BallDatasetRanges(BaseModel):
    """Inclusive chronological frame boundaries for one SoccerNet sequence."""

    model_config = ConfigDict(frozen=True)

    train_start: int = Field(default=1, ge=1)
    train_end: int = Field(default=499, ge=1)
    validation_end: int = Field(default=599, ge=1)
    test_end: int = Field(default=750, ge=1)

    def model_post_init(self, __context: object) -> None:
        if not (self.train_start <= self.train_end < self.validation_end < self.test_end):
            raise ValueError("ball dataset ranges must be strictly chronological")


class BallDatasetSource(BaseModel):
    """One complete annotated sequence assigned to exactly one dataset split."""

    model_config = ConfigDict(frozen=True)

    split: BallDatasetSplit
    labels_path: Path
    frames_root: Path


class BallDatasetEntry(BaseModel):
    """One exported YOLO tile with source provenance."""

    model_config = ConfigDict(frozen=True)

    split: Literal["train", "validation", "test"]
    sample_kind: Literal["positive", "hard_negative", "negative"]
    source_frame_index: int = Field(ge=1)
    image_path: str = Field(min_length=1)
    label_path: str = Field(min_length=1)
    tile_box: tuple[int, int, int, int]
    ball_count: int = Field(ge=0)


class BallDatasetManifest(BaseModel):
    """Reproducible training-data inventory and leakage boundary."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    dataset_version: str = Field(min_length=1)
    sequence: str = Field(min_length=1)
    tile_size: int = Field(gt=0)
    hard_negatives_per_training_frame: int = Field(ge=0)
    split_frame_counts: dict[str, int]
    split_sample_counts: dict[str, int]
    frozen_test_frames: dict[str, int]
    entries: tuple[BallDatasetEntry, ...]
    limitations: tuple[str, ...] = (
        "Chronological separation reduces adjacent-frame leakage but one sequence "
        "does not establish cross-match generalization.",
        "Training tiles preserve native ball pixels; full broadcast-frame performance "
        "must be measured by tiled inference on the frozen test partition.",
        "SoccerNet assets and derived training crops remain local under the dataset terms.",
    )


class MatchSeparatedBallDatasetEntry(BaseModel):
    """One grid tile with complete sequence and frame provenance."""

    model_config = ConfigDict(frozen=True)

    sequence: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    sample_kind: Literal["positive", "negative"]
    source_frame_index: int = Field(ge=1)
    image_path: str = Field(min_length=1)
    label_path: str = Field(min_length=1)
    tile_box: tuple[int, int, int, int]
    ball_count: int = Field(ge=0)


class MatchSeparatedBallDatasetManifest(BaseModel):
    """Match-level split contract for generalization-focused detector training."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["2.0"] = "2.0"
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    dataset_versions: dict[str, str]
    tile_size: int = Field(gt=0)
    frame_stride: int = Field(gt=0)
    split_sequences: dict[str, tuple[str, ...]]
    split_frame_counts: dict[str, int]
    split_sample_counts: dict[str, int]
    entries: tuple[MatchSeparatedBallDatasetEntry, ...]
    limitations: tuple[str, ...] = (
        "SoccerNet assets and derived training crops remain local under the "
        "dataset terms.",
        "Sequence-level isolation measures cross-sequence performance inside one "
        "research dataset, not deployment performance across all competitions.",
        "Final claims require one untouched test sequence and full-frame tiled "
        "inference in addition to tile-level metrics.",
    )


class MatchSeparatedTrainingDatasetAudit(BaseModel):
    """Proof that a training export contains no release-test assets."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    train_sequence_count: int = Field(ge=1)
    validation_sequence_count: int = Field(ge=1)
    test_sequence_count: Literal[0] = 0
    train_sample_count: int = Field(ge=1)
    validation_sample_count: int = Field(ge=1)
    test_sample_count: Literal[0] = 0
    referenced_asset_file_count: int = Field(ge=1)
    test_asset_file_count: Literal[0] = 0
    status: Literal["passed"] = "passed"


def audit_match_separated_training_dataset(
    *,
    manifest_path: Path,
    dataset_root: Path,
) -> MatchSeparatedTrainingDatasetAudit:
    """Reject any training export that contains or references test assets."""

    manifest = MatchSeparatedBallDatasetManifest.model_validate_json(
        manifest_path.read_text()
    )
    test_sequences = manifest.split_sequences.get("test", ())
    test_samples = manifest.split_sample_counts.get("test", 0)
    if test_sequences or test_samples or any(
        entry.split == "test" for entry in manifest.entries
    ):
        raise ValueError("training manifest references test assets")

    test_files = tuple(
        path
        for relative in (Path("images/test"), Path("labels/test"))
        for path in (dataset_root / relative).glob("**/*")
        if path.is_file()
    )
    if test_files:
        raise ValueError("test assets are present in the training dataset")

    resolved_root = dataset_root.resolve()
    referenced: list[Path] = []
    for entry in manifest.entries:
        for relative in (entry.image_path, entry.label_path):
            path = (dataset_root / relative).resolve()
            if not path.is_relative_to(resolved_root):
                raise ValueError("dataset manifest contains an unsafe asset path")
            if not path.is_file():
                raise FileNotFoundError(f"dataset asset is missing: {path}")
            referenced.append(path)

    return MatchSeparatedTrainingDatasetAudit(
        manifest_sha256=sha256_file(manifest_path),
        train_sequence_count=len(manifest.split_sequences.get("train", ())),
        validation_sequence_count=len(
            manifest.split_sequences.get("validation", ())
        ),
        train_sample_count=manifest.split_sample_counts.get("train", 0),
        validation_sample_count=manifest.split_sample_counts.get(
            "validation", 0
        ),
        referenced_asset_file_count=len(referenced),
    )


def write_match_separated_training_dataset_audit(
    audit: MatchSeparatedTrainingDatasetAudit,
    path: Path,
) -> None:
    """Persist stable public-safe isolation evidence."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(audit.model_dump(mode="json"), indent=2, sort_keys=True)
        + "\n"
    )


class _SourceImage(BaseModel):
    image_id: str | int
    file_name: str
    height: int = Field(gt=0)
    width: int = Field(gt=0)
    is_labeled: bool = True


class _SourceBox(BaseModel):
    x: float
    y: float
    x_center: float
    y_center: float
    w: float = Field(gt=0)
    h: float = Field(gt=0)


class _SourceAnnotation(BaseModel):
    image_id: str | int
    category_id: int
    bbox_image: _SourceBox | None = None


class _SourceCategory(BaseModel):
    id: int
    name: str


class _SourceInfo(BaseModel):
    version: str
    name: str


class _SoccerNetLabels(BaseModel):
    info: _SourceInfo
    images: tuple[_SourceImage, ...]
    annotations: tuple[_SourceAnnotation, ...]
    categories: tuple[_SourceCategory, ...]


def chronological_ball_split(
    frame_index: int,
    ranges: BallDatasetRanges,
) -> BallDatasetSplit:
    """Assign a frame once, in chronological order, without boundary overlap."""

    if ranges.train_start <= frame_index <= ranges.train_end:
        return BallDatasetSplit.TRAIN
    if ranges.train_end < frame_index <= ranges.validation_end:
        return BallDatasetSplit.VALIDATION
    if ranges.validation_end < frame_index <= ranges.test_end:
        return BallDatasetSplit.TEST
    raise ValueError(f"frame {frame_index} is outside configured ranges")


def _axis_origins(length: int, tile_size: int) -> tuple[int, ...]:
    if length < tile_size:
        raise ValueError("source image dimensions must be at least the tile size")
    final_origin = length - tile_size
    origins = list(range(0, final_origin + 1, tile_size))
    if origins[-1] != final_origin:
        origins.append(final_origin)
    return tuple(origins)


def full_frame_tiles(
    image_width: int,
    image_height: int,
    tile_size: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return deterministic square tiles whose union covers the full frame."""

    return tuple(
        (x, y, tile_size, tile_size)
        for y in _axis_origins(image_height, tile_size)
        for x in _axis_origins(image_width, tile_size)
    )


def _intersects(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> bool:
    first_x, first_y, first_w, first_h = first
    second_x, second_y, second_w, second_h = second
    return (
        first_x < second_x + second_w
        and second_x < first_x + first_w
        and first_y < second_y + second_h
        and second_y < first_y + first_h
    )


def select_hard_negative_tiles(
    image: np.ndarray,
    *,
    tile_size: int,
    excluded_boxes: tuple[tuple[int, int, int, int], ...],
    count: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Prefer detailed, bright non-ball regions such as lines and advertising."""

    if count <= 0:
        return ()
    height, width = image.shape[:2]
    candidates = [
        tile
        for tile in full_frame_tiles(width, height, tile_size)
        if not any(_intersects(tile, excluded) for excluded in excluded_boxes)
    ]
    scored: list[tuple[float, int, int, tuple[int, int, int, int]]] = []
    for tile in candidates:
        x, y, tile_width, tile_height = tile
        crop = image[y : y + tile_height, x : x + tile_width]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edge_density = float(np.count_nonzero(cv2.Canny(gray, 80, 180))) / gray.size
        bright_density = float(np.count_nonzero(gray >= 180)) / gray.size
        contrast = float(np.std(gray)) / 255.0
        hardness = edge_density + (0.35 * bright_density) + (0.10 * contrast)
        scored.append((hardness, -y, -x, tile))
    scored.sort(reverse=True)
    return tuple(item[3] for item in scored[:count])


def positive_ball_tile(
    *,
    ball_center: tuple[float, float],
    ball_size: tuple[float, float],
    image_size: tuple[int, int],
    tile_size: int,
    sample_seed: int,
) -> tuple[int, int, int, int]:
    """Place a labelled ball at varied deterministic positions inside a crop."""

    image_width, image_height = image_size
    ball_width, ball_height = ball_size
    if image_width < tile_size or image_height < tile_size:
        raise ValueError("source image dimensions must be at least the tile size")
    margin = max(
        tile_size // 10,
        round(max(ball_width, ball_height) / 2) + 2,
    )
    available = tile_size - (2 * margin)
    if available <= 0:
        raise ValueError("ball margin leaves no usable tile area")
    horizontal_code = (sample_seed * 1_103_515_245 + 12_345) & 0x7FFFFFFF
    vertical_code = (sample_seed * 2_147_483_629 + 1_013_904_223) & 0x7FFFFFFF
    local_x = margin + (horizontal_code % (available + 1))
    local_y = margin + (vertical_code % (available + 1))
    ball_x, ball_y = ball_center
    x = round(ball_x - local_x)
    y = round(ball_y - local_y)
    x = min(max(0, x), image_width - tile_size)
    y = min(max(0, y), image_height - tile_size)
    return (x, y, tile_size, tile_size)


def _positive_tile(
    ball: _SourceBox,
    *,
    image_width: int,
    image_height: int,
    tile_size: int,
    sample_seed: int,
) -> tuple[int, int, int, int]:
    return positive_ball_tile(
        ball_center=(ball.x_center, ball.y_center),
        ball_size=(ball.w, ball.h),
        image_size=(image_width, image_height),
        tile_size=tile_size,
        sample_seed=sample_seed,
    )


def _labels_in_tile(
    balls: tuple[_SourceBox, ...],
    tile: tuple[int, int, int, int],
) -> tuple[str, ...]:
    tile_x, tile_y, tile_width, tile_height = tile
    labels: list[str] = []
    for ball in balls:
        if not (
            tile_x <= ball.x_center < tile_x + tile_width
            and tile_y <= ball.y_center < tile_y + tile_height
        ):
            continue
        box_x_min = max(float(tile_x), ball.x)
        box_y_min = max(float(tile_y), ball.y)
        box_x_max = min(float(tile_x + tile_width), ball.x + ball.w)
        box_y_max = min(float(tile_y + tile_height), ball.y + ball.h)
        width = max(1.0, box_x_max - box_x_min)
        height = max(1.0, box_y_max - box_y_min)
        center_x = ((box_x_min + box_x_max) / 2 - tile_x) / tile_width
        center_y = ((box_y_min + box_y_max) / 2 - tile_y) / tile_height
        normalized_width = width / tile_width
        normalized_height = height / tile_height
        labels.append(
            f"0 {center_x:.8f} {center_y:.8f} {normalized_width:.8f} {normalized_height:.8f}"
        )
    return tuple(labels)


def _write_sample(
    *,
    output_root: Path,
    sequence: str,
    split: BallDatasetSplit,
    sample_kind: Literal["positive", "hard_negative", "negative"],
    frame_index: int,
    sample_index: int,
    image: np.ndarray,
    tile: tuple[int, int, int, int],
    balls: tuple[_SourceBox, ...],
) -> BallDatasetEntry:
    x, y, width, height = tile
    crop = image[y : y + height, x : x + width]
    stem = f"{sequence.lower()}-frame-{frame_index:06d}-{sample_kind}-{sample_index:02d}"
    relative_image = Path("images") / split.value / f"{stem}.jpg"
    relative_label = Path("labels") / split.value / f"{stem}.txt"
    image_path = output_root / relative_image
    label_path = output_root / relative_label
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(image_path),
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    ):
        raise OSError(f"could not write training tile: {image_path}")
    labels = _labels_in_tile(balls, tile)
    label_path.write_text("\n".join(labels) + ("\n" if labels else ""))
    return BallDatasetEntry(
        split=split.value,
        sample_kind=sample_kind,
        source_frame_index=frame_index,
        image_path=relative_image.as_posix(),
        label_path=relative_label.as_posix(),
        tile_box=tile,
        ball_count=len(labels),
    )


def _write_match_separated_sample(
    *,
    output_root: Path,
    sequence: str,
    split: BallDatasetSplit,
    frame_index: int,
    sample_index: int,
    image: np.ndarray,
    tile: tuple[int, int, int, int],
    balls: tuple[_SourceBox, ...],
) -> MatchSeparatedBallDatasetEntry:
    x, y, width, height = tile
    crop = image[y : y + height, x : x + width]
    labels = _labels_in_tile(balls, tile)
    sample_kind: Literal["positive", "negative"] = (
        "positive" if labels else "negative"
    )
    stem = (
        f"{sequence.lower()}-frame-{frame_index:06d}-grid-{sample_index:02d}"
    )
    relative_image = Path("images") / split.value / f"{stem}.jpg"
    relative_label = Path("labels") / split.value / f"{stem}.txt"
    image_path = output_root / relative_image
    label_path = output_root / relative_label
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(image_path),
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    ):
        raise OSError(f"could not write training tile: {image_path}")
    label_path.write_text("\n".join(labels) + ("\n" if labels else ""))
    return MatchSeparatedBallDatasetEntry(
        sequence=sequence,
        split=split.value,
        sample_kind=sample_kind,
        source_frame_index=frame_index,
        image_path=relative_image.as_posix(),
        label_path=relative_label.as_posix(),
        tile_box=tile,
        ball_count=len(labels),
    )


def _load_source_labels(path: Path) -> _SoccerNetLabels:
    return _SoccerNetLabels.model_validate_json(path.read_text())


def _balls_by_image(
    source: _SoccerNetLabels,
) -> dict[str, list[_SourceBox]]:
    ball_category = next(
        (category.id for category in source.categories if category.name.lower() == "ball"),
        None,
    )
    if ball_category is None:
        raise ValueError("SoccerNet labels do not define a ball category")
    result: dict[str, list[_SourceBox]] = {}
    for annotation in source.annotations:
        if annotation.category_id != ball_category or annotation.bbox_image is None:
            continue
        result.setdefault(str(annotation.image_id), []).append(annotation.bbox_image)
    return result


def build_match_separated_ball_dataset(
    *,
    sources: tuple[BallDatasetSource, ...],
    output_root: Path,
    tile_size: int = 640,
    frame_stride: int = 5,
    require_test_split: bool = True,
) -> MatchSeparatedBallDatasetManifest:
    """Export identical full-frame grids with complete sequences held apart.

    A training-only export may omit test assets entirely so a separately frozen
    release test cannot be accessed by dataset preparation or model training.
    """

    if not sources:
        raise ValueError("at least one ball dataset source is required")
    if frame_stride <= 0:
        raise ValueError("frame stride must be positive")

    identities: list[tuple[BallDatasetSource, str, str]] = []
    sequence_splits: dict[str, BallDatasetSplit] = {}
    for configured_source in sources:
        source = _load_source_labels(configured_source.labels_path)
        sequence = source.info.name
        previous_split = sequence_splits.get(sequence)
        if previous_split is not None:
            raise ValueError(
                f"sequence {sequence} appears in more than one split: "
                f"{previous_split.value}, {configured_source.split.value}"
            )
        sequence_splits[sequence] = configured_source.split
        identities.append(
            (configured_source, sequence, source.info.version)
        )

    configured_splits = {source.split for source in sources}
    required_splits = {
        BallDatasetSplit.TRAIN,
        BallDatasetSplit.VALIDATION,
    }
    if require_test_split:
        required_splits.add(BallDatasetSplit.TEST)
    missing_splits = required_splits - configured_splits
    if missing_splits:
        missing = ", ".join(sorted(split.value for split in missing_splits))
        raise ValueError(f"match-separated dataset is missing splits: {missing}")

    entries: list[MatchSeparatedBallDatasetEntry] = []
    frame_counts = {split.value: 0 for split in BallDatasetSplit}
    split_sequences: dict[str, list[str]] = {
        split.value: [] for split in BallDatasetSplit
    }
    dataset_versions: dict[str, str] = {}
    for configured_source, sequence, version in identities:
        split_sequences[configured_source.split.value].append(sequence)
        dataset_versions[sequence] = version
        source = _load_source_labels(configured_source.labels_path)
        balls_by_image = _balls_by_image(source)
        for source_image in sorted(
            source.images,
            key=lambda item: int(Path(item.file_name).stem),
        ):
            frame_index = int(Path(source_image.file_name).stem)
            if (frame_index - 1) % frame_stride != 0 or not source_image.is_labeled:
                continue
            image_path = configured_source.frames_root / source_image.file_name
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(f"could not read source frame: {image_path}")
            image_height, image_width = image.shape[:2]
            if (image_width, image_height) != (
                source_image.width,
                source_image.height,
            ):
                raise ValueError(
                    "source frame dimensions disagree with labels: "
                    f"{source_image.file_name}"
                )
            frame_counts[configured_source.split.value] += 1
            balls = tuple(balls_by_image.get(str(source_image.image_id), ()))
            for sample_index, tile in enumerate(
                full_frame_tiles(image_width, image_height, tile_size)
            ):
                entries.append(
                    _write_match_separated_sample(
                        output_root=output_root,
                        sequence=sequence,
                        split=configured_source.split,
                        frame_index=frame_index,
                        sample_index=sample_index,
                        image=image,
                        tile=tile,
                        balls=balls,
                    )
                )

    sample_counts = {
        split.value: sum(entry.split == split.value for entry in entries)
        for split in BallDatasetSplit
    }
    manifest = MatchSeparatedBallDatasetManifest(
        dataset_versions=dataset_versions,
        tile_size=tile_size,
        frame_stride=frame_stride,
        split_sequences={
            split: tuple(sequences)
            for split, sequences in split_sequences.items()
        },
        split_frame_counts=frame_counts,
        split_sample_counts=sample_counts,
        entries=tuple(entries),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n"
    )
    (output_root / "dataset.yaml").write_text(
        f"path: {output_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/validation\n"
        "test: images/test\n"
        "names:\n"
        "  0: ball\n"
    )
    return manifest


def build_ball_detection_dataset(
    *,
    labels_path: Path,
    frames_root: Path,
    output_root: Path,
    tile_size: int = 640,
    hard_negatives_per_training_frame: int = 1,
    ranges: BallDatasetRanges | None = None,
) -> BallDatasetManifest:
    """Export native-resolution YOLO tiles with a frozen chronological test set."""

    configured_ranges = ranges or BallDatasetRanges()
    if hard_negatives_per_training_frame < 0:
        raise ValueError("hard negatives per training frame cannot be negative")
    source = _load_source_labels(labels_path)
    balls_by_image = _balls_by_image(source)

    entries: list[BallDatasetEntry] = []
    frame_counts = {split.value: 0 for split in BallDatasetSplit}
    for source_image in sorted(
        source.images,
        key=lambda item: int(Path(item.file_name).stem),
    ):
        frame_index = int(Path(source_image.file_name).stem)
        try:
            split = chronological_ball_split(frame_index, configured_ranges)
        except ValueError:
            continue
        if not source_image.is_labeled:
            continue
        image_path = frames_root / source_image.file_name
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"could not read source frame: {image_path}")
        image_height, image_width = image.shape[:2]
        if (image_width, image_height) != (source_image.width, source_image.height):
            raise ValueError(
                f"source frame dimensions disagree with labels: {source_image.file_name}"
            )
        balls = tuple(balls_by_image.get(str(source_image.image_id), ()))
        frame_counts[split.value] += 1

        if split is BallDatasetSplit.TRAIN:
            sample_index = 0
            if balls:
                entries.append(
                    _write_sample(
                        output_root=output_root,
                        sequence=source.info.name,
                        split=split,
                        sample_kind="positive",
                        frame_index=frame_index,
                        sample_index=sample_index,
                        image=image,
                        tile=_positive_tile(
                            balls[0],
                            image_width=image_width,
                            image_height=image_height,
                            tile_size=tile_size,
                            sample_seed=frame_index,
                        ),
                        balls=balls,
                    )
                )
                sample_index += 1
            excluded = tuple(
                (
                    round(ball.x),
                    round(ball.y),
                    max(1, round(ball.w)),
                    max(1, round(ball.h)),
                )
                for ball in balls
            )
            for tile in select_hard_negative_tiles(
                image,
                tile_size=tile_size,
                excluded_boxes=excluded,
                count=hard_negatives_per_training_frame,
            ):
                entries.append(
                    _write_sample(
                        output_root=output_root,
                        sequence=source.info.name,
                        split=split,
                        sample_kind="hard_negative",
                        frame_index=frame_index,
                        sample_index=sample_index,
                        image=image,
                        tile=tile,
                        balls=(),
                    )
                )
                sample_index += 1
            continue

        for sample_index, tile in enumerate(full_frame_tiles(image_width, image_height, tile_size)):
            tile_labels = _labels_in_tile(balls, tile)
            entries.append(
                _write_sample(
                    output_root=output_root,
                    sequence=source.info.name,
                    split=split,
                    sample_kind="positive" if tile_labels else "negative",
                    frame_index=frame_index,
                    sample_index=sample_index,
                    image=image,
                    tile=tile,
                    balls=balls,
                )
            )

    sample_counts = {
        split.value: sum(entry.split == split.value for entry in entries)
        for split in BallDatasetSplit
    }
    manifest = BallDatasetManifest(
        dataset_version=source.info.version,
        sequence=source.info.name,
        tile_size=tile_size,
        hard_negatives_per_training_frame=hard_negatives_per_training_frame,
        split_frame_counts=frame_counts,
        split_sample_counts=sample_counts,
        frozen_test_frames={
            "start": configured_ranges.validation_end + 1,
            "end": configured_ranges.test_end,
        },
        entries=tuple(entries),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    (output_root / "dataset.yaml").write_text(
        f"path: {output_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/validation\n"
        "test: images/test\n"
        "names:\n"
        "  0: ball\n"
    )
    return manifest
