import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from control_room_vision.ball_dataset import (
    BallDatasetRanges,
    BallDatasetSource,
    BallDatasetSplit,
    audit_match_separated_training_dataset,
    build_ball_detection_dataset,
    build_match_separated_ball_dataset,
    chronological_ball_split,
    positive_ball_tile,
    select_hard_negative_tiles,
    write_match_separated_training_dataset_audit,
)


def test_chronological_ball_split_keeps_frozen_benchmark_out_of_training() -> None:
    ranges = BallDatasetRanges(train_end=499, validation_end=599, test_end=750)

    assert chronological_ball_split(1, ranges) is BallDatasetSplit.TRAIN
    assert chronological_ball_split(499, ranges) is BallDatasetSplit.TRAIN
    assert chronological_ball_split(500, ranges) is BallDatasetSplit.VALIDATION
    assert chronological_ball_split(599, ranges) is BallDatasetSplit.VALIDATION
    assert chronological_ball_split(600, ranges) is BallDatasetSplit.TEST
    assert chronological_ball_split(680, ranges) is BallDatasetSplit.TEST
    assert chronological_ball_split(709, ranges) is BallDatasetSplit.TEST

    with pytest.raises(ValueError, match="outside configured ranges"):
        chronological_ball_split(751, ranges)


def test_hard_negative_selection_prefers_deceptive_visual_detail() -> None:
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.line(image, (70, 64), (124, 124), (255, 255, 255), thickness=4)

    selected = select_hard_negative_tiles(
        image,
        tile_size=64,
        excluded_boxes=((0, 0, 64, 64),),
        count=1,
    )

    assert selected == ((64, 64, 64, 64),)


def test_positive_tile_varies_ball_position_without_cropping_the_label() -> None:
    first = positive_ball_tile(
        ball_center=(960, 540),
        ball_size=(8, 8),
        image_size=(1920, 1080),
        tile_size=640,
        sample_seed=1,
    )
    second = positive_ball_tile(
        ball_center=(960, 540),
        ball_size=(8, 8),
        image_size=(1920, 1080),
        tile_size=640,
        sample_seed=2,
    )

    assert first != second
    for tile in (first, second):
        tile_x, tile_y, tile_width, tile_height = tile
        local_x = 960 - tile_x
        local_y = 540 - tile_y
        assert 64 <= local_x <= tile_width - 64
        assert 64 <= local_y <= tile_height - 64


def test_dataset_export_is_leakage_safe_and_covers_held_out_frames(
    tmp_path: Path,
) -> None:
    frames_root = tmp_path / "img1"
    frames_root.mkdir()
    images = []
    annotations = []
    for frame_index, ball_x, ball_y in (
        (1, 24, 24),
        (500, 88, 40),
        (680, 136, 72),
    ):
        image_id = f"image-{frame_index}"
        file_name = f"{frame_index:06d}.jpg"
        image = np.zeros((96, 160, 3), dtype=np.uint8)
        cv2.line(image, (0, 80), (159, 80), (255, 255, 255), thickness=2)
        assert cv2.imwrite(str(frames_root / file_name), image)
        images.append(
            {
                "image_id": image_id,
                "file_name": file_name,
                "height": 96,
                "width": 160,
                "is_labeled": True,
            }
        )
        annotations.append(
            {
                "id": f"ball-{frame_index}",
                "image_id": image_id,
                "category_id": 4,
                "bbox_image": {
                    "x": ball_x - 2,
                    "y": ball_y - 2,
                    "x_center": ball_x,
                    "y_center": ball_y,
                    "w": 4,
                    "h": 4,
                },
            }
        )
    labels_path = tmp_path / "Labels-GameState.json"
    labels_path.write_text(
        json.dumps(
            {
                "info": {"version": "1.3", "name": "SNGS-test"},
                "images": images,
                "annotations": annotations,
                "categories": [{"id": 4, "name": "ball"}],
            }
        )
    )

    output_root = tmp_path / "ball-dataset"
    manifest = build_ball_detection_dataset(
        labels_path=labels_path,
        frames_root=frames_root,
        output_root=output_root,
        tile_size=64,
        hard_negatives_per_training_frame=1,
    )

    assert manifest.sequence == "SNGS-test"
    assert manifest.split_frame_counts == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    assert manifest.split_sample_counts == {
        "train": 2,
        "validation": 6,
        "test": 6,
    }
    assert manifest.frozen_test_frames == {"start": 600, "end": 750}

    train_entries = [entry for entry in manifest.entries if entry.split == "train"]
    assert {entry.sample_kind for entry in train_entries} == {
        "positive",
        "hard_negative",
    }
    assert {entry.source_frame_index for entry in manifest.entries if entry.split == "test"} == {
        680
    }
    assert all((output_root / entry.image_path).exists() for entry in manifest.entries)
    assert all((output_root / entry.label_path).exists() for entry in manifest.entries)

    positive_entry = next(entry for entry in train_entries if entry.sample_kind == "positive")
    positive_label = (output_root / positive_entry.label_path).read_text().strip()
    class_id, *coordinates = positive_label.split()
    assert class_id == "0"
    assert all(0.0 <= float(value) <= 1.0 for value in coordinates)

    negative_entry = next(entry for entry in train_entries if entry.sample_kind == "hard_negative")
    assert (output_root / negative_entry.label_path).read_text() == ""
    assert (output_root / "dataset.yaml").read_text() == (
        f"path: {output_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/validation\n"
        "test: images/test\n"
        "names:\n"
        "  0: ball\n"
    )


def _write_source_sequence(
    root: Path,
    *,
    sequence: str,
    frame_indices: tuple[int, ...] = (1, 6),
) -> BallDatasetSource:
    sequence_root = root / sequence
    frames_root = sequence_root / "img1"
    frames_root.mkdir(parents=True)
    images = []
    annotations = []
    for frame_index in frame_indices:
        image_id = f"{sequence}-{frame_index}"
        file_name = f"{frame_index:06d}.jpg"
        image = np.zeros((96, 160, 3), dtype=np.uint8)
        cv2.circle(image, (88, 40), radius=3, color=(255, 255, 255), thickness=-1)
        assert cv2.imwrite(str(frames_root / file_name), image)
        images.append(
            {
                "image_id": image_id,
                "file_name": file_name,
                "height": 96,
                "width": 160,
                "is_labeled": True,
            }
        )
        annotations.append(
            {
                "id": f"ball-{image_id}",
                "image_id": image_id,
                "category_id": 4,
                "bbox_image": {
                    "x": 85,
                    "y": 37,
                    "x_center": 88,
                    "y_center": 40,
                    "w": 6,
                    "h": 6,
                },
            }
        )
    labels_path = sequence_root / "Labels-GameState.json"
    labels_path.write_text(
        json.dumps(
            {
                "info": {"version": "1.3", "name": sequence},
                "images": images,
                "annotations": annotations,
                "categories": [{"id": 4, "name": "ball"}],
            }
        )
    )
    return BallDatasetSource(
        split=BallDatasetSplit.TRAIN,
        labels_path=labels_path,
        frames_root=frames_root,
    )


def test_match_separated_export_uses_the_same_full_grid_for_training(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    train = _write_source_sequence(source_root, sequence="SNGS-train")
    validation = _write_source_sequence(source_root, sequence="SNGS-validation")
    test = _write_source_sequence(source_root, sequence="SNGS-test")

    output_root = tmp_path / "dataset"
    manifest = build_match_separated_ball_dataset(
        sources=(
            train,
            validation.model_copy(update={"split": BallDatasetSplit.VALIDATION}),
            test.model_copy(update={"split": BallDatasetSplit.TEST}),
        ),
        output_root=output_root,
        tile_size=64,
        frame_stride=5,
    )

    assert manifest.schema_version == "2.0"
    assert manifest.split_sequences == {
        "train": ("SNGS-train",),
        "validation": ("SNGS-validation",),
        "test": ("SNGS-test",),
    }
    assert manifest.split_frame_counts == {
        "train": 2,
        "validation": 2,
        "test": 2,
    }
    assert manifest.split_sample_counts == {
        "train": 12,
        "validation": 12,
        "test": 12,
    }

    train_entries = [entry for entry in manifest.entries if entry.split == "train"]
    assert {entry.sequence for entry in train_entries} == {"SNGS-train"}
    assert {entry.sample_kind for entry in train_entries} == {"positive", "negative"}
    assert {
        entry.tile_box
        for entry in train_entries
        if entry.source_frame_index == 1
    } == {
        (0, 0, 64, 64),
        (64, 0, 64, 64),
        (96, 0, 64, 64),
        (0, 32, 64, 64),
        (64, 32, 64, 64),
        (96, 32, 64, 64),
    }
    assert all((output_root / entry.image_path).exists() for entry in manifest.entries)
    assert all((output_root / entry.label_path).exists() for entry in manifest.entries)


def test_match_separated_export_rejects_sequence_leakage(tmp_path: Path) -> None:
    source = _write_source_sequence(tmp_path, sequence="SNGS-duplicate")

    with pytest.raises(ValueError, match="appears in more than one split"):
        build_match_separated_ball_dataset(
            sources=(
                source,
                source.model_copy(update={"split": BallDatasetSplit.TEST}),
            ),
            output_root=tmp_path / "dataset",
            tile_size=64,
            frame_stride=5,
        )


def test_match_separated_training_export_can_keep_test_assets_absent(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    train = _write_source_sequence(source_root, sequence="SNGS-train")
    validation = _write_source_sequence(source_root, sequence="SNGS-validation")

    output_root = tmp_path / "dataset"
    manifest = build_match_separated_ball_dataset(
        sources=(
            train,
            validation.model_copy(update={"split": BallDatasetSplit.VALIDATION}),
        ),
        output_root=output_root,
        tile_size=64,
        frame_stride=5,
        require_test_split=False,
    )

    assert manifest.split_sequences == {
        "train": ("SNGS-train",),
        "validation": ("SNGS-validation",),
        "test": (),
    }
    assert manifest.split_frame_counts["test"] == 0
    assert manifest.split_sample_counts["test"] == 0
    assert not (output_root / "images" / "test").exists()

    audit = audit_match_separated_training_dataset(
        manifest_path=output_root / "manifest.json",
        dataset_root=output_root,
    )

    assert audit.status == "passed"
    assert audit.test_sequence_count == 0
    assert audit.test_sample_count == 0
    assert audit.test_asset_file_count == 0
    assert audit.referenced_asset_file_count == len(manifest.entries) * 2
    evidence_path = tmp_path / "dataset-isolation.json"
    write_match_separated_training_dataset_audit(audit, evidence_path)
    assert json.loads(evidence_path.read_text())["status"] == "passed"


def test_training_dataset_audit_rejects_untracked_test_assets(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    train = _write_source_sequence(source_root, sequence="SNGS-train")
    validation = _write_source_sequence(source_root, sequence="SNGS-validation")
    output_root = tmp_path / "dataset"
    build_match_separated_ball_dataset(
        sources=(
            train,
            validation.model_copy(update={"split": BallDatasetSplit.VALIDATION}),
        ),
        output_root=output_root,
        tile_size=64,
        frame_stride=5,
        require_test_split=False,
    )
    unexpected = output_root / "images" / "test" / "hidden.jpg"
    unexpected.parent.mkdir(parents=True)
    unexpected.write_bytes(b"held-out asset")

    with pytest.raises(ValueError, match="test assets are present"):
        audit_match_separated_training_dataset(
            manifest_path=output_root / "manifest.json",
            dataset_root=output_root,
        )
