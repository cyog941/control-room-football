import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from control_room_vision.contracts import (
    BoundingBox,
    CalibrationSource,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.homography_import import (
    GroundHomographySequence,
    HomographyGenerationProvenance,
    apply_ground_homographies,
    apply_ground_homographies_with_temporal_recovery,
    read_ground_homographies,
    sampled_frame_indices,
)
from pydantic import ValidationError


def write_homographies(path: Path, matrix: list[list[float]]) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "provider": "independent calibration service",
                "coordinate_system": "pitch_center_metres",
                "projections": [
                    {
                        "frame_index": 12,
                        "ground_homography": matrix,
                        "confidence": 0.97,
                    }
                ],
            }
        )
    )


def frame() -> TrackFrame:
    return TrackFrame(
        match_id="professional-match",
        frame_index=12,
        timestamp_s=0.48,
        source_width=1920,
        source_height=1080,
        quality=FrameQuality(
            perception=0.9,
            calibration=0.0,
            visibility=0.4,
            usable=False,
            reasons=("calibration_quality_below_threshold",),
        ),
        objects=(
            TrackedObject(
                track_id=1,
                object_class=ObjectClass.PLAYER,
                confidence=0.95,
                image_box=BoundingBox(
                    x_min=80,
                    y_min=100,
                    x_max=120,
                    y_max=200,
                ),
                image_x=100,
                image_y=200,
            ),
        ),
    )


def test_sampled_frame_indices_preserve_absolute_video_positions() -> None:
    assert sampled_frame_indices(
        start_frame=600,
        sample_count=3,
        frame_stride=5,
    ) == (600, 605, 610)


def test_homography_generation_provenance_freezes_every_external_input() -> None:
    provenance = HomographyGenerationProvenance(
        source_video_sha256="a" * 64,
        calibration_checkout_commit="b" * 40,
        keypoint_weights_sha256="c" * 64,
        line_weights_sha256="d" * 64,
        start_frame=0,
        sample_count=150,
        frame_stride=5,
        device="cpu",
        keypoint_threshold=0.3434,
        line_threshold=0.7867,
        maximum_reprojection_error=50,
        pnl_refine=False,
    )

    sequence = GroundHomographySequence(
        provider="external research comparator",
        coordinate_system="pitch_center_metres",
        projections=(),
        generation=provenance,
    )

    assert sequence.generation == provenance
    assert provenance.keypoint_threshold == 0.3434
    assert provenance.maximum_reprojection_error == 50


def test_apply_ground_homographies_publishes_corner_origin_pitch_coordinates(
    tmp_path: Path,
) -> None:
    path = tmp_path / "homographies.json"
    write_homographies(
        path,
        [
            [1.0, 0.0, 100.0],
            [0.0, 1.0, 200.0],
            [0.0, 0.0, 1.0],
        ],
    )

    calibrated = apply_ground_homographies([frame()], read_ground_homographies(path))

    assert len(calibrated) == 1
    assert calibrated[0].objects[0].pitch_x == 52.5
    assert calibrated[0].objects[0].pitch_y == 34.0
    assert calibrated[0].quality.usable is True
    assert calibrated[0].quality.calibration == 0.97
    assert (
        calibrated[0].quality.calibration_source
        is CalibrationSource.EXTERNAL_HOMOGRAPHY
    )
    assert calibrated[0].quality.reasons == ()


def test_ground_homography_contract_rejects_non_three_by_three_matrix(
    tmp_path: Path,
) -> None:
    path = tmp_path / "homographies.json"
    write_homographies(path, [[1.0, 0.0], [0.0, 1.0]])

    with pytest.raises(ValidationError, match="3x3"):
        read_ground_homographies(path)


def test_apply_ground_homographies_withholds_sparse_projection_coverage(
    tmp_path: Path,
) -> None:
    path = tmp_path / "homographies.json"
    write_homographies(
        path,
        [
            [1.0, 0.0, 100.0],
            [0.0, 1.0, 200.0],
            [0.0, 0.0, 1.0],
        ],
    )
    source = frame()
    outside = source.objects[0].model_copy(
        update={
            "track_id": 2,
            "image_box": BoundingBox(
                x_min=980,
                y_min=1000,
                x_max=1020,
                y_max=1100,
            ),
            "image_x": 1000,
            "image_y": 1100,
        }
    )
    mostly_outside = source.model_copy(
        update={
            "objects": (
                source.objects[0],
                outside,
                outside.model_copy(update={"track_id": 3}),
            )
        }
    )

    calibrated = apply_ground_homographies(
        [mostly_outside],
        read_ground_homographies(path),
    )

    assert calibrated[0].quality.usable is False
    assert calibrated[0].quality.reasons == (
        "projection_coverage_below_threshold",
    )
    assert calibrated[0].objects[0].pitch_x is None
    assert calibrated[0].objects[1].pitch_x is None
    TrackFrame.model_validate(calibrated[0].model_dump())


def test_external_homography_temporal_recovery_bridges_one_corrupt_frame(
    tmp_path: Path,
) -> None:
    path = tmp_path / "homographies.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "provider": "independent calibration service",
                "coordinate_system": "pitch_center_metres",
                "projections": [
                    {
                        "frame_index": 12,
                        "ground_homography": [
                            [1.0, 0.0, 120.0],
                            [0.0, 1.0, 80.0],
                            [0.0, 0.0, 1.0],
                        ],
                        "confidence": 0.97,
                    },
                    {
                        "frame_index": 13,
                        "ground_homography": [
                            [1.0, 0.0, 100.0],
                            [0.0, 1.0, 70.0],
                            [0.0, 0.0, 1.0],
                        ],
                        "confidence": 0.99,
                    },
                ],
            }
        )
    )
    previous = np.full((160, 240, 3), (45, 125, 45), dtype=np.uint8)
    for y in range(15, 150, 20):
        for x in range(15, 230, 20):
            cv2.circle(previous, (x, y), 3, (30, 95, 30), -1)
    current = cv2.warpAffine(
        previous,
        np.asarray([[1, 0, 4], [0, 1, 2]], dtype=np.float32),
        (240, 160),
    )
    first = frame().model_copy(
        update={
            "source_width": 240,
            "source_height": 160,
            "objects": tuple(
                frame().objects[0].model_copy(
                    update={
                        "track_id": track_id,
                        "image_x": 105 + 5 * track_id,
                        "image_y": 80,
                        "image_box": BoundingBox(
                            x_min=95 + 5 * track_id,
                            y_min=60,
                            x_max=115 + 5 * track_id,
                            y_max=80,
                        ),
                    }
                )
                for track_id in range(1, 5)
            ),
        }
    )
    second = first.model_copy(
        update={
            "frame_index": 13,
            "timestamp_s": 0.52,
            "objects": tuple(
                item.model_copy(
                    update={
                        "image_x": item.image_x + 4,
                        "image_y": 82,
                        "image_box": BoundingBox(
                            x_min=item.image_box.x_min + 4,
                            y_min=62,
                            x_max=item.image_box.x_max + 4,
                            y_max=82,
                        ),
                    }
                )
                for item in first.objects
            ),
        }
    )

    recovered = apply_ground_homographies_with_temporal_recovery(
        [first, second],
        read_ground_homographies(path),
        images_by_frame={12: previous, 13: current},
    )

    assert recovered[0].quality.calibration_source is CalibrationSource.EXTERNAL_HOMOGRAPHY
    assert recovered[1].quality.calibration_source is CalibrationSource.TEMPORAL_FLOW
    assert recovered[1].quality.calibration_age_frames == 1
    assert recovered[1].quality.usable is True
    assert recovered[1].objects[0].pitch_x == pytest.approx(42.5, abs=0.2)
    assert recovered[1].objects[0].pitch_y == pytest.approx(34.0, abs=0.2)
