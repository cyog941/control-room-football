import json
from pathlib import Path

from control_room_vision.assets import sha256_file
from control_room_vision.ball_occlusion_development import (
    BallOcclusionDevelopmentContract,
    BallOcclusionDevelopmentSource,
    evaluate_ball_occlusion_development,
)
from control_room_vision.ball_occlusion_policy import (
    BallOcclusionSequenceAllocation,
)
from control_room_vision.ball_policy_selection import (
    BallCandidateCache,
    write_ball_candidate_cache,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)
from control_room_vision.homography_import import (
    FrameGroundHomography,
    GroundHomographySequence,
)


def write_labels(path: Path) -> None:
    images = [
        {"image_id": frame, "file_name": f"{frame + 1:06d}.jpg"}
        for frame in range(30)
    ]
    annotations: list[dict[str, object]] = []
    annotation_id = 1
    teams = (
        ("right", ((1, 50, 34), (2, 40, 20), (3, 30, 34), (4, 20, 48))),
        ("left", ((10, 60, 34), (11, 70, 18), (12, 80, 34), (13, 90, 50))),
    )
    for frame in range(30):
        for team, players in teams:
            for track_id, x, y in players:
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": frame,
                        "track_id": track_id,
                        "supercategory": "object",
                        "attributes": {"role": "player", "team": team},
                        "bbox_image": {
                            "x": x * 10 - 3,
                            "y": y * 10 - 8,
                            "w": 6,
                            "h": 8,
                        },
                        "bbox_pitch": {
                            "x_bottom_middle": x - 52.5,
                            "y_bottom_middle": y - 34,
                        },
                    }
                )
                annotation_id += 1
        annotations.append(
            {
                "id": annotation_id,
                "image_id": frame,
                "track_id": 99,
                "supercategory": "object",
                "attributes": {"role": "ball", "team": None},
                "bbox_image": {"x": 503, "y": 336, "w": 4, "h": 4},
                "bbox_pitch": {
                    "x_bottom_middle": -2,
                    "y_bottom_middle": 0,
                },
            }
        )
        annotation_id += 1
    path.write_text(
        json.dumps(
            {
                "info": {"version": "1.3", "name": "evaluation"},
                "images": images,
                "annotations": annotations,
            }
        )
    )


def write_v7_contract(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "experiment_id": "v7",
                "frozen_temporal_policy": {
                    "activation_threshold": 0.05,
                    "candidate_floor": 0.001,
                    "continuation_threshold": 0.001,
                    "maximum_displacement_px_per_sample": 120,
                    "nominal_frame_step": 5,
                    "maximum_gap_samples": 2,
                    "continuity_weight": 1,
                    "use_velocity": True,
                },
                "spatial_filter_policy": {
                    "pitch_margin_m": 0,
                    "maximum_homography_age_frames": 4,
                    "missing_calibration_policy": "preserve_candidates",
                    "minimum_calibration_sample_coverage": 0.9,
                },
                "tile_size": 640,
                "maximum_detections": 50,
            }
        )
    )


def test_development_batch_reconstructs_v7_tracks_and_scores_recovery(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "labels.json"
    write_labels(labels)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"source-video")
    homographies = tmp_path / "homographies.json"
    homographies.write_text(
        GroundHomographySequence(
            provider="test",
            coordinate_system="pitch_center_metres",
            projections=tuple(
                FrameGroundHomography(
                    frame_index=frame,
                    ground_homography=(
                        (10, 0, 525),
                        (0, 10, 340),
                        (0, 0, 1),
                    ),
                )
                for frame in range(30)
            ),
        ).model_dump_json()
    )
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    v7_contract = tmp_path / "v7.json"
    write_v7_contract(v7_contract)
    cache_path = tmp_path / "candidates.json.gz"
    candidates = {
        frame: (
            ()
            if frame in {10, 11, 12, 13, 14}
            else (
                ImageDetection(
                    object_class=ObjectClass.BALL,
                    confidence=0.9,
                    box=BoundingBox(
                        x_min=503,
                        y_min=336,
                        x_max=507,
                        y_max=340,
                    ),
                ),
            )
        )
        for frame in range(30)
    }
    write_ball_candidate_cache(
        BallCandidateCache(
            sequence="evaluation",
            checkpoint_sha256=sha256_file(checkpoint),
            candidate_floor=0.001,
            tile_size=640,
            maximum_detections=50,
            source_frame_indices=tuple(range(1, 31)),
            candidates_by_frame=candidates,
        ),
        cache_path,
    )
    source = BallOcclusionDevelopmentSource(
        sequence="evaluation",
        candidate_sequence="evaluation",
        labels_path=str(labels),
        labels_sha256=sha256_file(labels),
        video_path=str(video),
        video_sha256=sha256_file(video),
        candidate_cache_path=str(cache_path),
        candidate_cache_sha256=sha256_file(cache_path),
        homographies_path=str(homographies),
        homographies_sha256=sha256_file(homographies),
        source_width=1920,
        source_height=1080,
        fps=25,
        team_zero_label="right",
        team_zero_direction=1,
        camera_cut_frames=(),
    )
    contract = BallOcclusionDevelopmentContract(
        allocation=BallOcclusionSequenceAllocation(
            development_sequences=("evaluation",),
            qualification_sequence="SNGS-097",
            test_sequence="SNGS-098",
        ),
        v7_contract_path=str(v7_contract),
        v7_contract_sha256=sha256_file(v7_contract),
        v7_checkpoint_path=str(checkpoint),
        v7_checkpoint_sha256=sha256_file(checkpoint),
        sources=(source,),
    )
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(contract.model_dump_json(indent=2) + "\n")

    evidence = evaluate_ball_occlusion_development(
        contract_path=contract_path,
        repository_root=tmp_path,
        output_tracks_root=tmp_path / "recovered",
    )

    assert evidence.status == "passed"
    assert len(evidence.reports) == 1
    report = evidence.reports[0]
    assert report.sequence == "evaluation"
    assert report.status == "passed"
    assert report.evaluation.forecast_metrics.opportunities == 5
    assert report.evaluation.forecast_metrics.published == 2
    assert report.evaluation.forecast_metrics.precision == 1
    assert report.evaluation.combined_ball.recall == 0.9
    assert Path(report.recovered_tracks_path).is_file()
    assert report.recovered_tracks_sha256 == sha256_file(
        Path(report.recovered_tracks_path)
    )
