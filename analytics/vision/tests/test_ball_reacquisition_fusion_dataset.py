import pytest
from control_room_vision.ball_reacquisition_consensus_release import (
    BallReacquisitionConsensusEventPrediction,
)
from control_room_vision.ball_reacquisition_dataset import (
    BallReacquisitionCrop,
    BallReacquisitionExample,
    BallReacquisitionFeatures,
    BallReacquisitionSequenceManifest,
)
from control_room_vision.ball_reacquisition_fusion_dataset import (
    BallReacquisitionFusionDatasetArtifact,
    BallReacquisitionFusionFoldRows,
    pair_fold_rows,
    qualification_rows,
)
from control_room_vision.ball_reacquisition_training import (
    BallReacquisitionFoldPredictions,
)
from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
)


def _example(
    *,
    sequence: str,
    frame_index: int,
    label: int,
) -> BallReacquisitionExample:
    return BallReacquisitionExample(
        sequence=sequence,
        source_frame_index=frame_index,
        candidate=ImageDetection(
            object_class=ObjectClass.BALL,
            confidence=0.2,
            box=BoundingBox(
                x_min=100,
                y_min=200,
                x_max=120,
                y_max=210,
            ),
        ),
        crop=BallReacquisitionCrop(
            x_min=80,
            y_min=170,
            x_max=144,
            y_max=234,
        ),
        features=BallReacquisitionFeatures(
            detector_log_confidence=-1,
            predicted_distance_ratio=2,
            last_distance_ratio=2,
            prior_velocity_ratio=0,
            confidence_margin=0.1,
            normalized_image_y=0.4,
        ),
        reacquisition_event=True,
        label=label,
        ground_truth_center_error_px=0 if label else None,
    )


def _manifest(
    *,
    sequence: str = "A",
    frame_index: int = 10,
    label: int = 1,
) -> BallReacquisitionSequenceManifest:
    example = _example(
        sequence=sequence,
        frame_index=frame_index,
        label=label,
    )
    return BallReacquisitionSequenceManifest(
        experiment_id="ball-reacquisition-verifier-v13",
        experiment_contract_sha256="a" * 64,
        sequence=sequence,
        frames_root="frames",
        frame_width=1920,
        frame_height=1080,
        example_count=1,
        positive_count=label,
        reacquisition_event_count=1,
        positive_reacquisition_event_count=label,
        examples=(example,),
    )


def _fold(
    *,
    label: int,
    probability: float,
) -> BallReacquisitionFoldPredictions:
    return BallReacquisitionFoldPredictions(
        fold_index=0,
        held_out_sequences=("A",),
        probabilities=(probability,),
        labels=(label,),
    )


def test_pair_fold_rows_aligns_component_scores_and_geometry() -> None:
    rows = pair_fold_rows(
        scratch=_fold(label=1, probability=0.8),
        pretrained=_fold(label=1, probability=0.7),
        manifests=(_manifest(),),
    )

    assert len(rows) == 1
    assert rows[0].sequence == "A"
    assert rows[0].source_frame_index == 10
    assert rows[0].scratch_probability == 0.8
    assert rows[0].pretrained_probability == 0.7
    assert rows[0].label == 1


def test_pair_fold_rows_rejects_label_mismatch() -> None:
    with pytest.raises(ValueError, match="labels differ"):
        pair_fold_rows(
            scratch=_fold(label=1, probability=0.8),
            pretrained=_fold(label=0, probability=0.7),
            manifests=(_manifest(label=1),),
        )


def test_qualification_rows_use_prequalification_component_scores() -> None:
    predictions = (
        BallReacquisitionConsensusEventPrediction(
            source_frame_index=10,
            scratch_probability=0.81,
            pretrained_probability=0.72,
            normalized_candidate_area=0.2,
            label=1,
            accepted=True,
        ),
    )

    rows = qualification_rows(
        predictions=predictions,
        manifest=_manifest(
            sequence="SNGS-081",
            frame_index=10,
            label=1,
        ).model_copy(
            update={
                "experiment_id": "ball-reacquisition-verifier-v14",
            }
        ),
    )

    assert rows[0].sequence == "SNGS-081"
    assert rows[0].scratch_probability == 0.81
    assert rows[0].pretrained_probability == 0.72


def test_qualification_rows_reject_frame_mismatch() -> None:
    prediction = BallReacquisitionConsensusEventPrediction(
        source_frame_index=11,
        scratch_probability=0.8,
        pretrained_probability=0.7,
        normalized_candidate_area=0.2,
        label=1,
        accepted=True,
    )

    with pytest.raises(ValueError, match="order differs"):
        qualification_rows(
            predictions=(prediction,),
            manifest=_manifest(
                sequence="SNGS-081",
                frame_index=10,
                label=1,
            ).model_copy(
                update={
                    "experiment_id": "ball-reacquisition-verifier-v14",
                }
            ),
        )


def test_dataset_artifact_validates_totals_and_unique_sequences() -> None:
    row = pair_fold_rows(
        scratch=_fold(label=1, probability=0.8),
        pretrained=_fold(label=1, probability=0.7),
        manifests=(_manifest(),),
    )[0]
    group = BallReacquisitionFusionFoldRows(
        fold_index=0,
        sequences=("A",),
        rows=(row,),
    )
    artifact = BallReacquisitionFusionDatasetArtifact(
        contract_sha256="a" * 64,
        group_count=1,
        sequence_count=1,
        event_count=1,
        positive_event_count=1,
        negative_event_count=0,
        groups=(group,),
    )

    assert artifact.event_count == 1
    with pytest.raises(ValueError, match="totals differ"):
        artifact.model_copy(
            update={"event_count": 2}
        ).model_validate(
            {
                **artifact.model_dump(mode="json"),
                "event_count": 2,
            }
        )
