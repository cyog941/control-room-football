from pathlib import Path

import pytest
import torch
from control_room_vision.ball_reacquisition_fusion import (
    FUSION_FEATURE_NAMES,
    BallReacquisitionFusionFeatures,
    BallReacquisitionFusionRow,
    predict_fusion_probabilities,
    train_fusion_model,
)
from control_room_vision.ball_reacquisition_fusion_dataset import (
    BallReacquisitionFusionFoldRows,
)
from control_room_vision.ball_reacquisition_fusion_training import (
    load_final_fusion_checkpoint,
    save_final_fusion_checkpoint,
    train_fusion_outer_folds,
)


def _row(
    *,
    sequence: str,
    frame_index: int,
    score: float,
    label: int,
) -> BallReacquisitionFusionRow:
    return BallReacquisitionFusionRow(
        sequence=sequence,
        source_frame_index=frame_index,
        scratch_probability=min(max(score, 0), 1),
        pretrained_probability=min(max(score, 0), 1),
        features=BallReacquisitionFusionFeatures(
            scratch_logit=score,
            pretrained_logit=score,
            log_normalized_candidate_area=score - 5,
            normalized_image_y=0.5,
            perspective_interaction=(score - 5) * 0.5,
            absolute_log_aspect_ratio=0,
        ),
        label=label,
    )


def _groups() -> tuple[BallReacquisitionFusionFoldRows, ...]:
    return tuple(
        BallReacquisitionFusionFoldRows(
            fold_index=index,
            sequences=(sequence,),
            rows=(
                _row(
                    sequence=sequence,
                    frame_index=1,
                    score=-2,
                    label=0,
                ),
                _row(
                    sequence=sequence,
                    frame_index=2,
                    score=2,
                    label=1,
                ),
            ),
        )
        for index, sequence in enumerate(("A", "B", "C"))
    )


def test_outer_fold_never_fits_held_out_rows() -> None:
    folds = train_fusion_outer_folds(
        groups=_groups(),
        seed=41,
        l2_penalty=0.1,
    )

    assert len(folds) == 3
    for fold in folds:
        assert not set(fold.training_sequences) & set(
            fold.held_out_sequences
        )
        assert len(fold.probabilities) == 2


def test_outer_fold_training_is_deterministic() -> None:
    first = train_fusion_outer_folds(
        groups=_groups(),
        seed=41,
        l2_penalty=0.1,
    )
    second = train_fusion_outer_folds(
        groups=_groups(),
        seed=41,
        l2_penalty=0.1,
    )

    assert first == second


def test_final_checkpoint_round_trip_preserves_predictions(
    tmp_path: Path,
) -> None:
    rows = tuple(row for group in _groups() for row in group.rows)
    trained = train_fusion_model(rows=rows, seed=41, l2_penalty=0.1)
    path = tmp_path / "fusion.pt"
    save_final_fusion_checkpoint(
        path=path,
        trained=trained,
        contract_sha256="a" * 64,
        dataset_sha256="b" * 64,
        cross_validation_sha256="c" * 64,
        probability_threshold=0.5,
        seed=41,
        l2_penalty=0.1,
    )

    checkpoint, loaded = load_final_fusion_checkpoint(path)

    assert checkpoint["experiment_id"] == (
        "ball-reacquisition-verifier-v15"
    )
    assert checkpoint["feature_names"] == FUSION_FEATURE_NAMES
    assert checkpoint["l2_penalty"] == 0.1
    assert sum(
        parameter.numel() for parameter in loaded.model.parameters()
    ) == 7
    assert predict_fusion_probabilities(
        trained=trained,
        rows=rows,
    ) == pytest.approx(
        predict_fusion_probabilities(
            trained=loaded,
            rows=rows,
        )
    )


def test_final_checkpoint_is_write_once(tmp_path: Path) -> None:
    rows = tuple(row for group in _groups() for row in group.rows)
    trained = train_fusion_model(rows=rows)
    path = tmp_path / "fusion.pt"
    kwargs = {
        "path": path,
        "trained": trained,
        "contract_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "cross_validation_sha256": "c" * 64,
        "probability_threshold": 0.5,
        "seed": 41,
        "l2_penalty": 0.1,
    }
    save_final_fusion_checkpoint(**kwargs)

    with pytest.raises(FileExistsError, match="already exists"):
        save_final_fusion_checkpoint(**kwargs)


def test_loaded_checkpoint_requires_seven_parameters(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"experiment_id": "bad"}, path)

    with pytest.raises(ValueError, match="checkpoint"):
        load_final_fusion_checkpoint(path)
