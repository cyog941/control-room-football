import csv
import json
from pathlib import Path

from control_room_vision.ball_training import (
    BallTrainingConfig,
    build_ball_training_evidence,
    select_best_validation_epoch,
    write_ball_training_evidence,
)


def write_results_fixture(path: Path) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "epoch",
                "metrics/precision(B)",
                "metrics/recall(B)",
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)",
            ),
        )
        writer.writeheader()
        writer.writerows(
            (
                {
                    "epoch": "1",
                    "metrics/precision(B)": "0.80",
                    "metrics/recall(B)": "0.40",
                    "metrics/mAP50(B)": "0.60",
                    "metrics/mAP50-95(B)": "0.20",
                },
                {
                    "epoch": "2",
                    "metrics/precision(B)": "0.70",
                    "metrics/recall(B)": "0.60",
                    "metrics/mAP50(B)": "0.55",
                    "metrics/mAP50-95(B)": "0.30",
                },
            )
        )


def test_checkpoint_selection_uses_validation_map50_95_only(tmp_path: Path) -> None:
    results = tmp_path / "results.csv"
    write_results_fixture(results)

    selected = select_best_validation_epoch(results)

    assert selected.epoch == 2
    assert selected.precision == 0.70
    assert selected.recall == 0.60
    assert selected.map50 == 0.55
    assert selected.map50_95 == 0.30


def test_training_config_never_opens_the_test_split() -> None:
    config = BallTrainingConfig(
        run_id="ball-v2",
        dataset_yaml=Path("data/processed/ball-v2/dataset.yaml"),
        dataset_manifest=Path("data/processed/ball-v2/manifest.json"),
        pretrained_weights=Path("models/yolo26n.pt"),
        output_root=Path("artifacts/ball-training"),
        epochs=12,
        patience=7,
        batch_size=8,
        device="mps",
    )

    arguments = config.ultralytics_arguments()

    assert arguments["data"] == "data/processed/ball-v2/dataset.yaml"
    assert arguments["split"] == "val"
    assert arguments["epochs"] == 12
    assert arguments["patience"] == 7
    assert arguments["batch"] == 8
    assert arguments["imgsz"] == 640
    assert arguments["device"] == "mps"
    assert "test" not in arguments.values()


def test_checkpoint_continuation_loads_the_complete_owned_model() -> None:
    config = BallTrainingConfig(
        run_id="ball-v7",
        dataset_yaml=Path("data/processed/ball-v7/dataset.yaml"),
        dataset_manifest=Path("data/processed/ball-v7/manifest.json"),
        pretrained_weights=Path("artifacts/ball-v3/weights/best.pt"),
        output_root=Path("artifacts/ball-training"),
        initialization_mode="checkpoint_continue",
    )

    assert config.model_source() == Path("artifacts/ball-v3/weights/best.pt")
    assert config.requires_architecture_transfer is False


def test_training_evidence_records_validation_without_test_metrics(
    tmp_path: Path,
) -> None:
    dataset_manifest = tmp_path / "manifest.json"
    dataset_manifest.write_text('{"schema_version":"2.0"}\n')
    pretrained = tmp_path / "base.pt"
    pretrained.write_bytes(b"base model")
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"trained model")
    results = tmp_path / "results.csv"
    write_results_fixture(results)
    config = BallTrainingConfig(
        run_id="ball-v2",
        dataset_yaml=tmp_path / "dataset.yaml",
        dataset_manifest=dataset_manifest,
        pretrained_weights=pretrained,
        output_root=tmp_path / "runs",
        epochs=2,
        batch_size=8,
        device="cpu",
    )

    evidence = build_ball_training_evidence(
        config=config,
        results_csv=results,
        best_checkpoint=checkpoint,
        dependency_versions={"ultralytics": "8.4.104"},
        hardware="Darwin arm64",
    )
    output = tmp_path / "training-evidence.json"
    write_ball_training_evidence(evidence, output)

    payload = json.loads(output.read_text())
    assert payload["checkpoint_selection"] == "validation_mAP50-95"
    assert payload["selected_validation"]["epoch"] == 2
    assert payload["test_status"] == "not_evaluated"
    assert "test_metrics" not in payload
    assert len(payload["dataset_manifest_sha256"]) == 64
    assert len(payload["best_checkpoint_sha256"]) == 64
