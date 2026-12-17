"""SoccerNet Game State ground truth and pitch-localization evaluation."""

from collections import defaultdict
from pathlib import Path
from typing import Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from control_room_vision.contracts import (
    BoundingBox,
    CalibrationSource,
    FrameQuality,
    ObjectClass,
    TrackedObject,
    TrackFrame,
)
from control_room_vision.evaluation import intersection_over_union


class GameStateModel(BaseModel):
    """Immutable contract for professional-footage benchmark evidence."""

    model_config = ConfigDict(frozen=True)


class _RawInfo(BaseModel):
    version: str
    name: str


class _RawImage(BaseModel):
    image_id: str | int
    file_name: str


class _RawAttributes(BaseModel):
    role: str | None = None
    team: str | None = None


class _RawImageBox(BaseModel):
    x: float
    y: float
    w: float
    h: float


class _RawPitchBox(BaseModel):
    x_bottom_middle: float
    y_bottom_middle: float


class _RawAnnotation(BaseModel):
    id: str | int
    image_id: str | int
    track_id: int | None = None
    supercategory: str
    attributes: _RawAttributes | None = None
    bbox_image: _RawImageBox | None = None
    bbox_pitch: _RawPitchBox | None = None


class _RawSequence(BaseModel):
    info: _RawInfo
    images: tuple[_RawImage, ...]
    annotations: tuple[_RawAnnotation, ...]


class GameStateAnnotation(GameStateModel):
    """One SoccerNet person with image and authoritative pitch position."""

    frame_index: int = Field(ge=0)
    detection_id: str = Field(min_length=1)
    track_id: int = Field(ge=0)
    object_class: ObjectClass
    box: BoundingBox
    pitch_x: float = Field(ge=0, le=105)
    pitch_y: float = Field(ge=0, le=68)
    team_label: Literal["left", "right"] | None = None


class GameStateSequence(GameStateModel):
    """Parsed metadata and person annotations for one SoccerNet sequence."""

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    annotations: tuple[GameStateAnnotation, ...]


class PitchLocalizationBenchmark(GameStateModel):
    """Ground-truth result that decides whether a camera map is validated."""

    schema_version: Literal["1.0"] = "1.0"
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    sequence: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    status: Literal["passed", "failed"]
    image_matches: int = Field(ge=0)
    mapped_matches: int = Field(ge=0)
    mapping_coverage: float = Field(ge=0, le=1)
    median_error_m: float | None = Field(default=None, ge=0)
    p95_error_m: float | None = Field(default=None, ge=0)
    within_5m_rate: float | None = Field(default=None, ge=0, le=1)
    reasons: tuple[str, ...] = ()


class TeamClassificationBenchmark(GameStateModel):
    """Permutation-safe team grouping result on professional footage."""

    schema_version: Literal["1.0"] = "1.0"
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    sequence: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    status: Literal["passed", "failed"]
    image_matches: int = Field(ge=0)
    classified_matches: int = Field(ge=0)
    classification_coverage: float = Field(ge=0, le=1)
    permutation_invariant_accuracy: float | None = Field(default=None, ge=0, le=1)
    team_zero_label: Literal["left", "right"] | None = None
    reasons: tuple[str, ...] = ()


class BallDetectionBenchmark(GameStateModel):
    """Frame-level ball presence and image-localization benchmark."""

    schema_version: Literal["1.0"] = "1.0"
    dataset: Literal["SoccerNet Game State"] = "SoccerNet Game State"
    sequence: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    status: Literal["passed", "failed"]
    ground_truth_ball_frames: int = Field(ge=0)
    predicted_ball_frames: int = Field(ge=0)
    coobserved_ball_frames: int = Field(ge=0)
    image_matched_ball_frames: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    median_center_error_px: float | None = Field(default=None, ge=0)
    p95_center_error_px: float | None = Field(default=None, ge=0)
    mapped_image_matches: int = Field(ge=0)
    median_pitch_error_m: float | None = Field(default=None, ge=0)
    reasons: tuple[str, ...] = ()


_OBJECT_ROLES = {
    "ball": ObjectClass.BALL,
    "player": ObjectClass.PLAYER,
    "goalkeeper": ObjectClass.GOALKEEPER,
    "referee": ObjectClass.REFEREE,
}


def parse_soccernet_gamestate(path: Path) -> GameStateSequence:
    """Parse SoccerNet Game State v1.3 person boxes and pitch coordinates."""

    payload = _RawSequence.model_validate_json(path.read_text())
    frame_by_image_id = {
        str(image.image_id): int(Path(image.file_name).stem) - 1
        for image in payload.images
    }

    annotations: list[GameStateAnnotation] = []
    for raw in payload.annotations:
        if raw.supercategory != "object":
            continue
        role = raw.attributes.role if raw.attributes is not None else None
        object_class = _OBJECT_ROLES.get(str(role))
        image_box = raw.bbox_image
        pitch_box = raw.bbox_pitch
        image_id = str(raw.image_id)
        if (
            object_class is None
            or image_id not in frame_by_image_id
            or image_box is None
            or pitch_box is None
            or raw.track_id is None
        ):
            continue
        x = image_box.x
        y = image_box.y
        width = image_box.w
        height = image_box.h
        centered_pitch_x = pitch_box.x_bottom_middle
        centered_pitch_y = pitch_box.y_bottom_middle
        if not (
            -52.5 <= centered_pitch_x <= 52.5
            and -34.0 <= centered_pitch_y <= 34.0
        ):
            continue
        pitch_x = centered_pitch_x + 52.5
        pitch_y = centered_pitch_y + 34.0
        annotations.append(
            GameStateAnnotation(
                frame_index=frame_by_image_id[image_id],
                detection_id=str(raw.id),
                track_id=raw.track_id,
                object_class=object_class,
                box=BoundingBox(
                    x_min=x,
                    y_min=y,
                    x_max=x + width,
                    y_max=y + height,
                ),
                pitch_x=pitch_x,
                pitch_y=pitch_y,
                team_label=(
                    cast(Literal["left", "right"], raw.attributes.team)
                    if raw.attributes is not None
                    and raw.attributes.team in {"left", "right"}
                    else None
                ),
            )
        )
    return GameStateSequence(
        name=payload.info.name,
        version=payload.info.version,
        annotations=tuple(annotations),
    )


def parse_soccernet_ball_image_truth(
    path: Path,
    *,
    frame_indices: tuple[int, ...],
) -> dict[int, tuple[BoundingBox, ...]]:
    """Read ball image boxes without requiring a valid pitch coordinate."""

    payload = _RawSequence.model_validate_json(path.read_text())
    requested = set(frame_indices)
    frame_by_image_id = {
        str(image.image_id): int(Path(image.file_name).stem) - 1
        for image in payload.images
    }
    result: dict[int, list[BoundingBox]] = {
        frame_index: [] for frame_index in requested
    }
    for annotation in payload.annotations:
        role = (
            annotation.attributes.role
            if annotation.attributes is not None
            else None
        )
        frame_index = frame_by_image_id.get(str(annotation.image_id))
        image_box = annotation.bbox_image
        if (
            role != "ball"
            or frame_index not in requested
            or image_box is None
        ):
            continue
        result[frame_index].append(
            BoundingBox(
                x_min=image_box.x,
                y_min=image_box.y,
                x_max=image_box.x + image_box.w,
                y_max=image_box.y + image_box.h,
            )
        )
    return {
        frame_index: tuple(boxes)
        for frame_index, boxes in sorted(result.items())
    }


def build_reference_track_frames(
    sequence: GameStateSequence,
    *,
    fps: float,
    source_width: int,
    source_height: int,
    team_zero_label: Literal["left", "right"],
) -> list[TrackFrame]:
    """Build an explicitly annotated reference replay for tactical-rule tests."""

    if fps <= 0:
        raise ValueError("reference replay fps must be positive")
    if source_width <= 0 or source_height <= 0:
        raise ValueError("reference replay dimensions must be positive")
    team_ids = {
        team_zero_label: 0,
        "right" if team_zero_label == "left" else "left": 1,
    }
    by_frame: dict[int, list[GameStateAnnotation]] = defaultdict(list)
    for annotation in sequence.annotations:
        by_frame[annotation.frame_index].append(annotation)

    frames: list[TrackFrame] = []
    for frame_index, annotations in sorted(by_frame.items()):
        people = sum(
            annotation.object_class
            in {ObjectClass.PLAYER, ObjectClass.GOALKEEPER}
            for annotation in annotations
        )
        objects = tuple(
            TrackedObject(
                track_id=annotation.track_id,
                object_class=annotation.object_class,
                team_id=(
                    team_ids[annotation.team_label]
                    if annotation.team_label is not None
                    else None
                ),
                confidence=1.0,
                image_box=annotation.box,
                image_x=(annotation.box.x_min + annotation.box.x_max) / 2,
                image_y=annotation.box.y_max,
                pitch_x=annotation.pitch_x,
                pitch_y=annotation.pitch_y,
            )
            for annotation in annotations
        )
        frames.append(
            TrackFrame(
                match_id=sequence.name,
                frame_index=frame_index,
                timestamp_s=frame_index / fps,
                source_width=source_width,
                source_height=source_height,
                quality=FrameQuality(
                    perception=1.0,
                    calibration=1.0,
                    calibration_source=CalibrationSource.PROFESSIONAL_ANNOTATION,
                    visibility=min(1.0, people / 22),
                    usable=True,
                ),
                objects=objects,
            )
        )
    return frames


def evaluate_pitch_localization(
    frames: list[TrackFrame],
    ground_truth: GameStateSequence,
    *,
    minimum_iou: float = 0.5,
    minimum_matches: int = 20,
    minimum_mapping_coverage: float = 0.8,
    maximum_median_error_m: float = 3.0,
    maximum_p95_error_m: float = 8.0,
) -> PitchLocalizationBenchmark:
    """Match visible people in image space, then measure pitch-coordinate error."""

    truth_by_frame: dict[int, list[GameStateAnnotation]] = defaultdict(list)
    for annotation in ground_truth.annotations:
        truth_by_frame[annotation.frame_index].append(annotation)

    image_matches = 0
    errors: list[float] = []
    person_classes = {
        ObjectClass.PLAYER,
        ObjectClass.GOALKEEPER,
        ObjectClass.REFEREE,
    }
    for frame in frames:
        available_truth = truth_by_frame.get(frame.frame_index, [])
        unmatched = set(range(len(available_truth)))
        predictions = sorted(
            (
                item
                for item in frame.objects
                if item.object_class in person_classes and item.image_box is not None
            ),
            key=lambda item: item.confidence,
            reverse=True,
        )
        for prediction in predictions:
            if prediction.image_box is None:
                continue
            candidates = [
                (
                    intersection_over_union(
                        prediction.image_box,
                        available_truth[index].box,
                    ),
                    index,
                )
                for index in unmatched
            ]
            best_iou, best_index = max(candidates, default=(0.0, -1))
            if best_iou < minimum_iou:
                continue
            matched = available_truth[best_index]
            unmatched.remove(best_index)
            image_matches += 1
            if prediction.pitch_x is not None and prediction.pitch_y is not None:
                errors.append(
                    float(
                        np.hypot(
                            prediction.pitch_x - matched.pitch_x,
                            prediction.pitch_y - matched.pitch_y,
                        )
                    )
                )

    mapped_matches = len(errors)
    mapping_coverage = mapped_matches / image_matches if image_matches else 0.0
    median_error = float(np.median(errors)) if errors else None
    p95_error = float(np.percentile(errors, 95)) if errors else None
    within_5m_rate = (
        float(np.mean(np.asarray(errors, dtype=np.float32) <= 5.0))
        if errors
        else None
    )
    reasons: list[str] = []
    if image_matches < minimum_matches:
        reasons.append("insufficient_image_matches")
    if mapping_coverage < minimum_mapping_coverage:
        reasons.append("mapping_coverage_below_threshold")
    if median_error is None or median_error > maximum_median_error_m:
        reasons.append("median_pitch_error_above_threshold")
    if p95_error is None or p95_error > maximum_p95_error_m:
        reasons.append("p95_pitch_error_above_threshold")
    return PitchLocalizationBenchmark(
        sequence=ground_truth.name,
        dataset_version=ground_truth.version,
        status="failed" if reasons else "passed",
        image_matches=image_matches,
        mapped_matches=mapped_matches,
        mapping_coverage=mapping_coverage,
        median_error_m=median_error,
        p95_error_m=p95_error,
        within_5m_rate=within_5m_rate,
        reasons=tuple(reasons),
    )


def evaluate_ball_detection(
    frames: list[TrackFrame],
    ground_truth: GameStateSequence,
    *,
    minimum_ground_truth_frames: int = 20,
    minimum_precision: float = 0.8,
    minimum_recall: float = 0.7,
    maximum_center_error_px: float = 25,
) -> BallDetectionBenchmark:
    """Measure whether the published ball is the annotated ball."""

    frame_indices = {frame.frame_index for frame in frames}
    truth_by_frame: dict[int, list[GameStateAnnotation]] = defaultdict(list)
    for annotation in ground_truth.annotations:
        if (
            annotation.frame_index in frame_indices
            and annotation.object_class is ObjectClass.BALL
        ):
            truth_by_frame[annotation.frame_index].append(annotation)
    predicted_frames = 0
    coobserved_frames = 0
    matched_frames = 0
    center_errors: list[float] = []
    pitch_errors: list[float] = []
    for frame in frames:
        predictions = [
            item
            for item in frame.objects
            if item.object_class is ObjectClass.BALL
            and item.image_box is not None
        ]
        if predictions:
            predicted_frames += 1
        available_truth = truth_by_frame.get(frame.frame_index, [])
        if not predictions or not available_truth:
            continue
        coobserved_frames += 1
        prediction = max(predictions, key=lambda item: item.confidence)
        if prediction.image_box is None:
            continue
        prediction_x = (
            prediction.image_box.x_min + prediction.image_box.x_max
        ) / 2
        prediction_y = (
            prediction.image_box.y_min + prediction.image_box.y_max
        ) / 2
        center_error, matched = min(
            (
                (
                    float(
                        np.hypot(
                            prediction_x
                            - (item.box.x_min + item.box.x_max) / 2,
                            prediction_y
                            - (item.box.y_min + item.box.y_max) / 2,
                        )
                    ),
                    item,
                )
                for item in available_truth
            ),
            key=lambda value: value[0],
        )
        center_errors.append(center_error)
        if center_error > maximum_center_error_px:
            continue
        matched_frames += 1
        if prediction.pitch_x is not None and prediction.pitch_y is not None:
            pitch_errors.append(
                float(
                    np.hypot(
                        prediction.pitch_x - matched.pitch_x,
                        prediction.pitch_y - matched.pitch_y,
                    )
                )
            )
    ground_truth_frames = len(truth_by_frame)
    precision = (
        matched_frames / predicted_frames if predicted_frames else 0.0
    )
    recall = (
        matched_frames / ground_truth_frames if ground_truth_frames else 0.0
    )
    reasons: list[str] = []
    if ground_truth_frames < minimum_ground_truth_frames:
        reasons.append("insufficient_ground_truth_ball_frames")
    if precision < minimum_precision:
        reasons.append("ball_precision_below_threshold")
    if recall < minimum_recall:
        reasons.append("ball_recall_below_threshold")
    return BallDetectionBenchmark(
        sequence=ground_truth.name,
        dataset_version=ground_truth.version,
        status="failed" if reasons else "passed",
        ground_truth_ball_frames=ground_truth_frames,
        predicted_ball_frames=predicted_frames,
        coobserved_ball_frames=coobserved_frames,
        image_matched_ball_frames=matched_frames,
        precision=precision,
        recall=recall,
        median_center_error_px=(
            float(np.median(center_errors)) if center_errors else None
        ),
        p95_center_error_px=(
            float(np.percentile(center_errors, 95))
            if center_errors
            else None
        ),
        mapped_image_matches=len(pitch_errors),
        median_pitch_error_m=(
            float(np.median(pitch_errors)) if pitch_errors else None
        ),
        reasons=tuple(reasons),
    )


def evaluate_team_classification(
    frames: list[TrackFrame],
    ground_truth: GameStateSequence,
    *,
    minimum_iou: float = 0.5,
    minimum_matches: int = 20,
    minimum_classification_coverage: float = 0.8,
    minimum_accuracy: float = 0.9,
) -> TeamClassificationBenchmark:
    """Score two-team clustering while allowing arbitrary cluster-ID order."""

    truth_by_frame: dict[int, list[GameStateAnnotation]] = defaultdict(list)
    for annotation in ground_truth.annotations:
        if annotation.team_label is not None:
            truth_by_frame[annotation.frame_index].append(annotation)

    image_matches = 0
    classified_pairs: list[tuple[int, Literal["left", "right"]]] = []
    person_classes = {
        ObjectClass.PLAYER,
        ObjectClass.GOALKEEPER,
    }
    for frame in frames:
        available_truth = truth_by_frame.get(frame.frame_index, [])
        unmatched = set(range(len(available_truth)))
        predictions = sorted(
            (
                item
                for item in frame.objects
                if item.object_class in person_classes and item.image_box is not None
            ),
            key=lambda item: item.confidence,
            reverse=True,
        )
        for prediction in predictions:
            if prediction.image_box is None:
                continue
            candidates = [
                (
                    intersection_over_union(
                        prediction.image_box,
                        available_truth[index].box,
                    ),
                    index,
                )
                for index in unmatched
            ]
            best_iou, best_index = max(candidates, default=(0.0, -1))
            if best_iou < minimum_iou:
                continue
            matched = available_truth[best_index]
            unmatched.remove(best_index)
            image_matches += 1
            if prediction.team_id is not None and matched.team_label is not None:
                classified_pairs.append((prediction.team_id, matched.team_label))

    classified_matches = len(classified_pairs)
    coverage = classified_matches / image_matches if image_matches else 0.0
    accuracy: float | None = None
    team_zero_label: Literal["left", "right"] | None = None
    if classified_pairs:
        zero_left_correct = sum(
            (team_id == 0 and label == "left")
            or (team_id == 1 and label == "right")
            for team_id, label in classified_pairs
        )
        zero_right_correct = classified_matches - zero_left_correct
        if zero_left_correct >= zero_right_correct:
            team_zero_label = "left"
            accuracy = zero_left_correct / classified_matches
        else:
            team_zero_label = "right"
            accuracy = zero_right_correct / classified_matches

    reasons: list[str] = []
    if image_matches < minimum_matches:
        reasons.append("insufficient_image_matches")
    if coverage < minimum_classification_coverage:
        reasons.append("classification_coverage_below_threshold")
    if accuracy is None or accuracy < minimum_accuracy:
        reasons.append("team_accuracy_below_threshold")
    return TeamClassificationBenchmark(
        sequence=ground_truth.name,
        dataset_version=ground_truth.version,
        status="failed" if reasons else "passed",
        image_matches=image_matches,
        classified_matches=classified_matches,
        classification_coverage=coverage,
        permutation_invariant_accuracy=accuracy,
        team_zero_label=team_zero_label,
        reasons=tuple(reasons),
    )
