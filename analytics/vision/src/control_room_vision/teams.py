"""Deterministic, inspectable kit-colour team classification."""

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from control_room_vision.contracts import (
    BoundingBox,
    ImageDetection,
    ObjectClass,
    TrackFrame,
)

FloatArray = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class TeamPrediction:
    """A team label or an explicit low-confidence unknown."""

    team_id: int | None
    confidence: float


def extract_kit_descriptor(image: NDArray[np.uint8], box: BoundingBox) -> FloatArray:
    """Describe the upper torso in CIE Lab while rejecting visible grass."""

    height, width = image.shape[:2]
    box_width = box.x_max - box.x_min
    box_height = box.y_max - box.y_min
    x_min = int(np.clip(box.x_min + box_width * 0.15, 0, width - 1))
    x_max = int(np.clip(box.x_min + box_width * 0.85, x_min + 1, width))
    y_min = int(np.clip(box.y_min + box_height * 0.08, 0, height - 1))
    y_max = int(np.clip(box.y_min + box_height * 0.55, y_min + 1, height))
    crop = image[y_min:y_max, x_min:x_max]
    if crop.size == 0:
        raise ValueError("player crop is empty")
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    pitch_pixels = (
        (hsv[:, :, 0] >= 30)
        & (hsv[:, :, 0] <= 95)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 2] >= 25)
    )
    kit_pixels = lab[~pitch_pixels]
    minimum_pixels = max(8, int(lab.shape[0] * lab.shape[1] * 0.15))
    if len(kit_pixels) < minimum_pixels:
        kit_pixels = lab.reshape(-1, 3)
    return np.asarray(np.median(kit_pixels, axis=0), dtype=np.float32)


@dataclass(slots=True)
class TeamClassifier:
    """Two-cluster kit classifier with deterministic initialization."""

    max_distance: float = 55.0
    min_margin: float = 0.15
    centroids: FloatArray | None = field(default=None, init=False)

    @property
    def fitted(self) -> bool:
        return self.centroids is not None

    def fit(self, descriptors: list[FloatArray]) -> None:
        values = np.asarray(descriptors, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 3:
            raise ValueError("at least two three-channel kit descriptors are required")
        pairwise = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=2)
        first_index, second_index = np.unravel_index(np.argmax(pairwise), pairwise.shape)
        if float(pairwise[first_index, second_index]) < 1e-6:
            raise ValueError("kit descriptors do not contain two distinct colours")
        centroids = values[[first_index, second_index]].copy()
        for _ in range(20):
            distances = np.linalg.norm(values[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(distances, axis=1)
            if any(not np.any(labels == team_id) for team_id in (0, 1)):
                raise ValueError("kit clustering produced an empty team")
            updated = np.stack(
                [np.mean(values[labels == team_id], axis=0) for team_id in (0, 1)]
            ).astype(np.float32)
            if np.allclose(updated, centroids):
                break
            centroids = updated
        self.centroids = centroids

    def predict_descriptor(self, descriptor: FloatArray) -> TeamPrediction:
        if self.centroids is None:
            return TeamPrediction(team_id=None, confidence=0.0)
        distances = np.linalg.norm(self.centroids - descriptor[None, :], axis=1)
        order = np.argsort(distances)
        nearest, other = int(order[0]), int(order[1])
        margin = float((distances[other] - distances[nearest]) / max(distances[other], 1e-6))
        if float(distances[nearest]) > self.max_distance or margin < self.min_margin:
            return TeamPrediction(team_id=None, confidence=max(0.0, margin))
        return TeamPrediction(team_id=nearest, confidence=float(np.clip(margin, 0.0, 1.0)))

    def predict(self, image: NDArray[np.uint8], box: BoundingBox) -> TeamPrediction:
        return self.predict_descriptor(extract_kit_descriptor(image, box))


@dataclass(slots=True)
class TrackTeamConsensus:
    """Accumulate confidence by track to resist frame-level colour noise."""

    _scores: dict[int, FloatArray] = field(
        default_factory=lambda: dict[int, FloatArray]()
    )

    def update(self, track_id: int, prediction: TeamPrediction) -> TeamPrediction:
        scores = self._scores.setdefault(track_id, np.zeros(2, dtype=np.float32))
        if prediction.team_id is not None:
            scores[prediction.team_id] += prediction.confidence
        total = float(np.sum(scores))
        if total <= 0:
            return TeamPrediction(team_id=None, confidence=0.0)
        team_id = int(np.argmax(scores))
        return TeamPrediction(team_id=team_id, confidence=float(scores[team_id] / total))


def classify_player_detections(
    image: NDArray[np.uint8],
    detections: tuple[ImageDetection, ...],
    classifier: TeamClassifier,
    consensus: TrackTeamConsensus,
    *,
    min_fit_samples: int = 6,
) -> tuple[ImageDetection, ...]:
    """Fit on the first sufficiently populated frame and label player tracks."""

    players = [
        detection
        for detection in detections
        if detection.object_class is ObjectClass.PLAYER
    ]
    if not classifier.fitted and len(players) >= min_fit_samples:
        try:
            classifier.fit(
                [extract_kit_descriptor(image, detection.box) for detection in players]
            )
        except ValueError:
            return detections
    if not classifier.fitted:
        return detections

    classified: list[ImageDetection] = []
    for detection in detections:
        if detection.object_class is not ObjectClass.PLAYER:
            classified.append(detection)
            continue
        prediction = classifier.predict(image, detection.box)
        if detection.track_id is not None:
            prediction = consensus.update(detection.track_id, prediction)
        classified.append(detection.model_copy(update={"team_id": prediction.team_id}))
    return tuple(classified)


def reclassify_track_frame(
    image: NDArray[np.uint8],
    frame: TrackFrame,
    classifier: TeamClassifier,
    consensus: TrackTeamConsensus,
) -> TrackFrame:
    """Reapply kit classification to persisted image-space detections."""

    object_indices: list[int] = []
    detections: list[ImageDetection] = []
    for index, item in enumerate(frame.objects):
        if item.image_box is None:
            continue
        object_indices.append(index)
        detections.append(
            ImageDetection(
                object_class=item.object_class,
                confidence=item.confidence,
                box=item.image_box,
                track_id=item.track_id,
                team_id=None,
            )
        )
    classified = classify_player_detections(
        image,
        tuple(detections),
        classifier,
        consensus,
    )
    objects = list(frame.objects)
    for index, detection in zip(
        object_indices,
        classified,
        strict=True,
    ):
        objects[index] = objects[index].model_copy(
            update={"team_id": detection.team_id}
        )
    return frame.model_copy(update={"objects": tuple(objects)})
