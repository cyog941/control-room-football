import cv2
import numpy as np
from control_room_vision.contracts import BoundingBox, ImageDetection, ObjectClass
from control_room_vision.teams import (
    TeamClassifier,
    TeamPrediction,
    TrackTeamConsensus,
    classify_player_detections,
    extract_kit_descriptor,
)


def solid_crop(bgr: tuple[int, int, int]) -> np.ndarray:
    return np.full((80, 40, 3), bgr, dtype=np.uint8)


def test_kit_descriptor_uses_torso_region_not_lower_shorts() -> None:
    image = solid_crop((0, 0, 255))
    image[50:, :] = (255, 255, 255)

    descriptor = extract_kit_descriptor(
        image,
        BoundingBox(x_min=0, y_min=0, x_max=40, y_max=80),
    )
    red_lab = cv2.cvtColor(np.uint8([[[0, 0, 255]]]), cv2.COLOR_BGR2LAB)[0, 0]

    assert np.linalg.norm(descriptor - red_lab.astype(np.float32)) < 5


def test_kit_descriptor_rejects_pitch_pixels_around_a_narrow_player() -> None:
    image = solid_crop((40, 130, 40))
    image[5:45, 14:26] = (240, 240, 240)

    descriptor = extract_kit_descriptor(
        image,
        BoundingBox(x_min=0, y_min=0, x_max=40, y_max=80),
    )
    white_lab = cv2.cvtColor(
        np.uint8([[[240, 240, 240]]]),
        cv2.COLOR_BGR2LAB,
    )[0, 0]

    assert np.linalg.norm(descriptor - white_lab.astype(np.float32)) < 5


def test_classifier_separates_two_kit_colours_and_rejects_ambiguous_crop() -> None:
    red = [solid_crop((0, 0, 220 + offset)) for offset in (0, 10, 20)]
    blue = [solid_crop((220 + offset, 0, 0)) for offset in (0, 10, 20)]
    classifier = TeamClassifier(max_distance=55)
    box = BoundingBox(x_min=0, y_min=0, x_max=40, y_max=80)
    classifier.fit([extract_kit_descriptor(crop, box) for crop in red + blue])

    red_prediction = classifier.predict(red[0], box)
    blue_prediction = classifier.predict(blue[0], box)
    ambiguous = classifier.predict(solid_crop((128, 128, 128)), box)

    assert red_prediction.team_id in (0, 1)
    assert blue_prediction.team_id == 1 - red_prediction.team_id
    assert ambiguous.team_id is None


def test_track_consensus_stabilizes_one_noisy_frame() -> None:
    consensus = TrackTeamConsensus()
    predictions = [
        TeamPrediction(team_id=0, confidence=0.9),
        TeamPrediction(team_id=0, confidence=0.8),
        TeamPrediction(team_id=1, confidence=0.55),
    ]

    resolved = [consensus.update(7, prediction) for prediction in predictions]

    assert resolved[-1].team_id == 0
    assert resolved[-1].confidence > 0.7


def test_frame_classifier_fits_and_assigns_tracks_from_visible_kits() -> None:
    image = np.zeros((100, 240, 3), dtype=np.uint8)
    detections = []
    for index in range(6):
        x_min = index * 40
        colour = (0, 0, 230) if index < 3 else (230, 0, 0)
        image[10:90, x_min : x_min + 30] = colour
        detections.append(
            ImageDetection(
                object_class=ObjectClass.PLAYER,
                confidence=0.9,
                box=BoundingBox(
                    x_min=x_min,
                    y_min=10,
                    x_max=x_min + 30,
                    y_max=90,
                ),
                track_id=index,
            )
        )
    classifier = TeamClassifier()

    classified = classify_player_detections(
        image,
        tuple(detections),
        classifier,
        TrackTeamConsensus(),
    )

    assert classifier.fitted
    assert {item.team_id for item in classified[:3]} != {None}
    assert classified[0].team_id == classified[2].team_id
    assert classified[3].team_id == classified[5].team_id
    assert classified[0].team_id != classified[3].team_id
