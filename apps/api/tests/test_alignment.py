import json
import math
from pathlib import Path
from typing import Any

import pytest
from control_room_vision.alignment import ReplayAlignment, write_replay_alignment
from pydantic import ValidationError


def valid_alignment_payload() -> dict[str, Any]:
    return {
        "alignment_id": "arsenal-liverpool-2004-video",
        "video_run_id": "professional-video",
        "replay_run_id": "arsenal-liverpool-2004",
        "video_match_id": "3749448",
        "event_match_id": "3749448",
        "method": "manual_anchor_fit",
        "anchors": [
            {
                "label": "kick-off",
                "video_timestamp_s": 10.0,
                "event_timestamp_s": 0.0,
            },
            {
                "label": "first restart",
                "video_timestamp_s": 310.0,
                "event_timestamp_s": 300.1,
            },
            {
                "label": "late first half",
                "video_timestamp_s": 610.0,
                "event_timestamp_s": 600.0,
            },
        ],
        "validated_at": "2026-07-25T12:00:00+00:00",
        "limitations": [
            "Validated only inside the anchored continuous video segment.",
        ],
    }


def valid_alignment() -> ReplayAlignment:
    return ReplayAlignment.model_validate(valid_alignment_payload())


def test_alignment_maps_event_time_only_inside_validated_segment() -> None:
    alignment = valid_alignment()

    assert alignment.status == "validated"
    assert math.isclose(alignment.video_to_event_rate, 1.0, abs_tol=0.001)
    assert alignment.maximum_residual_s < 0.1
    mapped = alignment.video_timestamp(300.0)
    assert mapped is not None
    assert math.isclose(mapped, 310.0, abs_tol=0.1)
    assert alignment.video_timestamp(700.0) is None


def test_alignment_rejects_different_match_identity() -> None:
    payload = valid_alignment_payload()
    payload["video_match_id"] = "unrelated-match"

    with pytest.raises(ValidationError, match="same match"):
        ReplayAlignment.model_validate(payload)


def test_alignment_rejects_anchor_fit_with_excessive_residual() -> None:
    payload = valid_alignment_payload()
    payload["anchors"][1]["event_timestamp_s"] = 304.0

    with pytest.raises(ValidationError, match="residual"):
        ReplayAlignment.model_validate(payload)


def test_alignment_round_trip_includes_computed_fit() -> None:
    alignment = valid_alignment()
    payload = alignment.model_dump(mode="json")

    assert payload["video_to_event_rate"] == alignment.video_to_event_rate
    assert payload["event_offset_s"] == alignment.event_offset_s
    assert payload["maximum_residual_s"] == alignment.maximum_residual_s


def test_alignment_writer_persists_inputs_without_forgable_fit(
    tmp_path: Path,
) -> None:
    path = tmp_path / "replay-alignment.json"

    write_replay_alignment(valid_alignment(), path)

    payload = json.loads(path.read_text())
    assert payload["status"] == "validated"
    assert "maximum_residual_s" not in payload
    assert ReplayAlignment.model_validate(payload).maximum_residual_s < 0.1
