from control_room_api.decisions import AnalystDecision
from control_room_api.halftime import build_halftime_brief
from control_room_vision.alerts import TacticalAlert


def alert(alert_id: str, alert_type: str, title: str) -> TacticalAlert:
    return TacticalAlert.model_validate(
        {
            "alert_id": alert_id,
            "alert_type": alert_type,
            "title": title,
            "summary": "Measured evidence crossed the review threshold.",
            "review_action": "Review the supporting possessions.",
            "priority": 80,
            "confidence": 0.8,
            "triggering_metric": "fixture_metric",
            "baseline": 0.2,
            "current_value": 0.4,
            "sample_size": 5,
            "supporting_possession_ids": [10, 11, 12, 13, 14],
            "created_sequence": 100,
            "limitations": "Event-data evidence only.",
        }
    )


def decision(
    alert_snapshot: TacticalAlert,
    *,
    status: str,
    note: str = "",
) -> AnalystDecision:
    return AnalystDecision.model_validate(
        {
            "replay_id": "replay-1",
            "alert_id": alert_snapshot.alert_id,
            "status": status,
            "note": note,
            "sequence": alert_snapshot.created_sequence,
            "decided_at": "2026-07-24T12:00:00+00:00",
            "alert": alert_snapshot.model_dump(mode="json"),
        }
    )


def test_halftime_brief_uses_approved_evidence_and_excludes_dismissals() -> None:
    confirmed = decision(
        alert("sterile:1", "sterile_control", "Possession is not becoming threat"),
        status="confirmed",
        note="Increase occupation between the lines.",
    )
    pinned = decision(
        alert(
            "neutralization:1",
            "neutralization_confirmation",
            "The opponent's primary route remains contained",
        ),
        status="pinned",
    )
    dismissed = decision(
        alert(
            "transition:1",
            "transition_exposure",
            "Transition exposure is above the plan limit",
        ),
        status="dismissed",
    )

    brief = build_halftime_brief(
        "replay-1",
        [confirmed, pinned, dismissed],
    )

    item_ids = {
        item.alert_id
        for section in brief.sections
        for item in section.items
    }
    assert item_ids == {"sterile:1", "neutralization:1"}
    assert brief.approved_evidence_count == 2
    assert brief.dismissed_evidence_count == 1
    assert brief.sections[0].section_id == "what_is_working"
    assert brief.sections[0].items[0].alert_id == "neutralization:1"
    assert brief.sections[1].section_id == "possible_responses"
    assert brief.sections[1].items[0].note == (
        "Increase occupation between the lines."
    )
    assert brief.sections[1].items[0].supporting_possession_ids == (
        10,
        11,
        12,
        13,
        14,
    )


def test_halftime_brief_excludes_legacy_decision_without_evidence() -> None:
    legacy = AnalystDecision.model_validate(
        {
            "replay_id": "replay-1",
            "alert_id": "sterile:legacy",
            "status": "pinned",
            "note": "Saved before evidence snapshots were introduced.",
            "sequence": 100,
            "decided_at": "2026-07-24T12:00:00+00:00",
        }
    )

    brief = build_halftime_brief("replay-1", [legacy])

    assert brief.approved_evidence_count == 0
    assert brief.dismissed_evidence_count == 0
    assert brief.sections == ()


def test_halftime_brief_groups_player_and_block_changes_together() -> None:
    player = decision(
        alert(
            "player:1",
            "key_player_involvement_shift",
            "Key-player involvement changed",
        ),
        status="confirmed",
    )
    block = decision(
        alert(
            "block:1",
            "defensive_block_change",
            "Defensive-action zone shifted",
        ),
        status="pinned",
    )

    brief = build_halftime_brief("replay-1", [player, block])

    assert len(brief.sections) == 1
    assert brief.sections[0].section_id == "what_changed"
    assert [item.alert_id for item in brief.sections[0].items] == [
        "player:1",
        "block:1",
    ]
