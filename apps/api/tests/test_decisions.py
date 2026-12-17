from pathlib import Path

from control_room_api.decisions import AnalystDecision, DecisionStore
from control_room_vision.alerts import TacticalAlert


def test_store_reads_legacy_time_bucket_decision_as_tactical_condition(
    tmp_path: Path,
) -> None:
    alert = TacticalAlert(
        alert_id="sterile_control:3749448:12",
        alert_type="sterile_control",
        title="Possession is not becoming threat",
        summary="Repeated possessions produced no shot.",
        review_action="Review the supporting possessions.",
        priority=60,
        confidence=0.8,
        triggering_metric="10m_shot_xg_per_possession",
        baseline=0.01,
        current_value=0.0,
        sample_size=8,
        supporting_possession_ids=(1, 2, 3, 4, 5),
        created_sequence=500,
        limitations="Event-data evidence only.",
    )
    legacy = AnalystDecision(
        replay_id="arsenal-liverpool-2004",
        alert_id=alert.alert_id,
        status="confirmed",
        note="Keep the analyst's work.",
        sequence=500,
        decided_at="2026-07-25T12:00:00+00:00",
        alert=alert,
    )
    store = DecisionStore(tmp_path)
    store.save(legacy)

    restored = store.for_replay("arsenal-liverpool-2004")

    assert restored[0].alert_id == "sterile_control:3749448"
    assert restored[0].alert is not None
    assert restored[0].alert.alert_id == restored[0].alert_id
    assert restored[0].note == "Keep the analyst's work."
