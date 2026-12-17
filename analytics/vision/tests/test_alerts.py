from control_room_vision.alerts import (
    AlertBudget,
    AlertCooldown,
    TacticalAlert,
    defensive_block_change_alert,
    key_player_involvement_shift_alert,
    neutralization_confirmation_alert,
    press_bypass_alert,
    progression_route_shift_alert,
    set_piece_pattern_shift_alert,
    sterile_control_alert,
    transition_exposure_alert,
)
from control_room_vision.events import EventType, NormalizedEvent, PitchLocation
from control_room_vision.hypotheses import (
    HypothesisAssessment,
    HypothesisEvidence,
    HypothesisFalsifier,
    MatchPlanHypothesis,
)
from control_room_vision.live import (
    LiveMatchState,
    RollingWindow,
    TeamWindowMetrics,
)
from control_room_vision.possessions import PossessionSummary


def alert(
    alert_type: str,
    *,
    priority: int,
    confidence: float,
    sequence: int,
) -> TacticalAlert:
    return TacticalAlert.model_validate(
        {
            "alert_id": f"{alert_type}:{sequence}",
            "alert_type": alert_type,
            "title": "Review this match change",
            "summary": "Measured evidence moved beyond the review threshold.",
            "review_action": "Check the supporting possessions before intervening.",
            "priority": priority,
            "confidence": confidence,
            "triggering_metric": "danger_after_loss_rate",
            "baseline": 0.2,
            "current_value": 0.35,
            "sample_size": 5,
            "supporting_possession_ids": [10, 11, 12, 13, 14],
            "created_sequence": sequence,
            "limitations": "Event-data evidence only.",
        }
    )


def hypothesis() -> MatchPlanHypothesis:
    return MatchPlanHypothesis(
        hypothesis_id="liverpool:box_access:20",
        opponent_name="Liverpool",
        route="box_access",
        statement="Box access is the priority route inside the risk ceiling.",
        risk_ceiling=0.2,
        evidence=HypothesisEvidence(
            sample_size=20,
            estimated_xg_potential=0.08,
            estimated_defensive_exposure=0.17,
            observed_shot_rate=0.35,
            observed_danger_after_loss_rate=0.15,
        ),
        falsifier=HypothesisFalsifier(
            minimum_live_possessions=5,
            maximum_danger_after_loss_rate=0.25,
            minimum_shot_rate=0.2,
        ),
        limitations="Analyst review required.",
    )


def live_state(*, arsenal_shots: int) -> LiveMatchState:
    arsenal = TeamWindowMetrics(
        team_id=1,
        team_name="Arsenal",
        event_count=12,
        possession_count=7,
        shot_count=arsenal_shots,
        shot_xg=0.0 if arsenal_shots == 0 else 0.08,
    )
    liverpool = TeamWindowMetrics(
        team_id=2,
        team_name="Liverpool",
        event_count=9,
        possession_count=4,
        shot_count=1,
        shot_xg=0.1,
    )
    windows = tuple(
        RollingWindow(
            minutes=minutes,
            start_timestamp_s=max(0.0, 600.0 - minutes * 60),
            end_timestamp_s=600.0,
            event_count=21,
            possession_count=10,
            shot_count=arsenal_shots + 1,
            shot_xg=arsenal.shot_xg + liverpool.shot_xg,
            teams=(arsenal, liverpool),
        )
        for minutes in (5, 10, 15)
    )
    return LiveMatchState(
        match_id="match-1",
        sequence=100,
        timestamp_s=600.0,
        period=1,
        minute=10,
        second=0,
        current_possession_id=20,
        current_possession_team_id=1,
        current_possession_team_name="Arsenal",
        match_to_date=windows[-1].model_copy(
            update={"minutes": 0, "start_timestamp_s": 0.0}
        ),
        windows=windows,
    )


def possession(
    possession_id: int,
    *,
    team_name: str,
    end_timestamp_s: float,
    route: str,
    under_pressure_rate: float = 0.2,
    shot_count: int = 0,
    realized_xg: float = 0,
) -> PossessionSummary:
    return PossessionSummary(
        match_id="match-1",
        possession_id=possession_id,
        period=1,
        team_id=1 if team_name == "Arsenal" else 2,
        team_name=team_name,
        start_timestamp_s=max(0, end_timestamp_s - 20),
        end_timestamp_s=end_timestamp_s,
        duration_s=20,
        start_x=30,
        end_x=75 if route == "direct_progression" else 45,
        max_x=95 if route == "box_access" else 75,
        progression_m=45 if route == "direct_progression" else 15,
        action_count=6,
        pass_count=5,
        carry_count=1,
        under_pressure_rate=under_pressure_rate,
        set_piece=route == "set_piece",
        final_third_entry=route in {
            "box_access",
            "direct_progression",
            "final_third_attack",
        },
        box_entry=route == "box_access",
        shot_count=shot_count,
        realized_xg=realized_xg,
        opponent_transition_progress_m=0,
        opponent_dangerous_state_after_loss=False,
        xg_against_within_transition=0,
    )


def match_event(
    index: int,
    *,
    timestamp_s: float,
    team_name: str = "Liverpool",
    possession_team_name: str | None = None,
    possession_id: int | None = None,
    player_id: int | None = None,
    player_name: str | None = None,
    event_type: EventType = EventType.PASS,
    x: float | None = None,
    period: int = 1,
) -> NormalizedEvent:
    possession_team = possession_team_name or team_name
    return NormalizedEvent(
        provider="statsbomb_open_data",
        match_id="match-1",
        event_id=f"event-{index}",
        index=index,
        period=period,
        minute=int(timestamp_s // 60),
        second=int(timestamp_s % 60),
        timestamp_s=timestamp_s,
        team_id=2 if team_name == "Liverpool" else 1,
        team_name=team_name,
        possession_id=possession_id or index,
        possession_team_id=2 if possession_team == "Liverpool" else 1,
        possession_team_name=possession_team,
        player_id=player_id,
        player_name=player_name,
        event_type=event_type,
        source_type_name=event_type.value,
        play_pattern="Regular Play",
        location=PitchLocation(x=x, y=34) if x is not None else None,
    )


def test_alert_contract_requires_inspectable_evidence() -> None:
    result = alert(
        "transition_exposure",
        priority=90,
        confidence=0.8,
        sequence=120,
    )

    assert result.baseline == 0.2
    assert result.current_value == 0.35
    assert result.sample_size == 5
    assert result.supporting_possession_ids == (10, 11, 12, 13, 14)
    assert result.limitations == "Event-data evidence only."


def test_alert_budget_keeps_only_three_highest_priority_items() -> None:
    selected = AlertBudget(max_active=3).select(
        [
            alert(
                "sterile_control",
                priority=60,
                confidence=0.8,
                sequence=10,
            ),
            alert(
                "transition_exposure",
                priority=95,
                confidence=0.7,
                sequence=11,
            ),
            alert(
                "neutralization_confirmation",
                priority=45,
                confidence=0.9,
                sequence=12,
            ),
            alert(
                "progression_route_shift",
                priority=80,
                confidence=0.75,
                sequence=13,
            ),
        ]
    )

    assert [item.alert_type for item in selected] == [
        "transition_exposure",
        "progression_route_shift",
        "sterile_control",
    ]


def test_alert_cooldown_suppresses_repeated_type_until_window_expires() -> None:
    cooldown = AlertCooldown(cooldown_seconds=120)
    first = alert(
        "transition_exposure",
        priority=90,
        confidence=0.8,
        sequence=20,
    )
    repeated = alert(
        "transition_exposure",
        priority=95,
        confidence=0.9,
        sequence=21,
    )

    assert cooldown.accept(first, timestamp_s=100.0) is True
    assert cooldown.accept(repeated, timestamp_s=200.0) is False
    assert cooldown.accept(repeated, timestamp_s=220.0) is True


def test_transition_exposure_alert_carries_hypothesis_evidence() -> None:
    assessment = HypothesisAssessment(
        hypothesis_id="liverpool:box_access:20",
        status="weakened",
        route="box_access",
        live_possession_count=5,
        minimum_live_possessions=5,
        live_shot_rate=0.2,
        live_danger_after_loss_rate=0.4,
        supporting_possession_ids=(10, 11, 12, 13, 14),
        reasons=("danger after loss above the review threshold",),
    )

    result = transition_exposure_alert(
        hypothesis(),
        assessment,
        sequence=100,
        timestamp_s=600.0,
    )

    assert result is not None
    assert result.alert_id == "transition_exposure:liverpool:box_access:20"
    assert result.alert_type == "transition_exposure"
    assert result.triggering_metric == "danger_after_loss_rate"
    assert result.baseline == 0.25
    assert result.current_value == 0.4
    assert result.sample_size == 5
    assert result.supporting_possession_ids == (10, 11, 12, 13, 14)


def test_sterile_control_requires_repeated_possessions_without_a_shot() -> None:
    triggered = sterile_control_alert(
        live_state(arsenal_shots=0),
        focus_team_name="Arsenal",
        supporting_possession_ids=(10, 11, 12, 13, 14, 15),
    )
    near_threshold = sterile_control_alert(
        live_state(arsenal_shots=1),
        focus_team_name="Arsenal",
        supporting_possession_ids=(10, 11, 12, 13, 14, 15),
    )

    assert triggered is not None
    assert triggered.alert_id == "sterile_control:match-1"
    assert triggered.alert_type == "sterile_control"
    assert triggered.triggering_metric == "10m_shot_xg_per_possession"
    assert triggered.current_value == 0
    assert triggered.sample_size == 6
    assert near_threshold is None


def test_alert_identity_does_not_change_with_the_match_clock() -> None:
    assessment = HypothesisAssessment(
        hypothesis_id=hypothesis().hypothesis_id,
        status="weakened",
        route="box_access",
        live_possession_count=5,
        minimum_live_possessions=5,
        live_shot_rate=0.2,
        live_danger_after_loss_rate=0.4,
        supporting_possession_ids=(10, 11, 12, 13, 14),
        reasons=("danger after loss above the review threshold",),
    )

    first = transition_exposure_alert(
        hypothesis(),
        assessment,
        sequence=100,
        timestamp_s=600.0,
    )
    later = transition_exposure_alert(
        hypothesis(),
        assessment,
        sequence=140,
        timestamp_s=840.0,
    )

    assert first is not None
    assert later is not None
    assert first.alert_id == later.alert_id
    assert first.created_sequence != later.created_sequence


def test_progression_route_shift_requires_before_and_after_opponent_samples() -> None:
    baseline = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=80.0 + index * 50,
            route="circulation",
        )
        for index in range(1, 7)
    ]
    recent = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=700.0 + (index - 7) * 60,
            route="direct_progression" if index <= 11 else "circulation",
        )
        for index in range(7, 13)
    ]

    result = progression_route_shift_alert(
        baseline + recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert result is not None
    assert result.alert_type == "progression_route_shift"
    assert result.triggering_metric == "direct_progression_route_share"
    assert result.baseline == 0
    assert result.current_value == 5 / 6
    assert result.sample_size == 6
    assert result.supporting_possession_ids == (7, 8, 9, 10, 11)
    assert "Liverpool" in result.title


def test_set_piece_pattern_shift_requires_repeated_recent_restarts() -> None:
    baseline = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=80.0 + index * 50,
            route="circulation",
        )
        for index in range(1, 7)
    ]
    recent = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=700.0 + (index - 7) * 60,
            route="set_piece" if index <= 9 else "circulation",
        )
        for index in range(7, 13)
    ]

    result = set_piece_pattern_shift_alert(
        baseline + recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert result is not None
    assert result.alert_type == "set_piece_pattern_shift"
    assert result.triggering_metric == "opponent_set_piece_possession_share"
    assert result.baseline == 0
    assert result.current_value == 0.5
    assert result.sample_size == 6
    assert result.supporting_possession_ids == (7, 8, 9)


def test_route_shift_rules_withhold_without_an_earlier_sample() -> None:
    recent = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=700.0 + index * 30,
            route="set_piece" if index <= 3 else "direct_progression",
        )
        for index in range(1, 7)
    ]

    progression = progression_route_shift_alert(
        recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )
    set_piece = set_piece_pattern_shift_alert(
        recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert progression is None
    assert set_piece is None


def test_press_bypass_detects_pressure_followed_by_opponent_progression() -> None:
    baseline = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=80.0 + index * 50,
            route="circulation",
            under_pressure_rate=0.5,
        )
        for index in range(1, 7)
    ]
    recent = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=700.0 + (index - 7) * 60,
            route="direct_progression" if index <= 9 else "circulation",
            under_pressure_rate=0.5,
        )
        for index in range(7, 13)
    ]

    result = press_bypass_alert(
        baseline + recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert result is not None
    assert result.alert_type == "press_bypass"
    assert result.triggering_metric == "opponent_press_bypass_share"
    assert result.baseline == 0
    assert result.current_value == 0.5
    assert result.sample_size == 6
    assert result.supporting_possession_ids == (7, 8, 9)


def test_neutralization_confirmation_requires_sustained_low_opponent_xg() -> None:
    recent = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=700.0 + (index - 1) * 50,
            route="circulation",
        )
        for index in range(1, 7)
    ]

    result = neutralization_confirmation_alert(
        recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert result is not None
    assert result.alert_type == "neutralization_confirmation"
    assert result.triggering_metric == "opponent_xg_per_possession"
    assert result.baseline == 0.02
    assert result.current_value == 0
    assert result.sample_size == 6
    assert result.supporting_possession_ids == (1, 2, 3, 4, 5, 6)


def test_neutralization_withholds_when_opponent_threat_breaks_the_limit() -> None:
    recent = [
        possession(
            index,
            team_name="Liverpool",
            end_timestamp_s=700.0 + (index - 1) * 50,
            route="box_access" if index == 6 else "circulation",
            shot_count=1 if index == 6 else 0,
            realized_xg=0.18 if index == 6 else 0,
        )
        for index in range(1, 7)
    ]

    result = neutralization_confirmation_alert(
        recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert result is None


def test_key_player_involvement_detects_material_action_share_change() -> None:
    baseline = [
        match_event(
            index,
            timestamp_s=100.0 + index * 20,
            player_id=8 if index <= 3 else 9,
            player_name="Steven Gerrard" if index <= 3 else "Michael Owen",
            possession_id=index,
        )
        for index in range(1, 13)
    ]
    recent = [
        match_event(
            index,
            timestamp_s=700.0 + (index - 13) * 20,
            player_id=8 if index <= 17 else 9,
            player_name="Steven Gerrard" if index <= 17 else "Michael Owen",
            possession_id=100 + index,
        )
        for index in range(13, 23)
    ]

    result = key_player_involvement_shift_alert(
        baseline + recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert result is not None
    assert result.alert_type == "key_player_involvement_shift"
    assert result.triggering_metric == "opponent_key_player_action_share"
    assert result.baseline == 0.25
    assert result.current_value == 0.5
    assert result.sample_size == 10
    assert result.supporting_possession_ids == (113, 114, 115, 116, 117)
    assert "Steven Gerrard" in result.title


def test_key_player_involvement_withholds_short_earlier_context() -> None:
    baseline = [
        match_event(
            index,
            timestamp_s=300.0 + index * 5,
            player_id=8 if index <= 3 else 9,
            player_name="Steven Gerrard" if index <= 3 else "Michael Owen",
        )
        for index in range(1, 13)
    ]
    recent = [
        match_event(
            index,
            timestamp_s=700.0 + (index - 13) * 20,
            player_id=8 if index <= 17 else 9,
            player_name="Steven Gerrard" if index <= 17 else "Michael Owen",
        )
        for index in range(13, 23)
    ]

    result = key_player_involvement_shift_alert(
        baseline + recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert result is None


def test_defensive_block_change_detects_same_half_location_shift() -> None:
    baseline = [
        match_event(
            index,
            timestamp_s=50.0 + index * 25,
            possession_team_name="Arsenal",
            possession_id=index,
            event_type=EventType.PRESSURE,
            x=70.0,
        )
        for index in range(1, 11)
    ]
    recent = [
        match_event(
            index,
            timestamp_s=700.0 + (index - 11) * 20,
            possession_team_name="Arsenal",
            possession_id=index,
            event_type=EventType.PRESSURE,
            x=50.0,
        )
        for index in range(11, 21)
    ]

    result = defensive_block_change_alert(
        baseline + recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert result is not None
    assert result.alert_type == "defensive_block_change"
    assert result.triggering_metric == "opponent_defensive_action_x_m"
    assert result.baseline == 70
    assert result.current_value == 50
    assert result.sample_size == 10
    assert result.supporting_possession_ids == tuple(range(11, 21))
    assert result.alert_id == "defensive_block_change:Liverpool"


def test_defensive_block_change_withholds_small_or_cross_half_sample() -> None:
    baseline = [
        match_event(
            index,
            timestamp_s=50.0 + index * 25,
            possession_team_name="Arsenal",
            event_type=EventType.PRESSURE,
            x=60.0,
        )
        for index in range(1, 11)
    ]
    recent = [
        match_event(
            index,
            timestamp_s=700.0 + (index - 11) * 20,
            possession_team_name="Arsenal",
            event_type=EventType.PRESSURE,
            x=55.0,
        )
        for index in range(11, 21)
    ]
    second_half = match_event(
        21,
        timestamp_s=1_000.0,
        possession_team_name="Arsenal",
        event_type=EventType.PRESSURE,
        x=20.0,
        period=2,
    )

    small_shift = defensive_block_change_alert(
        baseline + recent,
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )
    cross_half = defensive_block_change_alert(
        baseline + recent + [second_half],
        focus_team_name="Arsenal",
        sequence=200,
        timestamp_s=1_000.0,
    )

    assert small_shift is None
    assert cross_half is None
