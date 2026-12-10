"""Tests for the alert engine, driven by synthetic classification sequences."""

import copy
import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from soundguard import alert_engine
from soundguard.alert_engine import AlertEngine, load_rules, parse_rules
from tests.fixtures import mock_classification

T0 = datetime(2026, 12, 10, 12, tzinfo=UTC)
HOP = timedelta(seconds=0.48)


def result(chunk_id, **scores):
    predictions = [{"label_id": k, "score": float(v)} for k, v in scores.items()]
    predictions.sort(key=lambda p: p["score"], reverse=True)
    return {"chunk_id": chunk_id, "predictions": predictions}


def run(engine, frames, mode="general", start=T0):
    """Feed one result per hop and return the events of each step."""
    return [
        engine.evaluate(frame, mode, start + HOP * i) for i, frame in enumerate(frames)
    ]


@pytest.fixture
def rules_data():
    with alert_engine.DEFAULT_RULES_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def engine():
    return AlertEngine(load_rules())


# ---------------------------------------------------------------- rules file


def test_default_rules_file_is_valid():
    rules = load_rules()
    assert set(rules.labels) == set(alert_engine.LABELS)
    assert set(rules.thresholds) == set(alert_engine.MODES)


def test_rules_reject_decreasing_thresholds(rules_data):
    rules_data["modes"]["general"]["car_horn"] = {"low": 0.6, "high": 0.5}
    with pytest.raises(ValueError):
        parse_rules(rules_data)


def test_rules_reject_missing_mode(rules_data):
    del rules_data["modes"]["indoor"]
    with pytest.raises(ValueError):
        parse_rules(rules_data)


def test_level_follows_mode(engine):
    rules = engine.rules
    assert rules.level_for("outdoor", "car_horn", 0.6) == "high"
    assert rules.level_for("indoor", "car_horn", 0.6) == "low"
    assert rules.level_for("indoor", "car_horn", 0.3) is None


# ------------------------------------------------------- false-alarm guard


def test_single_horn_window_does_not_alert(engine):
    steps = run(engine, [result("c1", car_horn=0.9), result("c2")])
    assert steps == [[], []]


def test_consecutive_horn_windows_alert_once(engine):
    steps = run(engine, [result(f"c{i}", car_horn=0.86) for i in range(3)], "outdoor")
    assert steps[0] == []
    assert len(steps[1]) == 1
    assert steps[2] == []  # cooldown

    event = steps[1][0]
    assert event["chunk_id"] == "c1"
    assert event["label_id"] == "car_horn"
    assert event["score"] == 0.86
    assert event["level"] == "high"
    assert event["mode"] == "outdoor"
    assert event["status"] == "active"
    assert event["acknowledged_at"] is None
    assert event["detected_at"] == T0 + HOP


def test_gap_breaks_the_run(engine):
    first = engine.evaluate(result("c1", car_horn=0.9), "general", T0)
    late = engine.evaluate(result("c2", car_horn=0.9), "general", T0 + timedelta(seconds=3))
    assert first == [] and late == []


def test_miss_between_hits_breaks_the_run(engine):
    steps = run(
        engine,
        [result("c1", car_horn=0.9), result("c2", car_horn=0.1), result("c3", car_horn=0.9)],
    )
    assert steps == [[], [], []]


def test_mode_change_restarts_the_run(engine):
    first = engine.evaluate(result("c1", car_horn=0.9), "general", T0)
    second = engine.evaluate(result("c2", car_horn=0.9), "outdoor", T0 + HOP)
    assert first == [] and second == []


def test_glass_break_alerts_on_one_window(engine):
    events = engine.evaluate(result("g1", glass_break=0.8), "indoor", T0)
    assert [(e["label_id"], e["level"]) for e in events] == [("glass_break", "high")]


def test_mock_classification_triggers_after_second_window(engine):
    # Each window has its own chunk_id; the fixture is reused for its scores.
    first = engine.evaluate(mock_classification(), "outdoor", T0)
    again = {**mock_classification(), "chunk_id": "mock-horn-002"}
    second = engine.evaluate(again, "outdoor", T0 + HOP)
    assert first == []
    assert [e["level"] for e in second] == ["high"]


def test_empty_predictions_never_alert(engine):
    assert run(engine, [result(f"c{i}") for i in range(5)]) == [[]] * 5


# ------------------------------------------------------------ cooldown


def test_cooldown_suppresses_then_allows_new_event(engine):
    cooldown = engine.rules.labels["smoke_alarm"].cooldown_seconds
    frames = [result(f"s{i}", smoke_alarm=0.7) for i in range(80)]
    steps = run(engine, frames)
    hits = [i for i, events in enumerate(steps) if events]
    assert hits[0] == 1
    gap = (hits[1] - hits[0]) * HOP.total_seconds()
    assert cooldown <= gap < cooldown + HOP.total_seconds()

    first, second = steps[hits[0]][0], steps[hits[1]][0]
    assert first["event_id"] != second["event_id"]


def test_cooldown_is_per_label(engine):
    run(engine, [result("c0", car_horn=0.9), result("c1", car_horn=0.9)])
    events = engine.evaluate(result("g", glass_break=0.9), "general", T0 + HOP * 2)
    assert [e["label_id"] for e in events] == ["glass_break"]


def test_several_labels_in_one_window(engine):
    steps = run(
        engine,
        [
            result("m0", smoke_alarm=0.5, car_horn=0.5),
            result("m1", smoke_alarm=0.5, car_horn=0.8, glass_break=0.9),
        ],
    )
    labels = [e["label_id"] for e in steps[1]]
    assert sorted(labels) == ["car_horn", "glass_break", "smoke_alarm"]
    assert len({e["event_id"] for e in steps[1]}) == 3
    assert [e["score"] for e in steps[1]] == sorted(
        (e["score"] for e in steps[1]), reverse=True
    )


# ------------------------------------------------- escalation in cooldown


def test_higher_level_breaks_through_cooldown(engine):
    # Issue #10: two low windows, then two high windows inside the cooldown.
    steps = run(engine, [result(f"h{i}", car_horn=s) for i, s in enumerate([0.3, 0.3, 0.99, 0.99])])
    assert [[e["level"] for e in events] for events in steps] == [[], ["low"], [], ["high"]]
    assert steps[1][0]["event_id"] != steps[3][0]["event_id"]


def test_escalation_needs_a_full_run_at_the_higher_level(engine):
    # One high window between lows is not enough to escalate.
    scores = [0.3, 0.3, 0.99, 0.3, 0.3]
    steps = run(engine, [result(f"h{i}", car_horn=s) for i, s in enumerate(scores)])
    assert [len(events) for events in steps] == [0, 1, 0, 0, 0]


def test_escalation_steps_through_each_level(engine):
    scores = [0.3, 0.3, 0.5, 0.5, 0.99, 0.99]
    steps = run(engine, [result(f"h{i}", car_horn=s) for i, s in enumerate(scores)])
    assert [[e["level"] for e in events] for events in steps] == [
        [], ["low"], [], ["medium"], [], ["high"]
    ]


def test_same_or_lower_level_stays_suppressed(engine):
    scores = [0.99, 0.99, 0.99, 0.99, 0.3, 0.3]
    steps = run(engine, [result(f"h{i}", car_horn=s) for i, s in enumerate(scores)])
    assert [len(events) for events in steps] == [0, 1, 0, 0, 0, 0]


def test_escalation_restarts_cooldown_at_new_level(engine):
    cooldown = engine.rules.labels["car_horn"].cooldown_seconds
    scores = [0.3, 0.3, 0.99, 0.99] + [0.99] * 20
    steps = run(engine, [result(f"h{i}", car_horn=s) for i, s in enumerate(scores)])
    hits = [i for i, events in enumerate(steps) if events]
    assert hits[:2] == [1, 3]
    gap = (hits[2] - hits[1]) * HOP.total_seconds()
    assert cooldown <= gap < cooldown + HOP.total_seconds()


# ------------------------------------------- repeated and out-of-order input


def test_repeated_chunk_id_counts_once(engine):
    frame = result("same", car_horn=0.9)
    assert engine.evaluate(frame, "general", T0) == []
    assert engine.evaluate(frame, "general", T0 + HOP) == []
    events = engine.evaluate(result("next", car_horn=0.9), "general", T0 + HOP * 2)
    assert len(events) == 1


def test_repeated_glass_break_window_alerts_once(engine):
    frame = result("g", glass_break=0.9)
    assert len(engine.evaluate(frame, "general", T0)) == 1
    later = T0 + timedelta(seconds=engine.rules.labels["glass_break"].cooldown_seconds + 1)
    assert engine.evaluate(frame, "general", later) == []


def test_out_of_order_result_is_ignored(engine):
    run(engine, [result("c0", car_horn=0.9)], start=T0 + HOP)
    # An older window arrives late: no alert, and the run is untouched.
    assert engine.evaluate(result("late", car_horn=0.9), "general", T0) == []
    events = engine.evaluate(result("c1", car_horn=0.9), "general", T0 + HOP * 2)
    assert len(events) == 1


def test_out_of_order_miss_does_not_break_the_run(engine):
    engine.evaluate(result("c0", car_horn=0.9), "general", T0 + HOP)
    engine.evaluate(result("late"), "general", T0)
    assert len(engine.evaluate(result("c1", car_horn=0.9), "general", T0 + HOP * 2)) == 1


def test_out_of_order_does_not_reopen_cooldown(engine):
    steps = run(engine, [result(f"c{i}", car_horn=0.9) for i in range(2)])
    assert len(steps[1]) == 1
    assert engine.evaluate(result("old", glass_break=0.9), "general", T0 - HOP) == []


def test_same_time_result_after_gap_marker_is_accepted(engine):
    # D marks a gap with an empty result at the next window's own time.
    engine.evaluate(result("c0", car_horn=0.9), "general", T0)
    engine.evaluate(result("gap-1"), "general", T0 + HOP)
    assert engine.evaluate(result("c1", car_horn=0.9), "general", T0 + HOP) == []
    assert len(engine.evaluate(result("c2", car_horn=0.9), "general", T0 + HOP * 2)) == 1


# ------------------------------------------------------------ audio gaps


def test_break_continuity_clears_the_run(engine):
    engine.evaluate(result("c0", car_horn=0.9), "general", T0)
    engine.break_continuity()
    assert engine.evaluate(result("c1", car_horn=0.9), "general", T0 + HOP) == []
    assert len(engine.evaluate(result("c2", car_horn=0.9), "general", T0 + HOP * 2)) == 1


def test_break_continuity_keeps_cooldown(engine):
    steps = run(engine, [result(f"c{i}", car_horn=0.9) for i in range(2)])
    assert len(steps[1]) == 1
    engine.break_continuity()
    later = run(engine, [result(f"d{i}", car_horn=0.9) for i in range(2)], start=T0 + HOP * 2)
    assert later == [[], []]


# ---------------------------------------------------------- acknowledgement


def test_acknowledge_keeps_first_time(engine):
    steps = run(engine, [result("c0", car_horn=0.9), result("c1", car_horn=0.9)])
    event_id = steps[1][0]["event_id"]

    first_time = T0 + timedelta(seconds=5)
    acked = engine.acknowledge(event_id, first_time)
    assert acked["status"] == "acknowledged"
    assert acked["acknowledged_at"] == first_time
    assert acked["event_id"] == event_id

    again = engine.acknowledge(event_id, T0 + timedelta(seconds=9))
    assert again["acknowledged_at"] == first_time


def test_acknowledge_converts_to_utc(engine):
    events = engine.evaluate(result("g", glass_break=0.9), "general", T0)
    taipei = timezone(timedelta(hours=8))
    local_time = datetime(2026, 12, 10, 20, 0, 5, tzinfo=taipei)
    acked = engine.acknowledge(events[0]["event_id"], local_time)
    assert acked["acknowledged_at"] == T0 + timedelta(seconds=5)
    assert acked["acknowledged_at"].tzinfo == UTC


def test_acknowledge_unknown_id_returns_none(engine):
    assert engine.acknowledge("missing", T0) is None


def test_returned_events_are_copies(engine):
    events = engine.evaluate(result("g", glass_break=0.9), "general", T0)
    events[0]["status"] = "acknowledged"
    acked = engine.acknowledge(events[0]["event_id"], T0 + HOP)
    assert acked["acknowledged_at"] == T0 + HOP  # internal state was untouched


# ------------------------------------------------------------ input checks


@pytest.mark.parametrize(
    "bad",
    [
        {"chunk_id": "", "predictions": []},
        {"chunk_id": "x", "predictions": [{"label_id": "dog", "score": 0.5}]},
        {"chunk_id": "x", "predictions": [{"label_id": "car_horn", "score": 1.5}]},
        {"chunk_id": "x", "predictions": [{"label_id": "car_horn", "score": float("nan")}]},
        {
            "chunk_id": "x",
            "predictions": [
                {"label_id": "car_horn", "score": 0.5},
                {"label_id": "car_horn", "score": 0.4},
            ],
        },
    ],
)
def test_invalid_result_is_rejected(engine, bad):
    with pytest.raises(ValueError):
        engine.evaluate(bad, "general", T0)


def test_non_float_score_is_rejected(engine):
    bad = {"chunk_id": "x", "predictions": [{"label_id": "car_horn", "score": 1}]}
    with pytest.raises(TypeError):
        engine.evaluate(bad, "general", T0)


def test_naive_time_and_unknown_mode_are_rejected(engine):
    with pytest.raises(ValueError):
        engine.evaluate(result("x"), "general", datetime(2026, 12, 10, 12))
    with pytest.raises(ValueError):
        engine.evaluate(result("x"), "office", T0)


def test_invalid_input_leaves_state_unchanged(engine):
    engine.evaluate(result("c0", car_horn=0.9), "general", T0)
    with pytest.raises(ValueError):
        engine.evaluate(result("bad", car_horn=2.0), "general", T0 + HOP)
    events = engine.evaluate(result("c1", car_horn=0.9), "general", T0 + HOP)
    assert len(events) == 1


# ---------------------------------------------------------- module-level API


def test_module_functions_share_one_engine():
    alert_engine.set_engine(AlertEngine(load_rules()))
    try:
        events = alert_engine.evaluate(result("g", glass_break=0.9), "indoor", T0)
        acked = alert_engine.acknowledge(events[0]["event_id"], T0 + HOP)
        assert acked["status"] == "acknowledged"
    finally:
        alert_engine.set_engine(None)


def test_reset_clears_state(engine):
    events = engine.evaluate(result("g", glass_break=0.9), "general", T0)
    engine.reset()
    assert engine.acknowledge(events[0]["event_id"], T0) is None
    again = engine.evaluate(result("g2", glass_break=0.9), "general", T0 + HOP)
    assert len(again) == 1


def test_fixture_is_not_mutated(engine):
    original = mock_classification()
    frame = copy.deepcopy(original)
    engine.evaluate(frame, "general", T0)
    assert frame == original


def test_reset_forgets_seen_windows(engine):
    engine.evaluate(result("c0", car_horn=0.9), "general", T0 + HOP)
    engine.reset()
    assert engine.evaluate(result("c0", car_horn=0.9), "general", T0) == []
    assert len(engine.evaluate(result("c1", car_horn=0.9), "general", T0 + HOP)) == 1
