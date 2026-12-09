"""檢查模擬監測的資料與操作。"""

from datetime import UTC, datetime, timedelta

import numpy as np

from soundguard.controller import HISTORY_LIMIT, MockController, STEP_SECONDS
from soundguard.contracts import WINDOW_SAMPLES


def test_monitoring_preserves_history_and_stops_generating_events() -> None:
    # 用手動時鐘前進，測試不用真的等待。
    elapsed = 0
    origin = datetime(2026, 12, 10, tzinfo=UTC)
    controller = MockController(lambda: elapsed, lambda: origin + timedelta(seconds=elapsed))

    assert controller.get_snapshot().status == "stopped"
    controller.start()
    first = controller.get_snapshot()
    assert first.status == "running"
    assert first.recent_events[0]["mode"] == "general"
    controller.start()
    assert controller.get_snapshot() == first

    controller.set_mode("indoor")
    elapsed += STEP_SECONDS
    second = controller.get_snapshot()
    assert len(second.recent_events) == 2
    assert [event["mode"] for event in second.recent_events] == ["indoor", "general"]

    controller.stop()
    controller.stop()
    elapsed += STEP_SECONDS * 5
    stopped = controller.get_snapshot()
    assert stopped.status == "stopped"
    assert stopped.latest_audio is None and stopped.spectrum is None
    assert stopped.classification is None
    assert stopped.recent_events == second.recent_events

    controller.start()
    restarted = controller.get_snapshot()
    assert len(restarted.recent_events) == 3
    assert restarted.recent_events[0]["event_id"] != first.recent_events[0]["event_id"]


def test_confirmation_is_idempotent_after_stop() -> None:
    now = datetime(2026, 12, 10, tzinfo=UTC)
    controller = MockController(lambda: 0, lambda: now)
    controller.start()
    initial_event = controller.get_snapshot().recent_events[0]
    controller.stop()
    controller.acknowledge("unknown")

    now += timedelta(seconds=1)
    controller.acknowledge(initial_event["event_id"])
    first_confirmation = now
    now += timedelta(seconds=1)
    controller.acknowledge(initial_event["event_id"])
    result = controller.get_snapshot().recent_events[0]
    assert result["status"] == "acknowledged"
    assert result["acknowledged_at"] == first_confirmation
    assert initial_event["status"] == "active"


def test_signal_and_classification_match_current_event() -> None:
    controller = MockController()
    controller.start()
    snapshot = controller.get_snapshot()
    assert snapshot.latest_audio is not None
    assert snapshot.classification is not None
    assert snapshot.spectrum is not None
    audio = snapshot.latest_audio
    event = snapshot.recent_events[0]
    frequencies, amplitudes = snapshot.spectrum

    assert audio["chunk_id"] == snapshot.classification["chunk_id"] == event["chunk_id"]
    assert audio["samples"].shape == (WINDOW_SAMPLES,)
    assert audio["samples"].dtype == frequencies.dtype == amplitudes.dtype == np.float32
    assert not audio["samples"].flags.writeable
    assert frequencies[[0, -1]].tolist() == [0, 8000]
    assert abs(float(frequencies[np.argmax(amplitudes)]) - 360) < 1


def test_mock_keeps_updating_signals_after_three_alerts() -> None:
    elapsed = 0
    controller = MockController(lambda: elapsed)
    controller.start()
    snapshots = []
    for _ in range(5):
        snapshots.append(controller.get_snapshot())
        elapsed += STEP_SECONDS
    assert [len(snapshot.recent_events) for snapshot in snapshots] == [1, 2, 3, 3, 3]
    earlier, later = snapshots[3].latest_audio, snapshots[4].latest_audio
    assert earlier is not None and later is not None
    assert earlier["chunk_id"] != later["chunk_id"]


def test_history_limit_protects_pending_alerts_and_reuses_confirmed_slot() -> None:
    now = datetime(2026, 12, 10, tzinfo=UTC)
    controller = MockController(lambda: 0, lambda: now)
    for _ in range(HISTORY_LIMIT):
        now += timedelta(seconds=1)
        controller.start()
        full = controller.get_snapshot()
        controller.stop()

    controller.start()
    blocked = controller.get_snapshot()
    assert blocked.recent_events == full.recent_events
    assert blocked.suppressed_events == 1
    old_id = full.recent_events[-1]["event_id"]
    controller.acknowledge(old_id)
    controller.stop()
    now += timedelta(seconds=1)
    controller.start()

    recovered = controller.get_snapshot()
    assert len(recovered.recent_events) == HISTORY_LIMIT
    assert {event["event_id"] for event in recovered.recent_events[1:]} == {
        event["event_id"] for event in full.recent_events if event["event_id"] != old_id
    }
