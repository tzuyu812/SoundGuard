"""用可控制的替身測試真實監測流程，不需要麥克風或模型。"""

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from threading import Event, Lock, current_thread
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
import soundguard.real_controller as real_controller

from soundguard.alert_engine import AlertEngine
from soundguard.audio import AudioCapture, ReleaseResult, compute_spectrum
from soundguard.real_controller import RealController
from tests.fixtures import mock_alert_event, mock_audio_chunk


class CaptureStub:
    state = "stopped"
    dropped_blocks = 0
    input_overflows = 0
    starts = 0
    stops = 0
    hold_cleanup = False

    def start(self, on_chunk):
        self.starts += 1
        self.emit = on_chunk
        self.state = "running"

    def stop(self):
        self.stops += 1
        self.state = "stopping" if self.hold_cleanup else "stopped"
        return self.last_release_result

    @property
    def device_released(self):
        return self.state == "stopped"

    @property
    def last_release_result(self):
        released = self.device_released
        return ReleaseResult(released, released, released, self.state,
                             self.dropped_blocks, self.input_overflows)


class ClassifierStub:
    def __init__(self):
        self.seen = []
        self.loads = 0
        self.loading = Event()
        self.classifying = Event()
        self.hold_load = None
        self.hold_classify = None

    def prepare_model(self):
        pass

    def load_model(self):
        self.loads += 1
        self.loading.set()
        if self.hold_load:
            assert self.hold_load.wait(3)

    def classify(self, chunk):
        self.classifying.set()
        if self.hold_classify:
            assert self.hold_classify.wait(3)
        self.seen.append(chunk["chunk_id"])
        return {"chunk_id": chunk["chunk_id"], "predictions": [{"label_id": "car_horn", "score": 0.86}]}


class AlertStub:
    def __init__(self):
        self.calls = []

    def evaluate(self, result, mode, detected_at):
        self.calls.append(result["chunk_id"])
        return [dict(mock_alert_event(), event_id=result["chunk_id"], chunk_id=result["chunk_id"],
                     detected_at=detected_at, mode=mode)]

    def break_continuity(self):
        self.calls.append("gap")


class StoreStub:
    def __init__(self):
        self.records = {}
        self.fail_write = False
        self.fail_confirmation = False
        self.openings = 0
        self.closings = 0

    @contextmanager
    def open(self):
        # 比對所有儲存呼叫都在建立連線的工作執行緒。
        self.owner = current_thread()
        self.openings += 1
        try:
            yield self
        finally:
            assert self.owner is current_thread()
            self.closings += 1

    def save_event(self, event):
        assert self.owner is current_thread()
        if self.fail_write:
            raise OSError("磁碟寫入失敗")
        self.records.setdefault(event["event_id"], event.copy())

    def load_event_snapshot(self, limit):
        assert self.owner is current_thread()
        ordered = sorted(
            (event.copy() for event in self.records.values()),
            key=lambda event: (event["detected_at"], event["event_id"]), reverse=True,
        )
        return {
            "history": ordered[:limit],
            "unacknowledged": [event for event in ordered if event["status"] == "active"],
        }

    def get_event(self, event_id):
        assert self.owner is current_thread()
        return self.records.get(event_id)

    def acknowledge(self, event_id, at):
        assert self.owner is current_thread()
        if self.fail_confirmation:
            raise OSError("確認寫入失敗")
        event = self.records.get(event_id)
        if event is not None and event["status"] == "active":
            event["status"] = "acknowledged"
            event["acknowledged_at"] = at
        return event


def wait_for(condition, timeout=5):
    # 等待明確的狀態，測試結果不依賴固定的執行緒順序。
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if condition():
            return
        sleep(0.005)
    pytest.fail("背景工作沒有到達預期狀態")


def chunk(index, *, id=None):
    return dict(
        mock_audio_chunk(), chunk_id=id or str(index),
        captured_at=datetime(2026, 12, 10, tzinfo=UTC) + timedelta(seconds=index * 0.48),
    )


@pytest.fixture
def isolated_microphone(monkeypatch):
    # 模擬重新啟動程序，避免隔離裝置的測試影響下一個案例。
    monkeypatch.setattr(real_controller, "_microphone_lock", Lock())
    monkeypatch.setattr(real_controller, "_microphone_quarantined", Event())
    monkeypatch.setattr(real_controller, "_quarantined_capture", None)


@pytest.fixture
def rig():
    device = CaptureStub()
    classifier = ClassifierStub()
    alerts = AlertStub()
    store = StoreStub()
    hooks = SimpleNamespace()

    def open_capture(on_error, on_gap):
        hooks.error = on_error
        hooks.gap = on_gap
        return device

    controller = RealController(open_capture, classifier, alerts, store.open, compute_spectrum)
    yield SimpleNamespace(controller=controller, capture=device, classifier=classifier,
                          alerts=alerts, store=store, hooks=hooks)
    if classifier.hold_load:
        classifier.hold_load.set()
    if classifier.hold_classify:
        classifier.hold_classify.set()
    if device.state == "stopping":
        device.state = "stopped"
    controller.stop()
    wait_for(lambda: controller.get_snapshot().status in ("stopped", "error"))


def test_real_pipeline_and_idempotent_confirmation_after_stop(rig):
    controller = rig.controller
    assert not controller.get_snapshot().needs_polling
    controller.start()
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    assert controller.get_snapshot().needs_polling
    controller.set_mode("indoor")
    rig.capture.emit(chunk(0))
    wait_for(lambda: len(controller.get_snapshot().recent_events) == 1)
    snapshot = controller.get_snapshot()
    assert snapshot.spectrum and snapshot.classification["chunk_id"] == snapshot.latest_audio["chunk_id"]
    assert snapshot.pending_events[0]["mode"] == "indoor"
    assert not snapshot.latest_audio["samples"].flags.writeable
    controller.stop()
    controller.stop()
    wait_for(lambda: controller.get_snapshot().status == "stopped")
    wait_for(lambda: not controller.get_snapshot().needs_polling)
    controller.acknowledge("0")
    wait_for(lambda: controller.get_snapshot().recent_events[0]["status"] == "acknowledged")
    at = controller.get_snapshot().recent_events[0]["acknowledged_at"]
    controller.acknowledge("0")
    wait_for(lambda: rig.store.openings == rig.store.closings)
    assert controller.get_snapshot().recent_events[0]["acknowledged_at"] == at
    assert not controller.get_snapshot().pending_events
    assert rig.capture.starts == rig.capture.stops == 1


def test_history_refresh_polls_until_snapshot_is_ready(rig, monkeypatch):
    entered, resume = Event(), Event()
    original = rig.store.load_event_snapshot

    def load(limit):
        entered.set()
        assert resume.wait(5)
        return original(limit)

    monkeypatch.setattr(rig.store, "load_event_snapshot", load)
    rig.controller.refresh_history()
    try:
        assert entered.wait(5)
        assert rig.controller.get_snapshot().needs_polling
    finally:
        resume.set()
    wait_for(lambda: not rig.controller.get_snapshot().needs_polling)


def test_stop_during_model_load_and_restart(rig):
    controller = rig.controller
    rig.classifier.hold_load = Event()
    controller.start()
    assert rig.classifier.loading.wait(2)
    controller.stop()
    controller.start()
    assert controller.get_snapshot().status == "stopping"
    rig.classifier.hold_load.set()
    wait_for(lambda: controller.get_snapshot().status == "stopped")
    assert rig.capture.starts == 0
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    assert rig.classifier.loads == 1 and rig.capture.starts == 1


def test_startup_phases_are_published_before_monitoring(rig, monkeypatch):
    entered = [Event() for _ in range(3)]
    release = [Event() for _ in range(3)]

    def block(index, fn):
        def wrapped(*args):
            entered[index].set()
            assert release[index].wait(3)
            return fn(*args)

        return wrapped

    monkeypatch.setattr(rig.classifier, "prepare_model", block(0, rig.classifier.prepare_model))
    monkeypatch.setattr(rig.classifier, "load_model", block(1, rig.classifier.load_model))
    monkeypatch.setattr(rig.capture, "start", block(2, rig.capture.start))
    controller = rig.controller
    controller.start()
    try:
        for index, phase in enumerate(("initializing", "loading_model", "opening_microphone")):
            assert entered[index].wait(2)
            assert controller.get_snapshot().startup_phase == phase
            release[index].set()
        wait_for(lambda: controller.get_snapshot().status == "running")
        assert controller.get_snapshot().startup_phase is None
    finally:
        for event in release:
            event.set()


def test_reports_raw_loss_while_waiting_and_tracks_empty_inference(rig, monkeypatch):
    entered = Event()
    finish = Event()

    def classify(chunk):
        entered.set()
        assert finish.wait(3)
        return {"chunk_id": chunk["chunk_id"], "predictions": []}

    monkeypatch.setattr(rig.classifier, "classify", classify)
    monkeypatch.setattr(rig.alerts, "evaluate", lambda *args: [])
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.dropped_blocks = 4
    rig.capture.input_overflows = 2
    wait_for(lambda: controller.get_snapshot().dropped_blocks == 4
             and controller.get_snapshot().input_overflows == 2)
    assert controller.get_snapshot().received_windows == 0
    try:
        rig.capture.emit(chunk(0))
        assert entered.wait(2)
        waiting = controller.get_snapshot()
        assert waiting.received_windows == 1
        assert waiting.processed_windows == 0
        assert waiting.classification is None
        assert waiting.inference_in_progress
    finally:
        finish.set()

    wait_for(lambda: controller.get_snapshot().classification is not None)
    result = controller.get_snapshot()
    assert result.processed_windows == result.empty_results == 1
    assert result.last_inference_ms is not None and result.last_inference_ms >= 0
    assert not result.inference_in_progress
    assert not result.latest_triggered_alert


def test_window_diagnostics_wait_for_spectrum_and_alert(rig, monkeypatch):
    calculating = Event()
    finish = Event()

    def calculate(audio):
        if audio["chunk_id"] == "1":
            calculating.set()
            assert finish.wait(3)
        return compute_spectrum(audio)

    controller = rig.controller
    monkeypatch.setattr(controller, "_compute_spectrum", calculate)
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    wait_for(lambda: controller.get_snapshot().processed_windows == 1)
    previous = controller.get_snapshot()
    monkeypatch.setattr(rig.classifier, "classify", lambda audio: {
        "chunk_id": audio["chunk_id"], "predictions": [],
    })
    try:
        rig.capture.emit(chunk(1))
        assert calculating.wait(2)
        waiting = controller.get_snapshot()
        assert waiting.inference_in_progress
        assert waiting.processed_windows == previous.processed_windows == 1
        assert waiting.empty_results == previous.empty_results == 0
        assert waiting.last_inference_ms == previous.last_inference_ms
        assert waiting.latest_audio["chunk_id"] == waiting.classification["chunk_id"] == "0"
        assert waiting.spectrum is previous.spectrum
        assert [event["event_id"] for event in waiting.new_high_alerts] == ["0"]
    finally:
        finish.set()

    wait_for(lambda: controller.get_snapshot().processed_windows == 2)
    finished = controller.get_snapshot()
    assert not finished.inference_in_progress
    assert finished.empty_results == 1
    assert finished.last_inference_ms is not None
    assert finished.latest_audio["chunk_id"] == finished.classification["chunk_id"] == "1"
    assert not finished.classification["predictions"]
    assert finished.spectrum is not previous.spectrum
    assert finished.latest_triggered_alert
    assert [event["event_id"] for event in finished.new_high_alerts] == ["0", "1"]


def test_session_heartbeat_extends_monitoring_then_stops_and_releases(rig, monkeypatch):
    controller = rig.controller
    monkeypatch.setattr(controller, "_session_timeout", 0.4)
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    for _ in range(6):
        sleep(0.1)
        controller.heartbeat()
    assert controller.get_snapshot().status == "running"
    wait_for(lambda: controller.get_snapshot().status == "stopped")
    assert rig.capture.stops == 1
    controller.heartbeat()
    assert controller.get_snapshot().status == "stopped"
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    assert rig.capture.starts == 2


def test_session_timeout_during_model_load_never_opens_capture(rig, monkeypatch):
    controller = rig.controller
    monkeypatch.setattr(controller, "_session_timeout", 0.3)
    rig.classifier.hold_load = Event()
    controller.start()
    assert rig.classifier.loading.wait(2)
    wait_for(lambda: controller.get_snapshot().status == "stopping")
    controller.heartbeat()
    assert rig.capture.starts == 0
    rig.classifier.hold_load.set()
    wait_for(lambda: controller.get_snapshot().status == "stopped")
    assert rig.capture.starts == 0
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    assert rig.classifier.loads == 1


def test_second_session_cannot_open_microphone(rig, caplog):
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    other_device = CaptureStub()
    other = RealController(
        lambda error, gap: other_device, ClassifierStub(), AlertStub(), StoreStub().open, compute_spectrum
    )
    try:
        other.start()
        wait_for(lambda: other.get_snapshot().status == "error")
        assert "另一個工作階段" in other.get_snapshot().error
        assert "20 秒" in other.get_snapshot().error
        assert "開始監測" in other.get_snapshot().error
        assert not any(record.exc_info for record in caplog.records)
        assert other_device.starts == 0
        controller.stop()
        wait_for(lambda: controller.get_snapshot().status == "stopped")
        other.start()
        wait_for(lambda: other.get_snapshot().status == "running")
        assert other_device.starts == 1
    finally:
        other.stop()
        wait_for(lambda: other.get_snapshot().status in ("stopped", "error"))


def test_stop_discards_inflight_result_and_queued_audio(rig):
    controller = rig.controller
    rig.classifier.hold_classify = Event()
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    assert rig.classifier.classifying.wait(2)
    rig.capture.emit(chunk(1))
    controller.stop()
    assert controller.get_snapshot().status == "stopping"
    rig.classifier.hold_classify.set()
    wait_for(lambda: controller.get_snapshot().status == "stopped")
    assert rig.classifier.seen == ["0"]
    assert not rig.alerts.calls and not rig.store.records


def test_stop_allows_an_alert_already_being_evaluated_to_finish(rig, monkeypatch):
    entered = Event()
    finish = Event()
    original = rig.alerts.evaluate

    def evaluate(*args):
        entered.set()
        assert finish.wait(3)
        return original(*args)

    monkeypatch.setattr(rig.alerts, "evaluate", evaluate)
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    try:
        assert entered.wait(2)
        rig.capture.emit(chunk(1))
        controller.stop()
        assert controller.get_snapshot().status == "stopping"
    finally:
        finish.set()
    wait_for(lambda: controller.get_snapshot().status == "stopped")
    assert list(rig.store.records) == ["0"]
    assert rig.classifier.seen == ["0"]


def test_stop_during_gap_discards_window_before_alert_decision(rig, monkeypatch):
    entered = Event()
    finish = Event()

    def reset_streak():
        entered.set()
        assert finish.wait(3)

    monkeypatch.setattr(rig.alerts, "break_continuity", reset_streak)
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    try:
        assert entered.wait(2)
        controller.stop()
    finally:
        finish.set()
    wait_for(lambda: controller.get_snapshot().status == "stopped")
    assert not rig.alerts.calls and not rig.store.records


def test_mode_switch_applies_to_next_dequeued_window(rig):
    controller = rig.controller
    rig.classifier.hold_classify = Event()
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    controller.set_mode("indoor")
    rig.capture.emit(chunk(0))
    assert rig.classifier.classifying.wait(2)
    rig.capture.emit(chunk(1))
    controller.set_mode("outdoor")
    rig.classifier.hold_classify.set()
    wait_for(lambda: len(controller.get_snapshot().recent_events) == 2)
    events = controller.get_snapshot().recent_events
    assert [(event["chunk_id"], event["mode"]) for event in events] == [("1", "outdoor"), ("0", "indoor")]


def test_audio_queue_keeps_latest_two_and_marks_gap(rig):
    controller = rig.controller
    rig.classifier.hold_classify = Event()
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    assert rig.classifier.classifying.wait(2)
    rig.capture.dropped_blocks = 3
    rig.capture.emit(chunk(1))
    rig.hooks.gap()
    # 丟掉帶 A 斷點旗標的視窗後，下一個保留視窗仍需重置連擊。
    for index in range(2, 5):
        rig.capture.emit(chunk(index))
    assert controller.get_snapshot().dropped_windows == 2
    rig.classifier.hold_classify.set()
    wait_for(lambda: len(controller.get_snapshot().recent_events) == 3)
    assert rig.classifier.seen == ["0", "3", "4"]
    assert rig.alerts.calls[:4] == ["gap", "0", "gap", "3"]
    assert controller.get_snapshot().dropped_blocks == 3


def test_explicit_gap_and_out_of_order_frames(rig):
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    first = chunk(0)
    rig.capture.emit(first)
    wait_for(lambda: len(controller.get_snapshot().recent_events) == 1)
    rig.hooks.gap()
    rig.capture.emit(first)
    next_chunk = dict(first, chunk_id="next", captured_at=first["captured_at"] + timedelta(seconds=0.48))
    rig.capture.emit(next_chunk)
    wait_for(lambda: len(controller.get_snapshot().recent_events) == 2)
    assert rig.alerts.calls == ["gap", "0", "gap", "next"]


def test_unsaved_alert_survives_failure_and_retries_with_same_id(rig):
    controller = rig.controller
    rig.store.fail_write = True
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    wait_for(lambda: controller.get_snapshot().status == "error")
    failed = controller.get_snapshot()
    assert "警示尚未儲存" in failed.error
    assert failed.unsaved_events[0]["event_id"] == "0"
    assert not failed.recent_events and not failed.pending_events
    controller.acknowledge("0")
    assert not controller.get_snapshot().recent_events

    rig.store.fail_write = False
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    assert list(rig.store.records) == ["0"]
    assert not controller.get_snapshot().unsaved_events
    assert controller.get_snapshot().pending_events[0]["event_id"] == "0"


def test_retry_uses_canonical_event_acknowledged_by_another_session(rig, monkeypatch):
    original = rig.store.save_event

    def commit_then_raise(event):
        original(event)
        raise OSError("提交後未收到結果")

    monkeypatch.setattr(rig.store, "save_event", commit_then_raise)
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    wait_for(lambda: controller.get_snapshot().status == "error")
    assert controller.get_snapshot().unsaved_events[0]["event_id"] == "0"

    other_store = StoreStub()
    other_store.records = rig.store.records
    other = RealController(
        lambda error, gap: CaptureStub(), ClassifierStub(), AlertStub(), other_store.open, compute_spectrum
    )
    other.acknowledge("0")
    wait_for(lambda: other.get_snapshot().recent_events
             and other.get_snapshot().recent_events[0]["status"] == "acknowledged")
    confirmed_at = other.get_snapshot().recent_events[0]["acknowledged_at"]

    monkeypatch.setattr(rig.store, "save_event", original)
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    snapshot = controller.get_snapshot()
    assert list(rig.store.records) == ["0"]
    assert not snapshot.pending_events and not snapshot.unsaved_events
    assert snapshot.recent_events[0]["status"] == "acknowledged"
    assert snapshot.recent_events[0]["acknowledged_at"] == confirmed_at


def test_manual_refresh_reads_shared_history_while_running(rig):
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    wait_for(lambda: len(controller.get_snapshot().pending_events) == 1)
    other_store = StoreStub()
    other_store.records = rig.store.records
    other = RealController(
        lambda error, gap: CaptureStub(), ClassifierStub(), AlertStub(), other_store.open, compute_spectrum
    )
    other.acknowledge("0")
    wait_for(lambda: other.get_snapshot().recent_events
             and other.get_snapshot().recent_events[0]["status"] == "acknowledged")

    assert len(controller.get_snapshot().pending_events) == 1
    controller.refresh_history()
    wait_for(lambda: not controller.get_snapshot().pending_events)
    snapshot = controller.get_snapshot()
    assert snapshot.status == "running"
    assert snapshot.recent_events[0]["status"] == "acknowledged"


def test_pending_history_is_not_limited_and_failed_confirmation_stays_pending(rig):
    for index in range(105):
        base = mock_alert_event()
        event = dict(base, event_id=str(index), detected_at=base["detected_at"] + timedelta(seconds=index))
        rig.store.records[str(index)] = event
    controller = rig.controller
    controller.refresh_history()
    wait_for(lambda: len(controller.get_snapshot().pending_events) == 105)
    assert len(controller.get_snapshot().recent_events) == 100
    rig.store.fail_confirmation = True
    controller.acknowledge("0")
    wait_for(lambda: controller.get_snapshot().status == "error")
    assert len(controller.get_snapshot().pending_events) == 105
    assert rig.store.records["0"]["acknowledged_at"] is None
    rig.store.fail_confirmation = False
    controller.acknowledge("0")
    wait_for(lambda: len(controller.get_snapshot().pending_events) == 104)
    assert rig.store.records["0"]["status"] == "acknowledged"


def test_audio_error_waits_for_release_and_rejects_old_callback(rig):
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    old_callback = rig.capture.emit
    rig.capture.hold_cleanup = True
    try:
        rig.hooks.error(OSError("音訊裝置中斷"))
        wait_for(lambda: rig.capture.state == "stopping")
        controller.start()
        assert rig.capture.starts == 1
    finally:
        rig.capture.hold_cleanup = False
        rig.capture.state = "stopped"
    wait_for(lambda: controller.get_snapshot().status == "error")
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    old_callback(chunk(0))
    rig.capture.emit(chunk(1))
    wait_for(lambda: len(controller.get_snapshot().recent_events) == 1)
    assert rig.classifier.seen == ["1"]


def test_capture_close_exception_keeps_microphone_locked(isolated_microphone):
    class FailingStream:
        def __init__(self, **settings):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            raise OSError("音訊裝置未關閉")

    capture = AudioCapture(input_sample_rate=16000, stream_factory=FailingStream)
    store = StoreStub()
    controller = RealController(
        lambda error, gap: capture, ClassifierStub(), AlertStub(), store.open, compute_spectrum
    )
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    controller.stop()
    wait_for(lambda: controller.get_snapshot().status == "error")
    result = capture.last_release_result
    assert result is not None
    assert result.state == "release_failed"
    assert not result.released and not result.stream_closed and result.worker_stopped
    assert isinstance(result.error, OSError)
    assert not capture.device_released
    assert real_controller._quarantined_capture is capture
    assert not controller.get_snapshot().can_start
    assert "重新啟動 SoundGuard" in controller.get_snapshot().error
    assert store.closings == 1
    assert_microphone_quarantined()


def test_capture_start_failure_with_confirmed_release_allows_retry(isolated_microphone):
    class RetryCapture(CaptureStub):
        def start(self, on_chunk):
            if not self.starts:
                self.starts += 1
                raise OSError("啟動失敗，未佔用裝置")
            super().start(on_chunk)

    device = RetryCapture()
    controller = RealController(
        lambda error, gap: device, ClassifierStub(), AlertStub(), StoreStub().open, compute_spectrum
    )
    try:
        controller.start()
        wait_for(lambda: controller.get_snapshot().status == "error")
        assert controller.get_snapshot().can_start and device.device_released
        assert not real_controller._microphone_lock.locked()
        controller.start()
        wait_for(lambda: controller.get_snapshot().status == "running")
        assert device.starts == 2
    finally:
        controller.stop()
        wait_for(lambda: controller.get_snapshot().status == "stopped")


def test_stopping_retains_ownership_until_async_release_is_confirmed(isolated_microphone):
    capture = CaptureStub()
    capture.hold_cleanup = True
    controller = RealController(
        lambda error, gap: capture, ClassifierStub(), AlertStub(), StoreStub().open,
        compute_spectrum,
    )
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    controller.stop()
    try:
        wait_for(lambda: capture.state == "stopping")
        assert real_controller._microphone_lock.locked()
        assert controller.get_snapshot().status == "stopping"
        capture.input_overflows = 3
        capture.dropped_blocks = 2
    finally:
        capture.state = "stopped"
        wait_for(lambda: controller.get_snapshot().status == "stopped")
    snapshot = controller.get_snapshot()
    assert (snapshot.input_overflows, snapshot.dropped_blocks) == (3, 2)
    assert not real_controller._microphone_lock.locked()


def test_gap_is_ordered_and_overflows_do_not_reset_earlier_windows(rig):
    controller = rig.controller
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    rig.capture.emit(chunk(0))
    wait_for(lambda: controller.get_snapshot().processed_windows == 1)
    rig.capture.input_overflows = 1
    rig.capture.dropped_blocks = 1
    rig.capture.emit(chunk(1))
    wait_for(lambda: controller.get_snapshot().processed_windows == 2)
    rig.hooks.gap()
    rig.capture.emit(chunk(2))
    wait_for(lambda: controller.get_snapshot().processed_windows == 3)
    assert rig.alerts.calls == ["gap", "0", "1", "gap", "2"]
    snapshot = controller.get_snapshot()
    assert (snapshot.input_overflows, snapshot.dropped_blocks, snapshot.dropped_windows) == (1, 1, 0)


def test_gap_resets_alert_escalation_streak():
    capture = CaptureStub()
    store = StoreStub()
    hooks = []

    def open_capture(error, gap):
        hooks.append(gap)
        return capture

    class ScoredClassifier(ClassifierStub):
        def classify(self, chunk):
            index = int(chunk["chunk_id"])
            return {"chunk_id": chunk["chunk_id"], "predictions": [
                {"label_id": "car_horn", "score": 0.30 if index < 2 else 0.99}
            ]}

    controller = RealController(
        open_capture, ScoredClassifier(), AlertEngine(), store.open, compute_spectrum,
    )
    try:
        controller.start()
        wait_for(lambda: controller.get_snapshot().status == "running")
        for index in range(5):
            if index == 3:
                hooks[0]()
            capture.emit(chunk(index))
            wait_for(lambda: controller.get_snapshot().processed_windows == index + 1)
            if index == 3:
                assert [event["level"] for event in store.records.values()] == ["low"]
        wait_for(lambda: len(controller.get_snapshot().recent_events) == 2)
        assert [(event["chunk_id"], event["level"]) for event in store.records.values()] == [
            ("1", "low"), ("4", "high"),
        ]
    finally:
        controller.stop()
        wait_for(lambda: controller.get_snapshot().status == "stopped")


def assert_microphone_quarantined():
    other_device = CaptureStub()
    other = RealController(
        lambda error, gap: other_device, ClassifierStub(), AlertStub(), StoreStub().open, compute_spectrum
    )
    other.start()
    wait_for(lambda: other.get_snapshot().status == "error")
    assert not other.get_snapshot().can_start
    assert other_device.starts == 0


@pytest.mark.parametrize("blocks_in_stop", [False, True])
def test_cleanup_timeout_closes_store_but_retains_ownership(isolated_microphone, blocks_in_stop):
    entered = Event()
    resume = Event()
    returned = Event()

    class SlowCapture(CaptureStub):
        def stop(self):
            self.state = "stopping"
            entered.set()
            if blocks_in_stop:
                resume.wait(3)
                self.state = "stopped"
            returned.set()
            return self.last_release_result

    device = SlowCapture()
    store = StoreStub()
    controller = RealController(
        lambda error, gap: device, ClassifierStub(), AlertStub(), store.open, compute_spectrum,
        cleanup_timeout=0.05,
    )
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "running")
    controller.stop()
    try:
        assert entered.wait(2)
        wait_for(lambda: controller.get_snapshot().status == "error")
        assert "清理逾時" in controller.get_snapshot().error
        assert "重新啟動 SoundGuard" in controller.get_snapshot().error
        assert store.closings == 1
        assert device.state == "stopping"
        assert_microphone_quarantined()
    finally:
        resume.set()
        assert returned.wait(2)
    if blocks_in_stop:
        assert device.state == "stopped"
        assert_microphone_quarantined()


def test_production_requires_classifier_and_store():
    controller = RealController(lambda error, gap: CaptureStub(), None, AlertStub(), None, compute_spectrum)
    controller.start()
    snapshot = controller.get_snapshot()
    assert snapshot.status == "error"
    assert not snapshot.can_start
    assert snapshot.pending_events == []


def test_actual_alert_gap_discards_streak_but_preserves_cooldown():
    alerts = AlertEngine()
    origin = datetime(2026, 12, 10, tzinfo=UTC)

    def evaluate(index):
        return alerts.evaluate(
            {"chunk_id": str(index), "predictions": [{"label_id": "car_horn", "score": 0.86}]},
            "general", origin + timedelta(seconds=index * 0.48),
        )

    assert not evaluate(0)
    alerts.break_continuity()
    assert not evaluate(1)
    assert len(evaluate(2)) == 1
    alerts.break_continuity()
    assert not evaluate(3)
    assert not evaluate(4)


def test_actual_audio_and_alert_engine_with_fake_device_classifier_and_store():
    class Stream:
        def __init__(self, **settings):
            self.callback = settings["callback"]
            streams.append(self)

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    streams = []
    store = StoreStub()
    alerts = AlertEngine()
    controller = RealController(
        lambda error, gap: AudioCapture(input_sample_rate=16000, on_error=error, stream_factory=Stream),
        ClassifierStub(), alerts, store.open, compute_spectrum,
    )
    try:
        controller.start()
        wait_for(lambda: controller.get_snapshot().status == "running")
        samples = np.zeros((24000, 1), dtype=np.float32)
        streams[0].callback(samples, len(samples), None, None)
        wait_for(lambda: len(controller.get_snapshot().recent_events) == 1)
        event = controller.get_snapshot().recent_events[0]
        assert event["level"] == "high"
        assert event["event_id"] in store.records
    finally:
        controller.stop()
        wait_for(lambda: controller.get_snapshot().status in ("stopped", "error"))
