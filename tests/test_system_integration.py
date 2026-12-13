"""用本機模型、合成音訊及暫存 SQLite 驗證正式接線。"""

from datetime import UTC, datetime, timedelta
from os import getenv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from soundguard import audio, events
from soundguard.classifier import SoundClassifier
from soundguard.contracts import HOP_SAMPLES, SAMPLE_RATE_HZ, WINDOW_SAMPLES
from soundguard.real_controller import create_real_controller
from tests.test_real_controller import wait_for


def test_real_pipeline_with_local_yamnet_and_sqlite(tmp_path, monkeypatch):
    model_dir = getenv("SOUNDGUARD_YAMNET_MODEL_DIR")
    if not model_dir:
        pytest.skip("請設定 SOUNDGUARD_YAMNET_MODEL_DIR 後執行本機模型整合測試。")
    assert (Path(model_dir) / "saved_model.pb").is_file(), "指定路徑缺少 saved_model.pb"

    now = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=1)
    streams = []
    model_loads = []
    loader = SoundClassifier._default_loader

    def load(source):
        model_loads.append(Path(source).resolve())
        return loader(source)

    class CaptureClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(now.timestamp(), tz)

    class Stream:
        def __init__(self, **settings):
            self.callback = settings["callback"]
            self.closed = False
            streams.append(self)

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            self.closed = True

        def emit(self, frames, *, overflow=False):
            # 合成固定頻率的警報聲，完全不開啟實體裝置或使用私人錄音。
            t = np.arange(frames) / SAMPLE_RATE_HZ
            samples = (0.8 * np.sin(2 * np.pi * 3200 * t)).astype(np.float32)[:, None]
            self.callback(samples, frames, None, SimpleNamespace(input_overflow=overflow))

    monkeypatch.setattr(audio, "datetime", CaptureClock)
    monkeypatch.setattr(SoundClassifier, "_default_loader", staticmethod(load))
    database = tmp_path / "soundguard.sqlite3"
    controller = create_real_controller(
        db_path=database,
        capture_factory=lambda error, gap: audio.AudioCapture(
            input_sample_rate=SAMPLE_RATE_HZ, stream_factory=Stream, on_error=error,
        ),
    )
    controller.set_mode("indoor")

    def wait_for_audio(previous_id=None):
        def is_new():
            snapshot = controller.get_snapshot()
            assert snapshot.status != "error", snapshot.error
            return snapshot.latest_audio is not None and snapshot.latest_audio["chunk_id"] != previous_id

        wait_for(is_new)
        return controller.get_snapshot()

    def wait_until_running():
        def is_running():
            snapshot = controller.get_snapshot()
            assert snapshot.status != "error", snapshot.error
            return snapshot.status == "running"

        wait_for(is_running, timeout=45)

    try:
        controller.start()
        wait_until_running()
        streams[0].emit(WINDOW_SAMPLES)
        first = wait_for_audio()
        assert first.classification["predictions"][0]["label_id"] == "smoke_alarm"
        assert first.classification["predictions"][0]["score"] >= 0.5
        assert not first.recent_events

        # 下一個命中在斷點後，不能接續上一段聲音的連擊。
        now += timedelta(seconds=2)
        streams[0].emit(WINDOW_SAMPLES, overflow=True)
        after_gap = wait_for_audio(first.latest_audio["chunk_id"])
        assert not after_gap.recent_events and not after_gap.unsaved_events
        assert after_gap.latest_audio["captured_at"] == now - timedelta(seconds=0.975)
        now += timedelta(seconds=0.48)
        streams[0].emit(HOP_SAMPLES)
        wait_for(lambda: len(controller.get_snapshot().pending_events) == 1)
        snapshot = controller.get_snapshot()
        event = snapshot.pending_events[0]
        event_id = event["event_id"]
        assert event["level"] == "high" and event["mode"] == "indoor"
        assert event["chunk_id"] == snapshot.latest_audio["chunk_id"] == snapshot.classification["chunk_id"]
        frequencies, amplitudes = snapshot.spectrum
        assert abs(float(frequencies[np.argmax(amplitudes)]) - 3200) < 1
        assert events.get_event(event_id, db_path=database) == event

        controller.stop()
        wait_for(lambda: controller.get_snapshot().status == "stopped")
        assert streams[0].closed
        controller.acknowledge(event_id)
        wait_for(lambda: not controller.get_snapshot().pending_events)
        confirmed = events.get_event(event_id, db_path=database)
        assert confirmed["status"] == "acknowledged" and confirmed["acknowledged_at"] is not None
        controller.start()
        wait_until_running()
        now += timedelta(seconds=2)
        streams[1].emit(WINDOW_SAMPLES)
        restarted = wait_for_audio()
        assert restarted.classification["predictions"][0]["label_id"] == "smoke_alarm"
        assert len(streams) == 2 and model_loads == [Path(model_dir).resolve()]
        assert controller.get_snapshot().recent_events == [confirmed]
        assert events.list_events(db_path=database) == [confirmed]
    finally:
        controller.stop()
        wait_for(lambda: controller.get_snapshot().status in ("stopped", "error"))


def test_real_mode_surfaces_missing_local_model_without_opening_microphone(tmp_path, monkeypatch):
    monkeypatch.setenv("SOUNDGUARD_YAMNET_MODEL_DIR", str(tmp_path / "missing-model"))
    opened = []
    controller = create_real_controller(
        db_path=tmp_path / "soundguard.sqlite3",
        capture_factory=lambda error, gap: opened.append(True),
    )
    controller.start()
    wait_for(lambda: controller.get_snapshot().status == "error", timeout=45)
    snapshot = controller.get_snapshot()
    assert "SOUNDGUARD_YAMNET_MODEL_DIR" in snapshot.error
    assert not opened and not snapshot.recent_events and snapshot.classification is None
