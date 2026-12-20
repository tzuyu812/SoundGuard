"""提供 UI 可獨立操作的模擬監測。"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Literal, Protocol
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from soundguard.contracts import (
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    AlertEvent,
    AlertLevel,
    AudioChunk,
    ClassificationResult,
    LabelId,
    Mode,
)

MonitoringStatus = Literal["stopped", "starting", "running", "stopping", "error"]
StartupPhase = Literal["initializing", "loading_model", "opening_microphone"]
Spectrum = tuple[NDArray[np.float32], NDArray[np.float32]]
STEP_SECONDS = 6
HISTORY_LIMIT = 100
# 固定順序方便展示與測試，先看到中度，再看到高危險警示。
SCENARIOS: tuple[tuple[LabelId, AlertLevel, float, int], ...] = (
    ("car_horn", "medium", 0.88, 360),
    ("smoke_alarm", "high", 0.74, 900),
    ("glass_break", "low", 0.58, 1500),
)


@dataclass(frozen=True)
class MonitoringSnapshot:
    status: MonitoringStatus
    mode: Mode
    latest_audio: AudioChunk | None
    spectrum: Spectrum | None
    classification: ClassificationResult | None
    recent_events: list[AlertEvent]
    dropped_blocks: int = 0
    error: str | None = None
    suppressed_events: int = 0
    dropped_windows: int = 0
    pending_events: list[AlertEvent] | None = None
    unsaved_events: list[AlertEvent] | None = None
    can_start: bool = True
    startup_phase: StartupPhase | None = None
    received_windows: int = 0
    processed_windows: int = 0
    empty_results: int = 0
    last_inference_ms: float | None = None
    inference_in_progress: bool = False
    latest_triggered_alert: bool = False
    new_high_alerts: tuple[AlertEvent, ...] = ()
    input_overflows: int = 0
    needs_polling: bool = True


class MonitoringController(Protocol):
    # 真實監測可以沿用這組操作，畫面只讀快照。
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def set_mode(self, mode: Mode) -> None: ...
    def acknowledge(self, event_id: str) -> None: ...
    def get_snapshot(self) -> MonitoringSnapshot: ...


class MockController:
    def __init__(
        self,
        clock: Callable[[], float] = monotonic,
        utc_now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._clock = clock
        self._utc_now = utc_now
        self._mode: Mode = "general"
        self._started_at: float | None = None
        self._step = -1
        self._audio: AudioChunk | None = None
        self._spectrum: Spectrum | None = None
        self._classification: ClassificationResult | None = None
        self._events: list[AlertEvent] = []
        self._suppressed_events = 0
        self._processed_windows = 0
        self._latest_triggered_alert = False

    def start(self) -> None:
        if self._started_at is None:
            self._started_at = self._clock()
            self._step = -1
            self._processed_windows = 0

    def stop(self) -> None:
        self._started_at = None
        # 停機時保留事件，只清掉即時訊號和分類。
        self._audio = None
        self._spectrum = None
        self._classification = None

    def set_mode(self, mode: Mode) -> None:
        self._mode = mode

    def acknowledge(self, event_id: str) -> None:
        for event in self._events:
            if event["event_id"] == event_id and event["status"] == "active":
                event["status"] = "acknowledged"
                event["acknowledged_at"] = max(event["detected_at"], self._utc_now())
                return

    def get_snapshot(self) -> MonitoringSnapshot:
        if self._started_at is not None:
            # 同一段時間只產生一次資料，分頁休眠後不補發舊警示。
            step = int((self._clock() - self._started_at) // STEP_SECONDS)
            if step > self._step:
                self._publish_step(step)

        classification = self._classification
        return MonitoringSnapshot(
            status="stopped" if self._started_at is None else "running",
            mode=self._mode,
            latest_audio=self._audio.copy() if self._audio else None,
            spectrum=self._spectrum,
            classification={
                "chunk_id": classification["chunk_id"],
                "predictions": [item.copy() for item in classification["predictions"]],
            } if classification else None,
            recent_events=[event.copy() for event in self._events],
            suppressed_events=self._suppressed_events,
            received_windows=self._processed_windows,
            processed_windows=self._processed_windows,
            latest_triggered_alert=self._latest_triggered_alert,
            new_high_alerts=tuple(event.copy() for event in reversed(self._events) if event["level"] == "high"),
        )

    def _publish_step(self, step: int) -> None:
        label, level, score, frequency = SCENARIOS[step % len(SCENARIOS)]
        timestamp = self._utc_now()
        chunk_id = uuid4().hex
        seconds = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE_HZ
        envelope = 0.65 + 0.35 * np.sin(2 * np.pi * 4 * seconds)
        samples = (0.7 * envelope * np.sin(2 * np.pi * frequency * seconds)).astype(np.float32)

        # 頻譜與波形共用同一窗合成樣本。頻譜只保留單邊振幅。
        window = np.hanning(WINDOW_SAMPLES)
        magnitudes = np.abs(np.fft.rfft(samples * window)) / window.sum()
        magnitudes[1:-1] *= 2
        frequencies = np.fft.rfftfreq(WINDOW_SAMPLES, d=1 / SAMPLE_RATE_HZ).astype(np.float32)
        amplitudes = magnitudes.astype(np.float32)
        for values in (samples, frequencies, amplitudes):
            values.setflags(write=False)

        self._step = step
        self._processed_windows += 1
        self._latest_triggered_alert = False
        self._audio = {
            "chunk_id": chunk_id,
            "captured_at": timestamp - timedelta(seconds=WINDOW_SAMPLES / SAMPLE_RATE_HZ),
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "samples": samples,
        }
        self._spectrum = (frequencies, amplitudes)
        self._classification = {
            "chunk_id": chunk_id,
            "predictions": [{"label_id": label, "score": score}],
        }
        # 每次開始只示範一輪警示，訊號仍持續更新。
        if step >= len(SCENARIOS):
            return

        if len(self._events) >= HISTORY_LIMIT:
            # 只讓最舊的已確認事件讓位，待確認事件保留到使用者處理。
            oldest_confirmed = next(
                (index for index in reversed(range(len(self._events)))
                 if self._events[index]["status"] == "acknowledged"),
                None,
            )
            if oldest_confirmed is None:
                self._suppressed_events += 1
                return
            del self._events[oldest_confirmed]

        self._events.append({
            "event_id": uuid4().hex,
            "chunk_id": chunk_id,
            "detected_at": timestamp,
            "label_id": label,
            "score": score,
            "level": level,
            "mode": self._mode,
            "status": "active",
            "acknowledged_at": None,
        })
        self._latest_triggered_alert = True
        self._events.sort(key=lambda event: event["detected_at"], reverse=True)
