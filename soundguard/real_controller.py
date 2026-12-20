"""在背景協調收音、辨識、警示與事件儲存。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
import logging
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import monotonic, sleep
from typing import TYPE_CHECKING, Protocol

from soundguard import events
from soundguard.controller import HISTORY_LIMIT, MonitoringSnapshot, Spectrum
from soundguard.contracts import (
    HOP_SAMPLES,
    SAMPLE_RATE_HZ,
    AlertEvent,
    AudioChunk,
    ClassificationResult,
    Mode,
)

if TYPE_CHECKING:
    from soundguard.audio import ReleaseResult


logger = logging.getLogger(__name__)
AUDIO_QUEUE_SIZE = 2
CAPTURE_CLEANUP_TIMEOUT = 6.0
SESSION_GRACE_SECONDS = 20.0
_HOP_SECONDS = HOP_SAMPLES / SAMPLE_RATE_HZ
_microphone_lock = Lock()
_microphone_quarantined = Event()
_quarantined_capture: Capture | None = None


class Capture(Protocol):
    @property
    def state(self) -> str: ...
    @property
    def dropped_blocks(self) -> int: ...
    @property
    def input_overflows(self) -> int: ...
    @property
    def device_released(self) -> bool: ...
    @property
    def last_release_result(self) -> ReleaseResult | None: ...
    def start(self, on_chunk: Callable[[AudioChunk], None]) -> None: ...
    def stop(self) -> ReleaseResult: ...


class Classifier(Protocol):
    def prepare_model(self) -> None: ...
    def load_model(self) -> None: ...
    def classify(self, chunk: AudioChunk) -> ClassificationResult: ...


class AlertProcessor(Protocol):
    def evaluate(self, result: ClassificationResult, mode: Mode, detected_at: datetime) -> list[AlertEvent]: ...
    def break_continuity(self) -> None: ...


class EventStore(Protocol):
    def save_event(self, event: AlertEvent) -> None: ...
    def get_event(self, event_id: str) -> AlertEvent | None: ...
    def load_event_snapshot(self, limit: int) -> events.EventSnapshot: ...
    def acknowledge(self, event_id: str, at: datetime) -> AlertEvent | None: ...


CaptureFactory = Callable[[Callable[[Exception], None], Callable[[], None]], Capture]
StoreFactory = Callable[[], AbstractContextManager[EventStore]]


class RealController:
    def __init__(
        self,
        capture_factory: CaptureFactory,
        classifier: Classifier | None,
        alerts: AlertProcessor,
        open_store: StoreFactory | None,
        compute_spectrum: Callable[[AudioChunk], Spectrum],
        *,
        cleanup_timeout: float = CAPTURE_CLEANUP_TIMEOUT,
        session_timeout: float | None = None,
    ) -> None:
        self._capture_factory = capture_factory
        self._classifier = classifier
        self._alerts = alerts
        self._open_store = open_store
        self._compute_spectrum = compute_spectrum
        self._cleanup_timeout = cleanup_timeout
        self._session_timeout = session_timeout
        self._last_heartbeat = 0.0
        self._condition = Condition()
        self._worker: Thread | None = None
        self._chunks: deque[tuple[AudioChunk, bool]] = deque()
        self._confirmations: dict[str, datetime] = {}
        self._stop_requested = False
        self._start_requested = False
        self._history_requested = False
        self._gap = False
        self._capture_error: Exception | None = None
        self._model_loaded = False
        self._run = 0
        self._unavailable = "真實監測需要正式分類器與事件儲存模組。" if (
            classifier is None or open_store is None
        ) else None
        self._snapshot = MonitoringSnapshot(
            "error" if self._unavailable else "stopped",
            "general", None, None, None, [], error=self._unavailable,
            pending_events=[], unsaved_events=[], can_start=self._unavailable is None,
        )

    def start(self) -> None:
        with self._condition:
            if not self._snapshot.can_start or self._snapshot.status not in ("stopped", "error"):
                return
            self._start_requested = True
            self._stop_requested = False
            self._capture_error = None
            self._gap = False
            self._chunks.clear()
            self._run += 1
            self._update(
                status="starting", error=None, input_overflows=0, dropped_blocks=0, dropped_windows=0,
                latest_audio=None, spectrum=None, classification=None, startup_phase="initializing",
                received_windows=0, processed_windows=0, empty_results=0, last_inference_ms=None,
                inference_in_progress=False, latest_triggered_alert=False,
            )
            if self._session_timeout is not None:
                self._last_heartbeat = monotonic()
                watchdog = Thread(target=self._watch_session, args=(self._run,),
                                  name="soundguard-session", daemon=True)
                try:
                    watchdog.start()
                except RuntimeError:
                    self._start_requested = False
                    self._update(status="error", error="無法啟動工作階段監控。", startup_phase=None)
                    return
            self._schedule()

    def heartbeat(self) -> None:
        # 共用監測區收到瀏覽器刷新才續期，逾期的工作不能復活。
        with self._condition:
            if self._session_timeout is None or self._snapshot.status not in ("starting", "running"):
                return
            now = monotonic()
            if now - self._last_heartbeat >= self._session_timeout:
                self.stop()
            else:
                self._last_heartbeat = now

    def _watch_session(self, run: int) -> None:
        assert self._session_timeout is not None
        with self._condition:
            while self._run == run and self._snapshot.status in ("starting", "running"):
                remaining = self._last_heartbeat + self._session_timeout - monotonic()
                if remaining <= 0:
                    self.stop()
                    return
                self._condition.wait(remaining)

    def stop(self) -> None:
        with self._condition:
            if self._snapshot.status in ("starting", "running"):
                self._stop_requested = True
                self._update(status="stopping", startup_phase=None)

    def set_mode(self, mode: Mode) -> None:
        with self._condition:
            self._update(mode=mode)

    def acknowledge(self, event_id: str) -> None:
        with self._condition:
            if self._open_store is None or any(
                event["event_id"] == event_id for event in self._snapshot.unsaved_events or []
            ):
                # 未儲存時收到的確認不能延後套用到補寫成功的事件。
                return
            self._confirmations.setdefault(event_id, datetime.now(UTC))
            self._schedule()

    def refresh_history(self) -> None:
        with self._condition:
            if self._open_store is not None:
                self._history_requested = True
                self._schedule()

    def get_snapshot(self) -> MonitoringSnapshot:
        with self._condition:
            snapshot = self._snapshot
            needs_polling = self._worker is not None
        # 大量歷史的複製在鎖外做，避免讓音訊回呼等待。
        return replace(
            snapshot,
            needs_polling=needs_polling,
            latest_audio=snapshot.latest_audio.copy() if snapshot.latest_audio else None,
            classification={
                "chunk_id": snapshot.classification["chunk_id"],
                "predictions": [item.copy() for item in snapshot.classification["predictions"]],
            } if snapshot.classification else None,
            recent_events=[event.copy() for event in snapshot.recent_events],
            pending_events=[event.copy() for event in snapshot.pending_events or []],
            unsaved_events=[event.copy() for event in snapshot.unsaved_events or []],
            new_high_alerts=tuple(event.copy() for event in snapshot.new_high_alerts),
        )

    def _update(self, **changes: object) -> None:
        # 呼叫端持有鎖，讓畫面一次讀到完整快照。
        self._snapshot = replace(self._snapshot, **changes)
        if "status" in changes:
            # 讓工作階段監控在啟停或失敗時立即重新確認狀態。
            self._condition.notify_all()

    def _schedule(self) -> None:
        if self._worker is None:
            worker = Thread(target=self._work, name="soundguard-monitor", daemon=True)
            self._worker = worker
            try:
                worker.start()
            except RuntimeError:
                self._worker = None
                self._start_requested = False
                self._update(status="error", error="無法啟動背景工作。", startup_phase=None)
                logger.exception("無法啟動監測工作。")
        self._condition.notify_all()

    def _enqueue(self, run: int, chunk: AudioChunk) -> None:
        with self._condition:
            if run != self._run or self._stop_requested or self._snapshot.status not in ("starting", "running"):
                return
            # 只保留最新兩個待推論視窗，收音端不用等模型。
            dropped_windows = self._snapshot.dropped_windows
            if len(self._chunks) == AUDIO_QUEUE_SIZE:
                self._chunks.popleft()
                first_chunk, _ = self._chunks[0]
                self._chunks[0] = first_chunk, True
                dropped_windows += 1
            self._chunks.append((chunk, self._gap))
            self._gap = False
            self._update(
                received_windows=self._snapshot.received_windows + 1,
                dropped_windows=dropped_windows,
            )
            self._condition.notify()

    def _signal_gap(self, run: int) -> None:
        with self._condition:
            if run == self._run and not self._stop_requested and self._snapshot.status in ("starting", "running"):
                self._gap = True

    def _signal_error(self, run: int, error: Exception) -> None:
        with self._condition:
            if run == self._run and self._snapshot.status in ("starting", "running"):
                self._capture_error = error
                self._condition.notify()

    def _work(self) -> None:
        assert self._open_store is not None
        stage = "讀取事件紀錄"
        failure = None
        try:
            with self._open_store() as store:
                with self._condition:
                    self._history_requested = False
                self._reload_history(store)
                while True:
                    with self._condition:
                        request = None
                        refresh = False
                        if self._start_requested:
                            self._start_requested = False
                            run = self._run
                        else:
                            run = None
                            request = next(iter(self._confirmations.items()), None)
                            if request:
                                del self._confirmations[request[0]]
                            elif self._history_requested:
                                self._history_requested = False
                                refresh = True
                    if run is not None:
                        stage = "監測"
                        self._monitor(store, run)
                        with self._condition:
                            if self._snapshot.status != "error" and not self._start_requested:
                                self._update(status="stopped")
                    elif request:
                        stage = "儲存確認狀態"
                        self._confirm(store, *request)
                    elif refresh:
                        stage = "重新讀取事件紀錄"
                        self._reload_history(store)
                    else:
                        break
                stage = "關閉事件儲存"
        except Exception as exc:
            logger.exception("背景作業失敗：%s", stage)
            failure = f"{stage}失敗：{exc}"
        finally:
            with self._condition:
                self._worker = None
                # 結束工作前剛送到的操作由下一輪接手。
                if failure is not None:
                    self._start_requested = False
                    self._history_requested = False
                    self._confirmations.clear()
                    self._update(status="error", error=failure, startup_phase=None)
                elif self._start_requested or self._confirmations or self._history_requested:
                    self._schedule()

    def _monitor(self, store: EventStore, run: int) -> None:
        global _quarantined_capture
        assert self._classifier is not None
        capture = None
        owns_device = False
        stage = "儲存尚未寫入的警示"
        try:
            if self._cancelled():
                return
            for event in self.get_snapshot().unsaved_events or []:
                self._persist(store, event)
            if self._cancelled():
                return
            stage = "取得麥克風"
            owns_device = _microphone_lock.acquire(blocking=False)
            if not owns_device:
                if _microphone_quarantined.is_set():
                    with self._condition:
                        self._update(can_start=False)
                    raise RuntimeError("先前無法確認麥克風已釋放。請停止並重新啟動 SoundGuard 的 Python 程序。")
                # 分頁競爭或重新整理後的寬限期是可重試狀態，無須記錄例外堆疊。
                with self._condition:
                    self._update(
                        status="error", startup_phase=None,
                        error="麥克風正由另一個工作階段使用。請先在原分頁停止監測。"
                              "若剛重新整理或關閉分頁，請等候 20 秒心跳寬限及裝置清理"
                              "（最多另需 6 秒），再按「開始監測」。",
                    )
                return
            if not self._model_loaded:
                stage = "初始化分類模型"
                self._classifier.prepare_model()
                with self._condition:
                    if self._stop_requested:
                        return
                    self._update(startup_phase="loading_model")
                stage = "載入分類模型"
                self._classifier.load_model()
                self._model_loaded = True
            if self._cancelled():
                return
            stage = "啟動音訊裝置"
            with self._condition:
                if self._stop_requested:
                    return
                self._update(startup_phase="opening_microphone")
            capture = self._capture_factory(
                lambda error: self._signal_error(run, error), lambda: self._signal_gap(run)
            )
            if self._cancelled():
                # 還未開啟串流，直接放棄本次啟動。
                capture = None
                return
            capture.start(lambda chunk: self._enqueue(run, chunk))
            with self._condition:
                if not self._stop_requested:
                    self._update(status="running", startup_phase=None)
            stage = "處理音訊、警示或事件寫入"
            self._consume(store, capture)
        except Exception as exc:
            raise RuntimeError(f"{stage}：{exc}") from exc
        finally:
            try:
                if capture is not None:
                    with self._condition:
                        self._update(status="stopping", startup_phase=None)
                    try:
                        self._close_capture(capture)
                    except Exception as exc:
                        # 清理結果不明時保留程序鎖，連其他 Session 也不能再開裝置。
                        owns_device = False
                        _quarantined_capture = capture
                        _microphone_quarantined.set()
                        with self._condition:
                            self._update(can_start=False)
                        raise RuntimeError(
                            f"{exc} 麥克風已鎖定，請停止並重新啟動 SoundGuard 的 Python 程序。"
                        ) from exc
            finally:
                if owns_device:
                    _microphone_lock.release()
                with self._condition:
                    self._chunks.clear()
                    self._update(latest_audio=None, spectrum=None, classification=None, inference_in_progress=False)

    def _close_capture(self, capture: Capture) -> None:
        # 外層期限讓監測工作及資料庫能在底層清理卡住時結束。
        deadline = monotonic() + self._cleanup_timeout
        outcome: list[tuple[ReleaseResult, bool] | Exception] = []

        def close() -> None:
            try:
                result = capture.stop()
                while result.state == "stopping":
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("音訊裝置清理逾時。")
                    sleep(min(0.05, remaining))
                    latest = capture.last_release_result
                    if latest is not None:
                        result = latest
                confirmed = (
                    result.state == capture.state == "stopped" and result.released
                    and result.stream_closed and result.worker_stopped
                    and result.error is None and capture.device_released
                )
                if monotonic() > deadline:
                    raise TimeoutError("音訊裝置清理逾時。")
                outcome.append((result, confirmed))
            except Exception as exc:
                outcome.append(exc)

        cleanup = Thread(target=close, name="soundguard-audio-cleanup", daemon=True)
        cleanup.start()
        cleanup.join(timeout=max(0, deadline - monotonic()))
        if cleanup.is_alive() or not outcome:
            raise TimeoutError("音訊裝置清理逾時。")
        if isinstance(outcome[0], Exception):
            raise outcome[0]
        result, confirmed = outcome[0]
        with self._condition:
            self._update(input_overflows=result.input_overflows, dropped_blocks=result.dropped_blocks)
        if not confirmed:
            detail = f" {result.error}" if result.error else ""
            raise RuntimeError(f"無法確認音訊裝置已釋放。{detail}")

    def _refresh_audio_counts(self, capture: Capture) -> None:
        overflows, drops = capture.input_overflows, capture.dropped_blocks
        with self._condition:
            if (overflows, drops) != (self._snapshot.input_overflows, self._snapshot.dropped_blocks):
                self._update(input_overflows=overflows, dropped_blocks=drops)

    def _cancelled(self) -> bool:
        with self._condition:
            if self._capture_error is not None:
                raise self._capture_error
            return self._stop_requested

    def _consume(self, store: EventStore, capture: Capture) -> None:
        assert self._classifier is not None
        previous: AudioChunk | None = None
        needs_gap = True
        while True:
            with self._condition:
                ready = self._condition.wait_for(
                    lambda: self._stop_requested or self._capture_error is not None
                    or bool(self._confirmations) or self._history_requested or bool(self._chunks),
                    timeout=0.5,
                )
                if self._capture_error is not None:
                    raise self._capture_error
                if self._stop_requested:
                    return
                request = next(iter(self._confirmations.items()), None)
                refresh = False
                if request:
                    del self._confirmations[request[0]]
                elif self._history_requested:
                    self._history_requested = False
                    refresh = True
                elif ready:
                    chunk, queued_gap = self._chunks.popleft()
                    mode = self._snapshot.mode
            if not ready:
                # 即使尚未切出完整視窗，也回報 A 已知的原始佇列遺失。
                self._refresh_audio_counts(capture)
                continue
            if request:
                self._confirm(store, *request)
                continue
            if refresh:
                self._reload_history(store)
                continue

            self._refresh_audio_counts(capture)
            # 診斷計數可能已包含較晚的區塊，斷點依視窗上的旗標處理。
            needs_gap |= queued_gap
            if previous is not None:
                delta = (chunk["captured_at"] - previous["captured_at"]).total_seconds()
                if chunk["chunk_id"] == previous["chunk_id"] or delta <= 0:
                    needs_gap = True
                    continue
                needs_gap |= abs(delta - _HOP_SECONDS) > _HOP_SECONDS / 2
            with self._condition:
                if self._stop_requested:
                    return
                self._update(inference_in_progress=True)
            inference_started = monotonic()
            result = self._classifier.classify(chunk)
            inference_ms = (monotonic() - inference_started) * 1000
            if result["chunk_id"] != chunk["chunk_id"]:
                raise ValueError("分類結果的 chunk_id 與音訊不一致。")
            spectrum = self._compute_spectrum(chunk)
            if needs_gap:
                if self._cancelled():
                    return
                self._alerts.break_continuity()
                needs_gap = False
            # 進入警示判斷前最後檢查一次。已開始判斷的事件可以完成儲存。
            if self._cancelled():
                return
            events = self._alerts.evaluate(result, mode, chunk["captured_at"])
            previous = chunk
            # 複製最新訊號，避免上游重用陣列時影響 UI。
            audio = chunk.copy()
            audio["samples"] = audio["samples"].copy()
            audio["samples"].setflags(write=False)
            spectrum = (spectrum[0].copy(), spectrum[1].copy())
            for values in spectrum:
                values.setflags(write=False)
            with self._condition:
                high_alerts = tuple(event.copy() for event in events if event["level"] == "high")
                self._update(
                    latest_audio=audio, spectrum=spectrum,
                    classification={"chunk_id": result["chunk_id"],
                                    "predictions": [item.copy() for item in result["predictions"]]},
                    latest_triggered_alert=bool(events), unsaved_events=[event.copy() for event in events],
                    new_high_alerts=(self._snapshot.new_high_alerts + high_alerts)[-32:],
                    processed_windows=self._snapshot.processed_windows + 1,
                    empty_results=self._snapshot.empty_results + int(not result["predictions"]),
                    last_inference_ms=inference_ms, inference_in_progress=False,
                )
            for event in events:
                self._persist(store, event)

    def _persist(self, store: EventStore, event: AlertEvent) -> None:
        try:
            store.save_event(event.copy())
            # 補寫可能命中同一個 ID，畫面以儲存後的紀錄為準。
            saved = store.get_event(event["event_id"])
            if saved is None:
                raise RuntimeError("找不到已寫入的事件。")
        except Exception as exc:
            raise RuntimeError(f"警示尚未儲存：{exc}") from exc
        with self._condition:
            remaining = [item for item in self._snapshot.unsaved_events or []
                         if item["event_id"] != event["event_id"]]
            self._update(unsaved_events=remaining)
            self._record_saved(saved)

    def _confirm(self, store: EventStore, event_id: str, at: datetime) -> None:
        event = store.acknowledge(event_id, at)
        if event is not None:
            with self._condition:
                self._record_saved(event)

    def _record_saved(self, event: AlertEvent) -> None:
        def merge(events: list[AlertEvent]) -> list[AlertEvent]:
            remaining = [item for item in events if item["event_id"] != event["event_id"]]
            return sorted([event.copy(), *remaining], key=lambda item: item["detected_at"], reverse=True)

        pending = merge(self._snapshot.pending_events or [])
        self._update(
            recent_events=merge(self._snapshot.recent_events)[:HISTORY_LIMIT],
            pending_events=[item for item in pending if item["status"] == "active"],
        )

    def _reload_history(self, store: EventStore) -> None:
        snapshot = store.load_event_snapshot(HISTORY_LIMIT)
        recent = [event.copy() for event in snapshot["history"]]
        pending = [event.copy() for event in snapshot["unacknowledged"]]
        with self._condition:
            self._update(recent_events=recent, pending_events=pending)


class _YamnetClassifier:
    """取得麥克風鎖後才匯入 TensorFlow，跨分頁重用 B 的執行緒安全預設模型。"""

    def prepare_model(self) -> None:
        from soundguard import classifier

        self._classifier = classifier

    def load_model(self) -> None:
        self._classifier.load_model()

    def classify(self, chunk: AudioChunk) -> ClassificationResult:
        return self._classifier.classify(chunk)


class SQLiteEventStore:
    """E 管理每筆操作的交易與連線，D 只傳入共用的資料庫路徑。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = db_path

    def save_event(self, event: AlertEvent) -> None:
        events.save_event(event, db_path=self._db_path)

    def get_event(self, event_id: str) -> AlertEvent | None:
        return events.get_event(event_id, db_path=self._db_path)

    def load_event_snapshot(self, limit: int) -> events.EventSnapshot:
        return events.load_event_snapshot(limit, db_path=self._db_path)

    def acknowledge(self, event_id: str, at: datetime) -> AlertEvent | None:
        return events.acknowledge_event(event_id, at, db_path=self._db_path)


def create_real_controller(
    *, db_path: str | Path | None = None, capture_factory: CaptureFactory | None = None,
    session_timeout: float | None = None,
) -> RealController:
    from soundguard.alert_engine import AlertEngine
    from soundguard.audio import AudioCapture, compute_spectrum

    def open_capture(on_error: Callable[[Exception], None], on_gap: Callable[[], None]) -> Capture:
        return AudioCapture(on_error=on_error, on_gap=on_gap)

    @contextmanager
    def open_store():
        # SQLite 連線由 E 在背景呼叫時開關。
        yield SQLiteEventStore(db_path)

    return RealController(capture_factory or open_capture, _YamnetClassifier(),
                          AlertEngine(), open_store, compute_spectrum, session_timeout=session_timeout)
