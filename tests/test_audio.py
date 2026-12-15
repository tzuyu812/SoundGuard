"""Unit tests for soundguard.audio (Module A)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
import io
import threading
import time
from typing import Any

import numpy as np
import pytest

from soundguard import audio
from soundguard.audio import (
    OVERLAP_SAMPLES,
    AudioCapture,
    AudioDeviceReleaseError,
    AudioWindowBuffer,
    ReleaseResult,
    StreamingResampler,
    _BoundedLatestQueue,
    _RawAudioBlock,
    compute_spectrum,
    get_dropped_blocks,
    get_input_overflows,
    list_input_devices,
    resample_to_target,
    resolve_input_device,
    start_capture,
    stop_capture,
    to_mono_float32,
    validate_audio_chunk,
)
from soundguard.contracts import (
    HOP_SAMPLES,
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    AudioChunk,
)
from tests.fixtures import mock_audio_chunk


class FakeStatus:
    def __init__(self, *, input_overflow: bool = False) -> None:
        self.input_overflow = input_overflow


class FakeInputStream:
    """In-memory replacement for sounddevice.InputStream."""

    def __init__(
        self,
        *,
        samplerate: int,
        blocksize: int,
        device: Any = None,
        channels: int = 1,
        dtype: str = "float32",
        callback: Any = None,
    ) -> None:
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.device = device
        self.channels = channels
        self.dtype = dtype
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False
        self.start_calls = 0
        self.stop_calls = 0
        self.close_calls = 0

    def start(self) -> None:
        self.started = True
        self.start_calls += 1

    def stop(self) -> None:
        self.stopped = True
        self.stop_calls += 1

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1

    def emit(
        self,
        samples: np.ndarray,
        *,
        overflow: bool = False,
    ) -> None:
        assert self.callback is not None
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        self.callback(arr, arr.shape[0], None, FakeStatus(input_overflow=overflow))


def _wait_for(predicate: Any, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# ---------------------------------------------------------------------------
# Contract validation & preprocessing tests
# ---------------------------------------------------------------------------


def test_validate_audio_chunk_accepts_fixture() -> None:
    chunk = mock_audio_chunk()
    samples = validate_audio_chunk(chunk)
    assert samples.shape == (WINDOW_SAMPLES,)
    assert samples.dtype == np.float32


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.update({"chunk_id": ""}),
        lambda c: c.update({"captured_at": datetime(2026, 12, 10, 12, 0)}),
        lambda c: c.update({"sample_rate_hz": 44100}),
        lambda c: c.update({"samples": np.zeros(WINDOW_SAMPLES, dtype=np.float64)}),
        lambda c: c.update({"samples": np.zeros(1000, dtype=np.float32)}),
        lambda c: c.update({"samples": np.full(WINDOW_SAMPLES, np.nan, dtype=np.float32)}),
        lambda c: c.update({"samples": np.full(WINDOW_SAMPLES, 1.5, dtype=np.float32)}),
    ],
)
def test_validate_audio_chunk_rejects_invalid_inputs(mutator: Any) -> None:
    chunk: dict[str, Any] = dict(mock_audio_chunk())
    mutator(chunk)
    with pytest.raises((ValueError, TypeError)):
        validate_audio_chunk(chunk)  # type: ignore[arg-type]


def test_to_mono_float32_downmixes_stereo_and_clips() -> None:
    stereo = np.array(
        [
            [0.5, -0.5],
            [1.0, 1.0],
            [2.0, 2.0],
            [-2.0, -1.0],
        ],
        dtype=np.float32,
    )
    mono = to_mono_float32(stereo)
    assert mono.dtype == np.float32
    assert mono.shape == (4,)
    np.testing.assert_allclose(mono, np.array([0.0, 1.0, 1.0, -1.0], dtype=np.float32))


def test_to_mono_float32_rejects_non_finite_and_invalid_ndim() -> None:
    with pytest.raises(ValueError):
        to_mono_float32(np.array([0.0, np.inf], dtype=np.float32))
    with pytest.raises(ValueError):
        to_mono_float32(np.zeros((2, 2, 2), dtype=np.float32))


def test_resample_to_target_preserves_frequency_and_bounds() -> None:
    orig_sr = 48_000
    duration_s = 1.0
    freq_hz = 1_000.0
    t = np.arange(int(orig_sr * duration_s), dtype=np.float32) / orig_sr
    signal = (0.8 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)

    resampled = resample_to_target(signal, orig_sr=orig_sr, target_sr=SAMPLE_RATE_HZ)
    assert resampled.dtype == np.float32
    assert abs(resampled.size - SAMPLE_RATE_HZ) <= 2
    assert np.all(np.isfinite(resampled))
    assert float(np.max(np.abs(resampled))) <= 1.0

    # Verify dominant frequency remains ~1000 Hz after resampling.
    chunk: AudioChunk = {
        "chunk_id": "resampled-1khz",
        "captured_at": datetime(2026, 12, 10, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": resampled[:WINDOW_SAMPLES],
    }
    freqs, mags = compute_spectrum(chunk)
    peak_freq = float(freqs[int(np.argmax(mags))])
    assert abs(peak_freq - freq_hz) <= 5.0


# ---------------------------------------------------------------------------
# Overlapping window buffer tests
# ---------------------------------------------------------------------------


def test_window_buffer_emits_overlapping_windows_with_correct_timestamps() -> None:
    buf = AudioWindowBuffer()
    total_samples = WINDOW_SAMPLES + 2 * HOP_SAMPLES
    ramp = np.linspace(-0.9, 0.9, total_samples, dtype=np.float32)
    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))

    # Push in 1600-sample blocks (0.1 s each).
    chunks: list[AudioChunk] = []
    block_size = 1_600
    for offset in range(0, total_samples, block_size):
        block = ramp[offset : offset + block_size]
        block_time = t0 + timedelta(seconds=offset / SAMPLE_RATE_HZ)
        chunks.extend(buf.push(block, block_time))

    assert len(chunks) == 3

    expected_start_utc = t0.astimezone(UTC)
    seen_ids: set[str] = set()
    for idx, chunk in enumerate(chunks):
        validate_audio_chunk(chunk)
        assert chunk["chunk_id"] not in seen_ids
        seen_ids.add(chunk["chunk_id"])
        assert chunk["captured_at"].tzinfo == UTC
        expected_ts = expected_start_utc + timedelta(
            seconds=(idx * HOP_SAMPLES) / SAMPLE_RATE_HZ
        )
        assert chunk["captured_at"] == expected_ts

        start = idx * HOP_SAMPLES
        np.testing.assert_array_equal(
            chunk["samples"],
            ramp[start : start + WINDOW_SAMPLES],
        )
        # Published array must be read-only so downstream cannot mutate shared data.
        assert not chunk["samples"].flags.writeable

    # Overlap between consecutive windows must be exactly 7,920 samples.
    assert OVERLAP_SAMPLES == 7_920
    np.testing.assert_array_equal(
        chunks[0]["samples"][-OVERLAP_SAMPLES:],
        chunks[1]["samples"][:OVERLAP_SAMPLES],
    )
    np.testing.assert_array_equal(
        chunks[1]["samples"][-OVERLAP_SAMPLES:],
        chunks[2]["samples"][:OVERLAP_SAMPLES],
    )


def test_window_buffer_reset_discards_discontinuous_samples() -> None:
    buf = AudioWindowBuffer()
    t0 = datetime(2026, 12, 10, 0, 0, 0, tzinfo=UTC)

    partial = np.full(10_000, 0.25, dtype=np.float32)
    assert buf.push(partial, t0) == []
    assert buf.buffered_samples == 10_000

    buf.reset()
    assert buf.buffered_samples == 0

    t1 = t0 + timedelta(seconds=5)
    after_gap = np.full(WINDOW_SAMPLES, -0.5, dtype=np.float32)
    chunks = buf.push(after_gap, t1)
    assert len(chunks) == 1
    assert chunks[0]["captured_at"] == t1
    np.testing.assert_array_equal(chunks[0]["samples"], after_gap)


# ---------------------------------------------------------------------------
# Spectrum computation tests
# ---------------------------------------------------------------------------


def test_compute_spectrum_with_mock_silence_fixture() -> None:
    chunk = mock_audio_chunk()
    freqs, mags = compute_spectrum(chunk)

    expected_bins = WINDOW_SAMPLES // 2 + 1
    assert freqs.dtype == np.float32
    assert mags.dtype == np.float32
    assert freqs.ndim == 1 and mags.ndim == 1
    assert freqs.shape == (expected_bins,)
    assert mags.shape == (expected_bins,)
    assert np.all(np.isfinite(freqs)) and np.all(np.isfinite(mags))
    assert freqs[0] == pytest.approx(0.0)
    assert freqs[-1] == pytest.approx(SAMPLE_RATE_HZ / 2.0)
    assert np.all(np.diff(freqs) > 0)
    assert np.all(mags >= 0.0)
    assert np.all(mags == 0.0)


@pytest.mark.parametrize("window_type", ["hann", "hamming", "rect"])
def test_compute_spectrum_detects_sine_peak(window_type: Any) -> None:
    freq_hz = 440.0
    amp = 0.75
    t = np.arange(WINDOW_SAMPLES, dtype=np.float64) / SAMPLE_RATE_HZ
    samples = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    chunk: AudioChunk = {
        "chunk_id": f"sine-{window_type}",
        "captured_at": datetime(2026, 12, 10, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": samples,
    }

    freqs, mags = compute_spectrum(chunk, window=window_type)
    peak_idx = int(np.argmax(mags))
    assert abs(float(freqs[peak_idx]) - freq_hz) <= 2.0
    assert float(mags[peak_idx]) == pytest.approx(amp, rel=0.1)


# ---------------------------------------------------------------------------
# Bounded queue & drop/overflow handling tests
# ---------------------------------------------------------------------------


def test_bounded_latest_queue_keeps_newest_and_marks_gap() -> None:
    q = _BoundedLatestQueue(maxsize=2)
    t0 = datetime(2026, 12, 10, 0, tzinfo=UTC)

    b1 = _RawAudioBlock(np.full(4, 1.0, dtype=np.float32), t0)
    b2 = _RawAudioBlock(np.full(4, 2.0, dtype=np.float32), t0 + timedelta(seconds=1))
    b3 = _RawAudioBlock(np.full(4, 3.0, dtype=np.float32), t0 + timedelta(seconds=2))

    assert not q.put_latest(b1)
    assert not q.put_latest(b2)
    assert q.put_latest(b3)  # drops b1
    assert q.dropped_blocks == 1

    first, gap1 = q.get(timeout=0.1)
    second, gap2 = q.get(timeout=0.1)
    assert first is not None and float(first.samples[0]) == 2.0
    assert gap1 is True
    assert second is not None and float(second.samples[0]) == 3.0
    assert gap2 is False


# ---------------------------------------------------------------------------
# AudioCapture lifecycle, overflow recovery, and device release tests
# ---------------------------------------------------------------------------


def test_audio_capture_streams_windows_and_releases_device() -> None:
    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    received: list[AudioChunk] = []
    capture = AudioCapture(
        input_sample_rate=48_000,
        channels=2,
        blocksize=4_800,
        stream_factory=factory,
    )

    capture.start(received.append)
    # Repeated start is idempotent and must not create a second stream.
    capture.start(received.append)
    assert capture.is_running
    assert len(created_streams) == 1
    stream = created_streams[0]
    assert stream.started and stream.start_calls == 1

    # Feed 1.5 seconds of 48 kHz stereo audio -> expect 2 overlapping 16 kHz chunks.
    total_frames = 72_000
    t = np.arange(total_frames, dtype=np.float32) / 48_000.0
    left = (0.6 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)
    right = (0.4 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)
    stereo = np.column_stack((left, right))

    for offset in range(0, total_frames, 4_800):
        stream.emit(stereo[offset : offset + 4_800])

    assert _wait_for(lambda: len(received) >= 2), f"Expected >=2 chunks, got {len(received)}"
    for chunk in received:
        validate_audio_chunk(chunk)

    capture.stop()
    assert not capture.is_running
    assert stream.stopped and stream.closed
    assert stream.stop_calls == 1 and stream.close_calls == 1

    # Repeated stop is safe and does not call stop/close again.
    capture.stop()
    assert stream.stop_calls == 1 and stream.close_calls == 1

    # Restarting after stop must cleanly create a fresh stream.
    capture.start(received.append)
    assert len(created_streams) == 2
    capture.stop()
    assert created_streams[1].closed


def test_audio_capture_clears_overlap_buffer_on_overflow_or_queue_drop() -> None:
    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    gate = threading.Event()
    received: list[AudioChunk] = []

    def slow_consumer(chunk: AudioChunk) -> None:
        received.append(chunk)
        if len(received) == 1:
            gate.wait(timeout=1.0)

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=4_000,
        queue_maxsize=2,
        stream_factory=factory,
    )
    capture.start(slow_consumer)
    stream = created_streams[0]
    try:
        # Trigger first chunk in a single block so the worker blocks inside slow_consumer.
        stream.emit(np.full(WINDOW_SAMPLES, 0.2, dtype=np.float32))
        assert _wait_for(lambda: len(received) == 1)

        # While worker is blocked, overflow queue (maxsize=2) with 4 new blocks.
        for val in (0.3, 0.4, 0.5, 0.6):
            stream.emit(np.full(4_000, val, dtype=np.float32))
        assert capture.dropped_blocks >= 2

        # Unblock consumer; buffered overlap must be cleared so no mixed chunk is emitted
        # until a fresh 15,600 samples arrive after the gap.
        gate.set()
        time.sleep(0.1)
        before_fresh = len(received)

        # Emit fresh samples of constant 0.9 with explicit overflow flag on first block.
        stream.emit(np.full(8_000, 0.9, dtype=np.float32), overflow=True)
        stream.emit(np.full(8_000, 0.9, dtype=np.float32))

        assert _wait_for(lambda: len(received) > before_fresh)
        latest = received[-1]
        np.testing.assert_allclose(
            latest["samples"],
            np.full(WINDOW_SAMPLES, 0.9, dtype=np.float32),
        )
    finally:
        gate.set()
        capture.stop()


def test_module_level_start_and_stop_capture_facades() -> None:
    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    custom = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=WINDOW_SAMPLES,
        stream_factory=factory,
    )
    audio.set_capture(custom)
    try:
        received: list[AudioChunk] = []
        start_capture(received.append)
        assert audio.is_capturing()
        created_streams[0].emit(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        assert _wait_for(lambda: len(received) == 1)
        validate_audio_chunk(received[0])
        stop_capture()
        assert not audio.is_capturing()
        assert created_streams[0].closed
    finally:
        stop_capture()
        audio.set_capture(None)


def test_resolve_stream_config_falls_back_to_device_default_samplerate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_check_input_settings(*, samplerate: int, channels: int, **_: Any) -> None:
        if samplerate == SAMPLE_RATE_HZ:
            raise RuntimeError("16 kHz unsupported")
        if samplerate == 48_000 and channels == 1:
            return
        raise RuntimeError("Unsupported")

    monkeypatch.setattr(audio.sd, "check_input_settings", fake_check_input_settings)
    monkeypatch.setattr(
        audio.sd,
        "query_devices",
        lambda device, kind: {"default_samplerate": 48_000.0, "max_input_channels": 2},
    )

    sr, ch = audio._resolve_stream_config(None, None, 1)
    assert sr == 48_000
    assert ch == 1


def test_audio_capture_closes_stream_if_start_raises() -> None:
    created: list[FakeInputStream] = []

    class FailingStream(FakeInputStream):
        def start(self) -> None:
            raise RuntimeError("microphone busy")

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FailingStream(**kwargs)
        created.append(stream)
        return stream

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=factory,
    )
    with pytest.raises(RuntimeError, match="microphone busy"):
        capture.start(lambda chunk: None)

    assert not capture.is_running
    assert len(created) == 1
    assert created[0].closed


# ---------------------------------------------------------------------------
# Stateful streaming resampling & seam/sample-count accuracy tests
# ---------------------------------------------------------------------------


def test_streaming_resampler_matches_whole_signal_count_and_seams_44100_1024() -> None:
    orig_sr = 44_100
    block_frames = 1_024
    num_blocks = 100
    total_frames = block_frames * num_blocks

    t = np.arange(total_frames, dtype=np.float64) / orig_sr
    signal = (
        0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1_200.0 * t)
    ).astype(np.float32)

    whole = resample_to_target(signal, orig_sr=orig_sr, target_sr=SAMPLE_RATE_HZ)

    resampler = StreamingResampler(orig_sr=orig_sr, target_sr=SAMPLE_RATE_HZ)
    parts: list[np.ndarray] = []
    for idx in range(num_blocks):
        block = signal[idx * block_frames : (idx + 1) * block_frames]
        parts.append(resampler.process(block))
    parts.append(resampler.flush())
    streamed = np.concatenate(parts)

    assert streamed.dtype == np.float32
    assert streamed.size == whole.size
    np.testing.assert_allclose(streamed, whole, atol=1e-5)


def test_streaming_resampler_aligns_timestamp_across_zero_output_initial_blocks() -> None:
    orig_sr = 44_100
    block_frames = 128
    t0 = datetime(2026, 12, 10, 0, 0, 0, tzinfo=UTC)

    resampler = StreamingResampler(orig_sr=orig_sr, target_sr=SAMPLE_RATE_HZ)
    first_ts: datetime | None = None
    second_ts: datetime | None = None
    first_len = 0

    for idx in range(30):
        block = np.zeros(block_frames, dtype=np.float32)
        block_ts = t0 + timedelta(seconds=(idx * block_frames) / orig_sr)
        out, out_ts = resampler.process_with_timestamp(block, block_ts)
        if out.size > 0:
            if first_ts is None:
                first_ts = out_ts
                first_len = out.size
            elif second_ts is None:
                second_ts = out_ts
                break

    assert first_ts == t0
    assert second_ts == t0 + timedelta(seconds=first_len / SAMPLE_RATE_HZ)


def test_streaming_resampler_reset_clears_filter_state_and_timeline() -> None:
    orig_sr = 44_100
    t0 = datetime(2026, 12, 10, 0, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=5)

    resampler = StreamingResampler(orig_sr=orig_sr, target_sr=SAMPLE_RATE_HZ)
    tone = np.full(2_048, 0.8, dtype=np.float32)
    resampler.process_with_timestamp(tone, t0)
    assert resampler.emitted_samples > 0

    resampler.reset()
    assert resampler.emitted_samples == 0

    silence = np.zeros(4_410, dtype=np.float32)
    out, out_ts = resampler.process_with_timestamp(silence, t1)
    assert out_ts == t1
    assert out.size > 0
    np.testing.assert_array_equal(out, np.zeros(out.size, dtype=np.float32))


def test_audio_capture_44100_1024_blocks_matches_whole_signal_chunks() -> None:
    orig_sr = 44_100
    block_frames = 1_024
    num_blocks = 100
    total_frames = block_frames * num_blocks

    t = np.arange(total_frames, dtype=np.float64) / orig_sr
    signal = (0.6 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    whole = resample_to_target(signal, orig_sr=orig_sr, target_sr=SAMPLE_RATE_HZ)

    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    received: list[AudioChunk] = []
    capture = AudioCapture(
        input_sample_rate=orig_sr,
        channels=1,
        blocksize=block_frames,
        queue_maxsize=num_blocks + 8,
        stream_factory=factory,
    )
    capture.start(received.append)
    try:
        stream = created_streams[0]
        for idx in range(num_blocks):
            stream.emit(signal[idx * block_frames : (idx + 1) * block_frames])

        # 102,400 @ 44.1 kHz -> ~36,709 streamed samples before flush -> 3 full windows
        # (15600 + 2 * 7680 = 30960 <= 36709).
        assert _wait_for(lambda: len(received) >= 3), f"Got {len(received)} chunks"
        for idx, chunk in enumerate(received):
            validate_audio_chunk(chunk)
            start = idx * HOP_SAMPLES
            expected = whole[start : start + WINDOW_SAMPLES]
            np.testing.assert_allclose(chunk["samples"], expected, atol=1e-5)
            if idx > 0:
                gap = chunk["captured_at"] - received[idx - 1]["captured_at"]
                assert gap == timedelta(seconds=HOP_SAMPLES / SAMPLE_RATE_HZ)
    finally:
        capture.stop()


# ---------------------------------------------------------------------------
# Stopping state & restart race-condition tests
# ---------------------------------------------------------------------------


def test_audio_capture_rejects_start_while_stream_is_stopping() -> None:
    entered_stop = threading.Event()
    allow_stop = threading.Event()
    created_streams: list[FakeInputStream] = []

    class SlowStoppingStream(FakeInputStream):
        def stop(self) -> None:
            super().stop()
            entered_stop.set()
            allow_stop.wait(timeout=2.0)

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = SlowStoppingStream(**kwargs)
        created_streams.append(stream)
        return stream

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=factory,
    )
    capture.start(lambda chunk: None)
    assert capture.state == "running"
    assert len(created_streams) == 1

    stop_thread_1 = threading.Thread(target=capture.stop)
    stop_thread_1.start()
    assert entered_stop.wait(timeout=1.0)

    assert capture.state == "stopping"
    assert capture.is_stopping
    assert not capture.is_running

    # Restarting before old stream finishes stopping/closing must be rejected.
    with pytest.raises(RuntimeError, match="stopping"):
        capture.start(lambda chunk: None)
    assert len(created_streams) == 1

    # A concurrent stop() must wait without double-stopping or double-closing.
    stop_thread_2 = threading.Thread(target=capture.stop)
    stop_thread_2.start()

    allow_stop.set()
    stop_thread_1.join(timeout=2.0)
    stop_thread_2.join(timeout=2.0)
    assert not stop_thread_1.is_alive()
    assert not stop_thread_2.is_alive()

    assert capture.state == "stopped"
    assert not capture.is_stopping
    assert created_streams[0].stop_calls == 1
    assert created_streams[0].close_calls == 1

    # Once cleanup finishes, start() succeeds with a fresh stream.
    capture.start(lambda chunk: None)
    assert capture.state == "running"
    assert len(created_streams) == 2
    capture.stop()
    assert created_streams[1].closed


def test_audio_capture_retains_stopping_state_after_worker_join_timeout() -> None:
    entered_callback = threading.Event()
    release_callback = threading.Event()
    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    def blocking_consumer(chunk: AudioChunk) -> None:
        del chunk
        entered_callback.set()
        release_callback.wait(timeout=2.0)

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=WINDOW_SAMPLES,
        stop_timeout=0.05,
        stream_factory=factory,
    )
    capture.start(blocking_consumer)
    try:
        created_streams[0].emit(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        assert entered_callback.wait(timeout=1.0)

        # Worker stays blocked past stop_timeout -> stop() returns while keeping stopping state.
        capture.stop()
        assert created_streams[0].stopped and created_streams[0].closed
        assert capture.state == "stopping"
        assert capture.is_stopping
        assert not capture.is_running

        with pytest.raises(RuntimeError, match="stopping"):
            capture.start(lambda chunk: None)
        assert len(created_streams) == 1

        # Once the slow worker exits, capture returns to stopped and accepts restart.
        release_callback.set()
        assert _wait_for(lambda: capture.state == "stopped", timeout=1.0)

        capture.start(lambda chunk: None)
        assert capture.state == "running"
        assert len(created_streams) == 2
    finally:
        release_callback.set()
        capture.stop()


def test_audio_capture_cleans_up_stream_if_worker_start_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created.append(stream)
        return stream

    original_thread_start = threading.Thread.start
    attempts = {"count": 0}

    def fail_once(self: threading.Thread) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("cannot start worker thread")
        original_thread_start(self)

    monkeypatch.setattr(threading.Thread, "start", fail_once)

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=WINDOW_SAMPLES,
        stream_factory=factory,
    )

    with pytest.raises(RuntimeError, match="cannot start worker thread"):
        capture.start(lambda chunk: None)

    assert capture.state == "stopped"
    assert not capture.is_running
    assert capture.input_sample_rate is None
    assert capture.channels is None
    assert capture.blocksize is None
    assert len(created) == 1
    assert created[0].started
    assert created[0].stopped
    assert created[0].closed
    assert created[0].stop_calls == 1
    assert created[0].close_calls == 1

    # Subsequent start must succeed cleanly with a fresh stream and worker.
    received: list[AudioChunk] = []
    capture.start(received.append)
    try:
        assert capture.state == "running"
        assert len(created) == 2
        created[1].emit(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        assert _wait_for(lambda: len(received) == 1)
        validate_audio_chunk(received[0])
    finally:
        capture.stop()
    assert created[1].closed


def test_set_capture_rejects_replacement_unless_stopped() -> None:
    entered_callback = threading.Event()
    release_callback = threading.Event()
    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    def blocking_consumer(chunk: AudioChunk) -> None:
        del chunk
        entered_callback.set()
        release_callback.wait(timeout=2.0)

    primary = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=WINDOW_SAMPLES,
        stop_timeout=0.05,
        stream_factory=factory,
    )
    other = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=WINDOW_SAMPLES,
        stream_factory=factory,
    )

    audio.set_capture(primary)
    try:
        start_capture(blocking_consumer)
        assert audio.is_capturing()

        # Running default capture cannot be replaced.
        with pytest.raises(RuntimeError, match="running"):
            audio.set_capture(other)
        with pytest.raises(RuntimeError, match="running"):
            audio.set_capture(None)
        assert audio.is_capturing()

        # Stopping default capture (still winding down) cannot be replaced either.
        created_streams[0].emit(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        assert entered_callback.wait(timeout=1.0)
        stop_capture()
        assert primary.state == "stopping"
        with pytest.raises(RuntimeError, match="stopping"):
            audio.set_capture(other)

        # Wait until primary fully stops.
        release_callback.set()
        assert _wait_for(lambda: primary.state == "stopped", timeout=1.0)

        # Replacement capture itself must also be in 'stopped' state.
        other.start(lambda chunk: None)
        try:
            with pytest.raises(RuntimeError, match="stopped"):
                audio.set_capture(other)
        finally:
            other.stop()

        # Once both are stopped, replacement succeeds.
        assert audio.set_capture(other) is other
        assert audio.set_capture(None) is not other
    finally:
        release_callback.set()
        other.stop()
        primary.stop()
        _wait_for(lambda: primary.state == "stopped", timeout=1.0)
        stop_capture()
        audio.set_capture(None)


# ---------------------------------------------------------------------------
# Separate overflow vs drop counters, on_gap(), ReleaseResult, read mode,
# and device / Host API selection tests
# ---------------------------------------------------------------------------


def test_input_overflows_and_dropped_blocks_are_counted_separately() -> None:
    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    gate = threading.Event()
    received: list[AudioChunk] = []
    gap_events: list[str] = []

    def slow_consumer(chunk: AudioChunk) -> None:
        received.append(chunk)
        gap_events.append(f"chunk:{len(received)}")
        if len(received) == 1:
            gate.wait(timeout=1.5)

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=4_000,
        queue_maxsize=2,
        on_gap=lambda: gap_events.append("gap"),
        stream_factory=factory,
    )
    capture.start(slow_consumer)
    stream = created_streams[0]
    try:
        # 1) PortAudio input_overflow alone must NOT increment dropped_blocks.
        stream.emit(np.full(WINDOW_SAMPLES, 0.1, dtype=np.float32), overflow=True)
        assert _wait_for(lambda: len(received) == 1)
        assert capture.input_overflows == 1
        assert capture.dropped_blocks == 0
        assert gap_events == ["gap", "chunk:1"]

        # 2) While worker is blocked in slow_consumer, push 4 non-overflow blocks
        #    into maxsize=2 queue -> drops 2 blocks, input_overflows stays 1.
        for val in (0.2, 0.3, 0.4, 0.5):
            stream.emit(np.full(4_000, val, dtype=np.float32), overflow=False)
        assert capture.dropped_blocks == 2
        assert capture.input_overflows == 1

        gate.set()
        assert _wait_for(lambda: gap_events.count("gap") >= 2)
    finally:
        gate.set()
        release = capture.stop()

    assert isinstance(release, ReleaseResult)
    assert release.released is True
    assert release.stream_closed is True
    assert release.worker_stopped is True
    assert release.state == "stopped"
    assert release.dropped_blocks == 2
    assert release.input_overflows == 1
    assert release.error is None
    assert capture.dropped_blocks == 2
    assert capture.input_overflows == 1

    # Next session resets counters cleanly.
    capture.start(lambda _: None)
    try:
        assert capture.dropped_blocks == 0
        assert capture.input_overflows == 0
    finally:
        capture.stop()


def test_on_gap_ordering_and_exception_isolation() -> None:
    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    timeline: list[str] = []
    errors: list[Exception] = []
    gap_calls = {"count": 0}

    def on_gap() -> None:
        gap_calls["count"] += 1
        timeline.append(f"gap:{gap_calls['count']}")
        if gap_calls["count"] == 1:
            raise RuntimeError("on_gap boom")

    def on_chunk(chunk: AudioChunk) -> None:
        del chunk
        timeline.append(f"chunk:{len([x for x in timeline if x.startswith('chunk:')]) + 1}")

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=WINDOW_SAMPLES,
        on_gap=on_gap,
        on_error=errors.append,
        stream_factory=factory,
    )
    capture.start(on_chunk)
    stream = created_streams[0]
    try:
        stream.emit(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        assert _wait_for(lambda: "chunk:1" in timeline)

        # Overflow triggers on_gap (which raises, caught & reported) before chunk:2.
        stream.emit(np.zeros(WINDOW_SAMPLES, dtype=np.float32), overflow=True)
        assert _wait_for(lambda: "chunk:2" in timeline)
        assert timeline == ["chunk:1", "gap:1", "chunk:2"]
        assert any("on_gap boom" in str(e) for e in errors)

        # Non-finite block triggers preprocessing error AND on_gap reset.
        bad = np.zeros(4_000, dtype=np.float32)
        bad[0] = np.nan
        stream.emit(bad)
        assert _wait_for(lambda: "gap:2" in timeline)
        assert any("NaN" in str(e) for e in errors)
    finally:
        release = capture.stop()
    assert release.released is True


def test_stop_returns_release_failed_when_stream_close_raises() -> None:
    class UnclosableStream(FakeInputStream):
        def close(self) -> None:
            raise OSError("PortAudio close failed")

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kwargs: UnclosableStream(**kwargs),
    )
    capture.start(lambda _: None)
    assert capture.device_released is False

    result = capture.stop()
    assert result.released is False
    assert result.stream_closed is False
    assert result.worker_stopped is True
    assert result.state == "release_failed"
    assert isinstance(result.error, OSError)
    assert capture.state == "release_failed"
    assert capture.device_released is False
    assert capture.last_release_result == result

    # Repeated stop must keep reporting release_failed (never falsely report released=True).
    second = capture.stop()
    assert second.released is False
    assert second.state == "release_failed"

    # Restart must be rejected once release failed.
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        capture.start(lambda _: None)


def test_start_failure_distinguishes_clean_rollback_vs_failed_rollback() -> None:
    # Case 1: stream.start() fails, rollback stream.close() succeeds -> device_released=True
    class StartFailCleanClose(FakeInputStream):
        def start(self) -> None:
            raise RuntimeError("device busy")

    clean_cap = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kwargs: StartFailCleanClose(**kwargs),
    )
    with pytest.raises(RuntimeError, match="device busy"):
        clean_cap.start(lambda _: None)
    assert clean_cap.state == "stopped"
    assert clean_cap.device_released is True
    assert clean_cap.stop().released is True

    # Case 2: stream.start() fails AND rollback stream.close() fails -> AudioDeviceReleaseError
    class StartFailDirtyClose(FakeInputStream):
        def start(self) -> None:
            raise RuntimeError("device busy")

        def close(self) -> None:
            raise OSError("stuck handle")

    dirty_cap = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kwargs: StartFailDirtyClose(**kwargs),
    )
    with pytest.raises(AudioDeviceReleaseError) as exc_info:
        dirty_cap.start(lambda _: None)
    assert exc_info.value.release_result.released is False
    assert exc_info.value.release_result.state == "release_failed"
    assert dirty_cap.state == "release_failed"
    assert dirty_cap.device_released is False
    assert dirty_cap.stop().released is False


def test_read_capture_mode_streams_counts_overflows_and_releases_cleanly() -> None:
    class FakeReadStream:
        def __init__(
            self,
            *,
            samplerate: int,
            blocksize: int,
            device: Any = None,
            channels: int = 1,
            dtype: str = "float32",
            latency: Any = None,
        ) -> None:
            self.samplerate = samplerate
            self.blocksize = blocksize
            self.device = device
            self.channels = channels
            self.dtype = dtype
            self.latency = latency if isinstance(latency, float) else 0.25
            self.read_available = 0
            self.started = False
            self.stopped = False
            self.closed = False
            self.aborted = False
            self._queue: list[tuple[np.ndarray, bool]] = []
            self._cond = threading.Condition()
            self._reading = False
            self.closed_while_reading = False

        def push(self, samples: np.ndarray, *, overflow: bool = False) -> None:
            with self._cond:
                self._queue.append((samples, overflow))
                self._cond.notify_all()

        def start(self) -> None:
            self.started = True

        def read(self, frames: int) -> tuple[np.ndarray, bool]:
            del frames
            with self._cond:
                self._reading = True
                try:
                    while not self._queue and not self.aborted and not self.stopped:
                        self._cond.wait(timeout=0.05)
                    if not self._queue:
                        return np.empty((0, self.channels), dtype=np.float32), False
                    return self._queue.pop(0)
                finally:
                    self._reading = False

        def abort(self) -> None:
            with self._cond:
                self.aborted = True
                self._cond.notify_all()

        def stop(self) -> None:
            with self._cond:
                self.stopped = True
                self._cond.notify_all()

        def close(self) -> None:
            if self._reading:
                self.closed_while_reading = True
            self.closed = True

    created: list[FakeReadStream] = []

    def factory(**kwargs: Any) -> FakeReadStream:
        s = FakeReadStream(**kwargs)
        created.append(s)
        return s

    received: list[AudioChunk] = []
    gaps: list[int] = []
    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=8_000,
        latency=0.3,
        capture_mode="read",
        on_gap=lambda: gaps.append(1),
        stream_factory=factory,
    )
    capture.start(received.append)
    try:
        assert capture.active_capture_mode == "read"
        assert capture.active_latency == pytest.approx(0.3)
        stream = created[0]
        stream.push(np.full((8_000, 1), 0.25, dtype=np.float32), overflow=False)
        stream.push(np.full((8_000, 1), 0.25, dtype=np.float32), overflow=False)
        assert _wait_for(lambda: len(received) == 1)
        assert capture.input_overflows == 0
        assert len(gaps) == 0

        stream.push(np.full((WINDOW_SAMPLES, 1), 0.5, dtype=np.float32), overflow=True)
        assert _wait_for(lambda: len(received) == 2)
        assert capture.input_overflows == 1
        assert capture.dropped_blocks == 0
        assert len(gaps) == 1
    finally:
        release = capture.stop()

    assert release.released is True
    assert release.stream_closed is True
    assert release.worker_stopped is True
    assert release.input_overflows == 1
    assert release.dropped_blocks == 0
    assert created[0].closed is True
    assert created[0].closed_while_reading is False


def test_list_and_resolve_input_devices_with_hostapi_and_windows_wasapi_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_hostapis = [
        {"name": "MME", "default_input_device": 1},
        {"name": "Windows DirectSound", "default_input_device": 2},
        {"name": "Windows WASAPI", "default_input_device": 3},
    ]
    fake_devices = [
        {
            "name": "Speakers",
            "hostapi": 0,
            "max_input_channels": 0,
            "default_samplerate": 48_000.0,
            "default_low_input_latency": 0.0,
            "default_high_input_latency": 0.0,
        },
        {
            "name": "Microphone (EarPods)",
            "hostapi": 0,
            "max_input_channels": 2,
            "default_samplerate": 48_000.0,
            "default_low_input_latency": 0.09,
            "default_high_input_latency": 0.18,
        },
        {
            "name": "Microphone (EarPods)",
            "hostapi": 1,
            "max_input_channels": 2,
            "default_samplerate": 48_000.0,
            "default_low_input_latency": 0.12,
            "default_high_input_latency": 0.24,
        },
        {
            "name": "Microphone (EarPods)",
            "hostapi": 2,
            "max_input_channels": 2,
            "default_samplerate": 48_000.0,
            "default_low_input_latency": 0.003,
            "default_high_input_latency": 0.01,
        },
    ]

    monkeypatch.setattr(audio.sd, "query_hostapis", lambda: fake_hostapis)
    monkeypatch.setattr(audio.sd, "query_devices", lambda *args: fake_devices)
    monkeypatch.setattr(
        audio.sd,
        "default",
        type("_FakeDefault", (), {"device": (1, 0), "hostapi": 0})(),
    )

    all_inputs = list_input_devices()
    assert [d["index"] for d in all_inputs] == [1, 2, 3]
    assert all_inputs[0]["is_default"] is True
    assert all_inputs[2]["hostapi_name"] == "Windows WASAPI"

    wasapi_only = list_input_devices(hostapi="wasapi")
    assert [d["index"] for d in wasapi_only] == [3]

    # Name substring prefers WASAPI over DirectSound/MME.
    idx, info, auto_wasapi = resolve_input_device("EarPods")
    assert idx == 3
    assert info is not None and info["hostapi_name"] == "Windows WASAPI"
    assert auto_wasapi is False

    # Explicit hostapi overrides priority.
    idx_mme, info_mme, _ = resolve_input_device("EarPods", hostapi="MME")
    assert idx_mme == 1
    assert info_mme is not None and info_mme["hostapi_name"] == "MME"

    # Explicit int index with mismatched hostapi raises ValueError.
    with pytest.raises(ValueError, match="does not match"):
        resolve_input_device(1, hostapi="WASAPI")

    # On Windows, default device (MME) auto-upgrades to WASAPI equivalent.
    monkeypatch.setattr(audio.sys, "platform", "win32")
    idx_win, info_win, auto_win = resolve_input_device(None)
    assert idx_win == 3
    assert info_win is not None and info_win["hostapi_name"] == "Windows WASAPI"
    assert auto_win is True


def test_resolve_stream_config_prefers_native_sr_and_falls_back_to_stereo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_check(*, samplerate: int, channels: int, **_: Any) -> None:
        # Simulate Windows WASAPI shared-mode 48 kHz 2ch-only device.
        if samplerate == 48_000 and channels == 2:
            return
        if samplerate == 16_000 and channels == 1:
            return
        raise RuntimeError("unsupported")

    monkeypatch.setattr(audio.sd, "check_input_settings", fake_check)
    monkeypatch.setattr(
        audio.sd,
        "query_devices",
        lambda device, kind: {"default_samplerate": 48_000.0, "max_input_channels": 2},
    )

    sr, ch = audio._resolve_stream_config(None, None, 1)
    assert sr == 48_000
    assert ch == 2


def test_module_level_facades_expose_overflows_and_release_result() -> None:
    created_streams: list[FakeInputStream] = []

    def factory(**kwargs: Any) -> FakeInputStream:
        stream = FakeInputStream(**kwargs)
        created_streams.append(stream)
        return stream

    custom = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=WINDOW_SAMPLES,
        stream_factory=factory,
    )
    audio.set_capture(custom)
    try:
        gaps: list[int] = []
        received: list[AudioChunk] = []
        start_capture(received.append, on_gap=lambda: gaps.append(1))
        created_streams[0].emit(np.zeros(WINDOW_SAMPLES, dtype=np.float32), overflow=True)
        assert _wait_for(lambda: len(received) == 1)
        assert get_input_overflows() == 1
        assert get_dropped_blocks() == 0
        assert len(gaps) == 1
        release = stop_capture()
        assert release.released is True
        assert release.input_overflows == 1
        assert release.dropped_blocks == 0
    finally:
        stop_capture()
        audio.set_capture(None)


def test_read_mode_aborts_blocked_reader_and_skips_close_on_hung_reader() -> None:
    # 1) Reader blocked in read() unblocks when abort() is called -> clean release.
    class AbortableBlockedReadStream:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.aborted = False
            self.closed = False
            self._unblock = threading.Event()

        def start(self) -> None:
            pass

        def read(self, frames: int) -> tuple[np.ndarray, bool]:
            del frames
            self._unblock.wait(timeout=2.0)
            return np.empty((0, 1), dtype=np.float32), False

        def abort(self) -> None:
            self.aborted = True
            self._unblock.set()

        def stop(self) -> None:
            self._unblock.set()

        def close(self) -> None:
            self.closed = True

    created_abortable: list[AbortableBlockedReadStream] = []
    cap1 = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stop_timeout=0.5,
        capture_mode="read",
        stream_factory=lambda **kw: (created_abortable.append(AbortableBlockedReadStream(**kw)) or created_abortable[-1]),
    )
    cap1.start(lambda _: None)
    time.sleep(0.05)
    res1 = cap1.stop()
    assert res1.released is True
    assert created_abortable[0].aborted is True
    assert created_abortable[0].closed is True

    # 2) Reader completely hung even after abort() -> skips stream.close() safely and reports released=False.
    release_hung = threading.Event()

    class HungReadStream:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.closed = False

        def start(self) -> None:
            pass

        def read(self, frames: int) -> tuple[np.ndarray, bool]:
            del frames
            release_hung.wait(timeout=2.0)
            return np.empty((0, 1), dtype=np.float32), False

        def abort(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    created_hung: list[HungReadStream] = []
    cap2 = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stop_timeout=0.06,
        capture_mode="read",
        stream_factory=lambda **kw: (created_hung.append(HungReadStream(**kw)) or created_hung[-1]),
    )
    cap2.start(lambda _: None)
    time.sleep(0.02)
    try:
        res2 = cap2.stop()
        assert res2.released is False
        assert res2.stream_closed is False
        assert res2.worker_stopped is False
        assert isinstance(res2.error, TimeoutError)
        assert created_hung[0].closed is False
    finally:
        release_hung.set()
        assert _wait_for(lambda: cap2.state == "release_failed", timeout=1.0)
        assert cap2.device_released is False


def test_env_overrides_configure_device_hostapi_mode_and_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(audio.ENV_AUDIO_DEVICE, "3")
    monkeypatch.setenv(audio.ENV_AUDIO_HOSTAPI, "WASAPI")
    monkeypatch.setenv(audio.ENV_AUDIO_MODE, "callback")
    monkeypatch.setenv(audio.ENV_AUDIO_LATENCY, "0.35")
    monkeypatch.setenv(audio.ENV_AUDIO_SAMPLERATE, "48000")

    cap = AudioCapture()
    assert cap._device == 3
    assert cap._hostapi == "WASAPI"
    assert cap._requested_capture_mode == "callback"
    assert cap._requested_latency == pytest.approx(0.35)
    assert cap._requested_sample_rate == 48_000


# ---------------------------------------------------------------------------
# Strict PortAudio release, post-start rollback, bounded stop timeout,
# Host API auto mode selection, and diagnostic CLI tests
# ---------------------------------------------------------------------------


def test_stop_passes_ignore_errors_false_and_enters_release_failed_on_close_error() -> None:
    class SoundDeviceLikeStream(FakeInputStream):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.stop_ignore_errors_args: list[bool] = []
            self.close_ignore_errors_args: list[bool] = []

        def stop(self, ignore_errors: bool = True) -> None:
            self.stop_ignore_errors_args.append(ignore_errors)
            super().stop()

        def close(self, ignore_errors: bool = True) -> None:
            self.close_ignore_errors_args.append(ignore_errors)
            if not ignore_errors:
                raise OSError("Pa_CloseStream failed")
            super().close()

    created: list[SoundDeviceLikeStream] = []

    def factory(**kwargs: Any) -> SoundDeviceLikeStream:
        s = SoundDeviceLikeStream(**kwargs)
        created.append(s)
        return s

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=factory,
    )
    capture.start(lambda _: None)

    result = capture.stop()
    assert created[0].stop_ignore_errors_args == [False]
    assert created[0].close_ignore_errors_args == [False]
    assert result.released is False
    assert result.stream_closed is False
    assert result.worker_stopped is True
    assert result.state == "release_failed"
    assert isinstance(result.error, OSError)
    assert capture.state == "release_failed"
    assert capture.device_released is False

    # Repeated stop must keep reporting release_failed, and restart must stay blocked.
    again = capture.stop()
    assert again.released is False
    assert again.state == "release_failed"
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        capture.start(lambda _: None)


def test_start_rolls_back_started_stream_when_post_start_latency_read_fails() -> None:
    # Case 1: latency property raises after start(), rollback stop+close succeeds.
    class LatencyErrorCleanRollbackStream(FakeInputStream):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.stop_ignore_errors_args: list[bool] = []
            self.close_ignore_errors_args: list[bool] = []

        @property
        def latency(self) -> float:
            raise RuntimeError("Pa_GetStreamInfo failed")

        def stop(self, ignore_errors: bool = True) -> None:
            self.stop_ignore_errors_args.append(ignore_errors)
            super().stop()

        def close(self, ignore_errors: bool = True) -> None:
            self.close_ignore_errors_args.append(ignore_errors)
            super().close()

    created_clean: list[LatencyErrorCleanRollbackStream] = []
    cap_clean = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kw: (
            created_clean.append(LatencyErrorCleanRollbackStream(**kw))
            or created_clean[-1]
        ),
    )
    with pytest.raises(RuntimeError, match="Pa_GetStreamInfo failed"):
        cap_clean.start(lambda _: None)

    assert len(created_clean) == 1
    assert created_clean[0].started is True
    assert created_clean[0].stopped is True
    assert created_clean[0].closed is True
    assert created_clean[0].stop_ignore_errors_args == [False]
    assert created_clean[0].close_ignore_errors_args == [False]
    assert cap_clean.state == "stopped"
    assert cap_clean.device_released is True

    # Case 2: latency property raises AND rollback close(ignore_errors=False) fails -> release_failed.
    class LatencyErrorDirtyRollbackStream(LatencyErrorCleanRollbackStream):
        def close(self, ignore_errors: bool = True) -> None:
            self.close_ignore_errors_args.append(ignore_errors)
            if not ignore_errors:
                raise OSError("Pa_CloseStream rollback failed")
            super().close()

    cap_dirty = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kw: LatencyErrorDirtyRollbackStream(**kw),
    )
    with pytest.raises(AudioDeviceReleaseError) as exc_info:
        cap_dirty.start(lambda _: None)

    assert exc_info.value.release_result.released is False
    assert exc_info.value.release_result.state == "release_failed"
    assert cap_dirty.state == "release_failed"
    assert cap_dirty.device_released is False
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        cap_dirty.start(lambda _: None)


def test_stop_timeout_bounds_hanging_abort_and_retains_device_ownership() -> None:
    entered_abort = threading.Event()
    allow_abort = threading.Event()
    unblock_read = threading.Event()

    class HangingAbortReadStream:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.abort_calls = 0
            self.abort_ignore_errors_args: list[bool] = []
            self.stop_calls = 0
            self.close_calls = 0
            self.closed = False

        def start(self) -> None:
            pass

        def read(self, frames: int) -> tuple[np.ndarray, bool]:
            del frames
            unblock_read.wait(timeout=3.0)
            return np.empty((0, 1), dtype=np.float32), False

        def abort(self, ignore_errors: bool = True) -> None:
            self.abort_calls += 1
            self.abort_ignore_errors_args.append(ignore_errors)
            entered_abort.set()
            allow_abort.wait(timeout=3.0)
            unblock_read.set()

        def stop(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.stop_calls += 1
            unblock_read.set()

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.close_calls += 1
            self.closed = True

    created: list[HangingAbortReadStream] = []

    def factory(**kwargs: Any) -> HangingAbortReadStream:
        s = HangingAbortReadStream(**kwargs)
        created.append(s)
        return s

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stop_timeout=0.08,
        capture_mode="read",
        stream_factory=factory,
    )
    capture.start(lambda _: None)
    time.sleep(0.02)
    try:
        t0 = time.monotonic()
        res1 = capture.stop()
        elapsed = time.monotonic() - t0

        assert entered_abort.is_set()
        assert elapsed < 0.5, f"stop() blocked past stop_timeout ({elapsed:.3f}s)"
        assert res1.released is False
        assert res1.stream_closed is False
        assert res1.state == "stopping"
        assert isinstance(res1.error, TimeoutError)
        assert capture.state == "stopping"
        assert capture.device_released is False
        assert created[0].abort_calls == 1
        assert created[0].abort_ignore_errors_args == [False]
        assert created[0].closed is False

        # Device ownership must be retained while abort() is still blocked.
        with pytest.raises(RuntimeError, match="stopping"):
            capture.start(lambda _: None)

        # A second stop() must also stay bounded and must NOT double-abort.
        t1 = time.monotonic()
        res2 = capture.stop()
        assert (time.monotonic() - t1) < 0.5
        assert res2.released is False
        assert res2.state == "stopping"
        assert created[0].abort_calls == 1

        # Once native abort() unblocks, cleanup finishes and stream closes cleanly.
        allow_abort.set()
        assert _wait_for(lambda: capture.state == "stopped", timeout=1.5)
        assert capture.device_released is True
        assert created[0].closed is True
        assert created[0].close_calls == 1
        # Because abort() succeeded, redundant stop() was skipped before close().
        assert created[0].stop_calls == 0
    finally:
        allow_abort.set()
        unblock_read.set()
        capture.stop()


def test_stop_timeout_hanging_abort_error_reconciles_to_release_failed() -> None:
    allow_abort = threading.Event()
    unblock_read = threading.Event()

    class FailingHangingAbortStream:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.closed = False

        def start(self) -> None:
            pass

        def read(self, frames: int) -> tuple[np.ndarray, bool]:
            del frames
            unblock_read.wait(timeout=3.0)
            return np.empty((0, 1), dtype=np.float32), False

        def abort(self, ignore_errors: bool = True) -> None:
            allow_abort.wait(timeout=3.0)
            unblock_read.set()
            if not ignore_errors:
                raise OSError("Pa_AbortStream failed")

        def close(self, ignore_errors: bool = True) -> None:
            if not ignore_errors:
                raise OSError("Pa_CloseStream failed")
            self.closed = True

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stop_timeout=0.06,
        capture_mode="read",
        stream_factory=lambda **kw: FailingHangingAbortStream(**kw),
    )
    capture.start(lambda _: None)
    time.sleep(0.02)
    try:
        res = capture.stop()
        assert res.released is False
        assert res.state == "stopping"
        assert isinstance(res.error, TimeoutError)

        allow_abort.set()
        assert _wait_for(lambda: capture.state == "release_failed", timeout=1.5)
        assert capture.device_released is False
        assert capture.last_release_result is not None
        assert isinstance(capture.last_release_result.error, OSError)
        with pytest.raises(RuntimeError, match="failed to confirm release"):
            capture.start(lambda _: None)
    finally:
        allow_abort.set()
        unblock_read.set()


@pytest.mark.parametrize(
    ("hostapi", "expected_mode"),
    [
        ("WASAPI", "read"),
        ("MME", "read"),
        ("DirectSound", "callback"),
        ("WDM-KS", "callback"),
    ],
)
def test_auto_capture_mode_adapts_to_hostapi(
    monkeypatch: pytest.MonkeyPatch,
    hostapi: str,
    expected_mode: str,
) -> None:
    fake_hostapis = [
        {"name": "MME", "default_input_device": 0},
        {"name": "Windows DirectSound", "default_input_device": 1},
        {"name": "Windows WASAPI", "default_input_device": 2},
        {"name": "Windows WDM-KS", "default_input_device": 3},
    ]
    fake_devices = [
        {
            "name": "Built-in Mic",
            "hostapi": idx,
            "max_input_channels": 1,
            "default_samplerate": 48_000.0,
            "default_low_input_latency": 0.01,
            "default_high_input_latency": 0.1,
        }
        for idx in range(4)
    ]

    recorded_kwargs: list[dict[str, Any]] = []

    class DummySDStream:
        def __init__(self, **kwargs: Any) -> None:
            recorded_kwargs.append(dict(kwargs))
            self.latency = 0.25
            self._stop = threading.Event()

        def start(self) -> None:
            pass

        def read(self, frames: int) -> tuple[np.ndarray, bool]:
            del frames
            self._stop.wait(timeout=0.05)
            return np.empty((0, 1), dtype=np.float32), False

        def abort(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self._stop.set()

        def stop(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self._stop.set()

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self._stop.set()

    def fake_query_devices(device: Any = None, kind: Any = None) -> Any:
        del kind
        if device is None:
            return fake_devices
        return fake_devices[int(device)]

    monkeypatch.setattr(audio.sd, "query_hostapis", lambda: fake_hostapis)
    monkeypatch.setattr(audio.sd, "query_devices", fake_query_devices)
    monkeypatch.setattr(audio.sd, "check_input_settings", lambda **_: None)
    monkeypatch.setattr(audio.sd, "InputStream", DummySDStream)
    monkeypatch.setattr(
        audio.sd,
        "default",
        type("_FakeDefault", (), {"device": (0, 0), "hostapi": 0})(),
    )

    cap = AudioCapture(hostapi=hostapi, capture_mode="auto")
    cap.start(lambda _: None)
    try:
        assert cap.active_capture_mode == expected_mode
        assert len(recorded_kwargs) == 1
        if expected_mode == "callback":
            assert "callback" in recorded_kwargs[0]
        else:
            assert "callback" not in recorded_kwargs[0]
    finally:
        res = cap.stop()
    assert res.released is True


def test_windows_wasapi_fallback_to_directsound_switches_auto_mode_to_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_hostapis = [
        {"name": "Windows DirectSound", "default_input_device": 0},
        {"name": "Windows WASAPI", "default_input_device": 1},
    ]
    fake_devices = [
        {
            "name": "Built-in Mic",
            "hostapi": 0,
            "max_input_channels": 1,
            "default_samplerate": 48_000.0,
            "default_low_input_latency": 0.05,
            "default_high_input_latency": 0.12,
        },
        {
            "name": "Built-in Mic",
            "hostapi": 1,
            "max_input_channels": 1,
            "default_samplerate": 48_000.0,
            "default_low_input_latency": 0.003,
            "default_high_input_latency": 0.01,
        },
    ]
    attempts: list[dict[str, Any]] = []

    class FallbackSDStream:
        def __init__(self, **kwargs: Any) -> None:
            attempts.append(dict(kwargs))
            self._device = kwargs["device"]
            self.latency = 0.25

        def start(self) -> None:
            if self._device == 1:
                raise RuntimeError("WASAPI start failed")

        def stop(self, ignore_errors: bool = True) -> None:
            del ignore_errors

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors

    def fake_query_devices(device: Any = None, kind: Any = None) -> Any:
        del kind
        if device is None:
            return fake_devices
        return fake_devices[int(device)]

    monkeypatch.setattr(audio.sys, "platform", "win32")
    monkeypatch.setattr(audio.sd, "query_hostapis", lambda: fake_hostapis)
    monkeypatch.setattr(audio.sd, "query_devices", fake_query_devices)
    monkeypatch.setattr(audio.sd, "check_input_settings", lambda **_: None)
    monkeypatch.setattr(audio.sd, "InputStream", FallbackSDStream)
    monkeypatch.setattr(
        audio.sd,
        "default",
        type("_FakeDefault", (), {"device": (0, 0), "hostapi": 0})(),
    )

    cap = AudioCapture(capture_mode="auto")
    cap.start(lambda _: None)
    try:
        assert len(attempts) == 2
        # Attempt 1: WASAPI -> read mode (no callback).
        assert attempts[0]["device"] == 1
        assert "callback" not in attempts[0]
        # Attempt 2: DirectSound fallback -> switched to callback mode.
        assert attempts[1]["device"] == 0
        assert "callback" in attempts[1]
        assert cap.active_capture_mode == "callback"
        assert cap.active_hostapi_name == "Windows DirectSound"
    finally:
        assert cap.stop().released is True


def test_cli_list_devices_handles_cp950_stdout_without_unicode_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        audio,
        "list_input_devices",
        lambda hostapi=None: [
            {
                "index": 1,
                "name": "麥克風陣列 (Intel® Smart Sound™ — USB)",
                "hostapi": 2,
                "hostapi_name": "Windows WASAPI",
                "max_input_channels": 2,
                "default_samplerate": 48_000.0,
                "default_low_input_latency": 0.003,
                "default_high_input_latency": 0.01,
                "is_default": True,
            }
        ],
    )

    raw_buf = io.BytesIO()
    cp950_stdout = io.TextIOWrapper(raw_buf, encoding="cp950", errors="strict")
    monkeypatch.setattr(audio.sys, "stdout", cp950_stdout)

    exit_code = audio._cli_main(["--list-devices"])
    cp950_stdout.flush()
    output = raw_buf.getvalue().decode("cp950")

    assert exit_code == 0
    assert "麥克風陣列" in output
    assert "Windows WASAPI" in output
    assert "[default]" in output


def test_cli_diagnose_exit_code_reflects_whether_any_trial_succeeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_row = {
        "hostapi": "Windows WASAPI",
        "device": "麥克風 (Intel®)",
        "mode": "read",
        "requested_sr": "native",
        "actual_sr": None,
        "channels": None,
        "latency_s": None,
        "chunks": 0,
        "gaps": 0,
        "input_overflows": 0,
        "dropped_blocks": 0,
        "released": True,
        "error": "failed on Intel® device",
    }

    raw_buf = io.BytesIO()
    cp950_stdout = io.TextIOWrapper(raw_buf, encoding="cp950", errors="strict")
    monkeypatch.setattr(audio.sys, "stdout", cp950_stdout)

    # 1) All trials failed (error present or released=False) -> exit code 1.
    monkeypatch.setattr(
        audio,
        "diagnose_audio_inputs",
        lambda **_: [
            dict(base_row),
            {**base_row, "mode": "callback", "error": None, "released": False},
        ],
    )
    assert audio._cli_main(["--diagnose", "--duration", "0.1"]) == 1

    # 2) No trials -> exit code 1.
    monkeypatch.setattr(audio, "diagnose_audio_inputs", lambda **_: [])
    assert audio._cli_main(["--diagnose", "--duration", "0.1"]) == 1

    # 3) At least one trial succeeded -> exit code 0.
    monkeypatch.setattr(
        audio,
        "diagnose_audio_inputs",
        lambda **_: [
            dict(base_row),
            {
                **base_row,
                "mode": "callback",
                "actual_sr": 48_000,
                "channels": 1,
                "latency_s": 0.25,
                "chunks": 3,
                "released": True,
                "error": None,
            },
        ],
    )
    assert audio._cli_main(["--diagnose", "--duration", "0.1"]) == 0
    cp950_stdout.flush()
    assert "Windows WASAPI" in raw_buf.getvalue().decode("cp950")


def test_release_stream_sync_exception_before_close_marks_unreleased() -> None:
    close_calls = 0

    class BoomBeforeCloseStream(FakeInputStream):
        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            super().close()

    class FailingJoinReader(threading.Thread):
        def __init__(self) -> None:
            super().__init__(daemon=True)
            self._alive = True

        def is_alive(self) -> bool:
            return self._alive

        def join(self, timeout: float | None = None) -> None:
            del timeout
            self._alive = False
            raise RuntimeError("unexpected reader join failure")

    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kw: BoomBeforeCloseStream(**kw),
    )
    capture.start(lambda _: None)
    # Inject a reader whose join() raises before stream.close() is reached.
    with capture._lock:
        capture._reader = FailingJoinReader()

    res = capture.stop()
    assert close_calls == 0
    assert res.released is False
    assert res.stream_closed is False
    assert res.state == "release_failed"
    assert isinstance(res.error, RuntimeError)
    assert "unexpected reader join failure" in str(res.error)
    assert capture.state == "release_failed"
    assert capture.device_released is False
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        capture.start(lambda _: None)


def test_close_stream_strict_distinguishes_stopped_stream_from_close_failure() -> None:
    # 1) stop() raises PortAudioError(-9983 / Stream is stopped), close() succeeds -> restartable.
    class AlreadyStoppedErrorStream(FakeInputStream):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.stop_calls = 0
            self.close_calls = 0

        def stop(self, ignore_errors: bool = True) -> None:
            self.stop_calls += 1
            if not ignore_errors:
                raise audio.sd.PortAudioError(
                    "Error stopping stream: Stream is stopped",
                    -9983,
                )

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.close_calls += 1
            self.closed = True

    created_1: list[AlreadyStoppedErrorStream] = []
    cap1 = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kw: (
            created_1.append(AlreadyStoppedErrorStream(**kw)) or created_1[-1]
        ),
    )
    cap1.start(lambda _: None)
    res1 = cap1.stop()
    assert created_1[0].stop_calls == 1
    assert created_1[0].close_calls == 1
    assert res1.released is True
    assert res1.stream_closed is True
    assert res1.state == "stopped"
    assert res1.error is None
    assert cap1.device_released is True
    # Must allow restarting cleanly after confirmed close.
    cap1.start(lambda _: None)
    assert cap1.stop().released is True

    # 2) stream.stopped is already True before stop(), close() succeeds -> skips stop() and restarts.
    class PreStoppedStream(FakeInputStream):
        def start(self) -> None:
            super().start()
            self.stopped = True

        def stop(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            raise AssertionError("stop() should be skipped when stream.stopped is True")

    cap2 = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kw: PreStoppedStream(**kw),
    )
    cap2.start(lambda _: None)
    res2 = cap2.stop()
    assert res2.released is True
    assert res2.state == "stopped"
    cap2.start(lambda _: None)
    assert cap2.stop().released is True

    # 3) stop() raises a non-stopped error, but close(ignore_errors=False) succeeds -> restartable.
    class StopFailsCloseSucceedsStream(FakeInputStream):
        def stop(self, ignore_errors: bool = True) -> None:
            if not ignore_errors:
                raise OSError("device disconnected during stop")

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.closed = True

    cap3 = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kw: StopFailsCloseSucceedsStream(**kw),
    )
    cap3.start(lambda _: None)
    res3 = cap3.stop()
    assert res3.released is True
    assert res3.stream_closed is True
    assert res3.state == "stopped"
    assert res3.error is None
    cap3.start(lambda _: None)
    assert cap3.stop().released is True

    # 4) stop() raises Stream is stopped AND close(ignore_errors=False) fails -> release_failed with close error.
    class StoppedThenCloseFailsStream(FakeInputStream):
        def stop(self, ignore_errors: bool = True) -> None:
            if not ignore_errors:
                raise audio.sd.PortAudioError(
                    "Error stopping stream: Stream is stopped",
                    -9983,
                )

        def close(self, ignore_errors: bool = True) -> None:
            if not ignore_errors:
                raise OSError("Pa_CloseStream actual failure")

    cap4 = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stream_factory=lambda **kw: StoppedThenCloseFailsStream(**kw),
    )
    cap4.start(lambda _: None)
    res4 = cap4.stop()
    assert res4.released is False
    assert res4.stream_closed is False
    assert res4.state == "release_failed"
    assert isinstance(res4.error, OSError)
    assert "Pa_CloseStream actual failure" in str(res4.error)
    assert cap4.device_released is False
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        cap4.start(lambda _: None)


def test_spawn_stream_release_failure_does_not_block_sync_and_retains_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SlowSyncCleanupStream(FakeInputStream):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.sync_cleanup_called = False

        def abort(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

        def stop(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

    created: list[SlowSyncCleanupStream] = []
    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stop_timeout=0.08,
        stream_factory=lambda **kw: (
            created.append(SlowSyncCleanupStream(**kw)) or created[-1]
        ),
    )
    capture.start(lambda _: None)

    original_start = threading.Thread.start

    def fail_release_thread_start(self: threading.Thread) -> None:
        if self.name == "soundguard-audio-release":
            raise RuntimeError("can't start release thread")
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", fail_release_thread_start)

    t0 = time.monotonic()
    res = capture.stop()
    elapsed = time.monotonic() - t0

    assert elapsed < 0.5, f"stop() fell back to blocking sync cleanup ({elapsed:.3f}s)"
    assert created[0].sync_cleanup_called is False
    assert res.released is False
    assert res.stream_closed is False
    assert res.worker_stopped is True
    assert res.state == "release_failed"
    assert isinstance(res.error, RuntimeError)
    assert "can't start release thread" in str(res.error)
    assert capture.state == "release_failed"
    assert capture.device_released is False
    assert capture._stream is created[0]

    # Device ownership must be retained: repeated stop stays unreleased and restart is blocked.
    again = capture.stop()
    assert again.released is False
    assert again.stream_closed is False
    assert again.state == "release_failed"
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        capture.start(lambda _: None)


def test_start_rollback_release_thread_spawn_failure_does_not_block_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SlowRollbackStream(FakeInputStream):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.sync_cleanup_called = False

        def stop(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

    created: list[SlowRollbackStream] = []
    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stop_timeout=0.08,
        stream_factory=lambda **kw: (
            created.append(SlowRollbackStream(**kw)) or created[-1]
        ),
    )

    original_start = threading.Thread.start

    def fail_worker_and_release_start(self: threading.Thread) -> None:
        if self.name in ("soundguard-audio-worker", "soundguard-audio-release"):
            raise RuntimeError(f"cannot start {self.name}")
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", fail_worker_and_release_start)

    t0 = time.monotonic()
    with pytest.raises(AudioDeviceReleaseError) as exc_info:
        capture.start(lambda _: None)
    elapsed = time.monotonic() - t0

    assert elapsed < 0.5, f"start() rollback blocked synchronously ({elapsed:.3f}s)"
    assert created[0].sync_cleanup_called is False
    assert exc_info.value.release_result.released is False
    assert exc_info.value.release_result.stream_closed is False
    assert exc_info.value.release_result.state == "release_failed"
    assert capture.state == "release_failed"
    assert capture.device_released is False
    assert capture._stream is created[0]
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        capture.start(lambda _: None)


def test_release_thread_construction_failure_on_stop_retains_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SlowCleanupStream(FakeInputStream):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.sync_cleanup_called = False

        def abort(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

        def stop(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

    created: list[SlowCleanupStream] = []
    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stop_timeout=0.08,
        stream_factory=lambda **kw: (
            created.append(SlowCleanupStream(**kw)) or created[-1]
        ),
    )
    capture.start(lambda _: None)

    original_thread = threading.Thread

    def fail_release_thread_init(*args: Any, **kwargs: Any) -> threading.Thread:
        if kwargs.get("name") == "soundguard-audio-release":
            raise RuntimeError("cannot construct release thread")
        return original_thread(*args, **kwargs)

    monkeypatch.setattr(audio.threading, "Thread", fail_release_thread_init)

    t0 = time.monotonic()
    res = capture.stop()
    elapsed = time.monotonic() - t0

    assert elapsed < 0.5, f"stop() blocked past stop_timeout ({elapsed:.3f}s)"
    assert created[0].sync_cleanup_called is False
    assert res.released is False
    assert res.stream_closed is False
    assert res.worker_stopped is True
    assert res.state == "release_failed"
    assert isinstance(res.error, RuntimeError)
    assert "cannot construct release thread" in str(res.error)
    assert capture.state == "release_failed"
    assert capture.device_released is False
    assert capture._stream is created[0]

    again = capture.stop()
    assert again.released is False
    assert again.stream_closed is False
    assert again.state == "release_failed"
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        capture.start(lambda _: None)


def test_release_thread_construction_failure_on_start_rollback_retains_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SlowRollbackStream(FakeInputStream):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.sync_cleanup_called = False

        def stop(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

        def close(self, ignore_errors: bool = True) -> None:
            del ignore_errors
            self.sync_cleanup_called = True
            time.sleep(1.5)

    created: list[SlowRollbackStream] = []
    capture = AudioCapture(
        input_sample_rate=SAMPLE_RATE_HZ,
        channels=1,
        blocksize=1_600,
        stop_timeout=0.08,
        stream_factory=lambda **kw: (
            created.append(SlowRollbackStream(**kw)) or created[-1]
        ),
    )

    original_thread = threading.Thread

    def fail_worker_and_release_thread_init(*args: Any, **kwargs: Any) -> threading.Thread:
        name = kwargs.get("name")
        if name == "soundguard-audio-worker":
            raise RuntimeError("cannot construct worker thread")
        if name == "soundguard-audio-release":
            raise RuntimeError("cannot construct rollback release thread")
        return original_thread(*args, **kwargs)

    monkeypatch.setattr(audio.threading, "Thread", fail_worker_and_release_thread_init)

    t0 = time.monotonic()
    with pytest.raises(AudioDeviceReleaseError) as exc_info:
        capture.start(lambda _: None)
    elapsed = time.monotonic() - t0

    assert elapsed < 0.5, f"start() rollback blocked synchronously ({elapsed:.3f}s)"
    assert created[0].sync_cleanup_called is False
    assert exc_info.value.release_result.released is False
    assert exc_info.value.release_result.stream_closed is False
    assert exc_info.value.release_result.state == "release_failed"
    assert isinstance(exc_info.value.release_result.error, RuntimeError)
    assert "cannot construct rollback release thread" in str(
        exc_info.value.release_result.error
    )
    assert capture.state == "release_failed"
    assert capture.device_released is False
    assert capture._stream is created[0]
    with pytest.raises(RuntimeError, match="failed to confirm release"):
        capture.start(lambda _: None)

