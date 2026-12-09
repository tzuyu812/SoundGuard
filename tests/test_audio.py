"""Unit tests for soundguard.audio (Module A)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
import threading
import time
from typing import Any

import numpy as np
import pytest

from soundguard import audio
from soundguard.audio import (
    OVERLAP_SAMPLES,
    AudioCapture,
    AudioWindowBuffer,
    StreamingResampler,
    _BoundedLatestQueue,
    _RawAudioBlock,
    compute_spectrum,
    resample_to_target,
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



