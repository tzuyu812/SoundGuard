"""Audio capture, preprocessing, windowing, and spectrum computation (Module A)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
import math
import threading
import time
from typing import Any, Literal
import uuid

import librosa
import numpy as np
from numpy.typing import NDArray
import sounddevice as sd
import soxr

from soundguard.contracts import (
    HOP_SAMPLES,
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    AudioChunk,
)

logger = logging.getLogger(__name__)

OVERLAP_SAMPLES = WINDOW_SAMPLES - HOP_SAMPLES
DEFAULT_BLOCK_DURATION_S = 0.1
DEFAULT_BLOCKSIZE = int(round(SAMPLE_RATE_HZ * DEFAULT_BLOCK_DURATION_S))
DEFAULT_QUEUE_MAXSIZE = 32
DEFAULT_RESAMPLE_TYPE = "soxr_hq"
DEFAULT_STOP_TIMEOUT_S = 5.0
SpectrumWindow = Literal["hann", "hamming", "rect"]
CaptureState = Literal["stopped", "starting", "running", "stopping"]
DEFAULT_SPECTRUM_WINDOW: SpectrumWindow = "hann"

_SOXR_QUALITY_MAP: dict[str, str] = {
    "soxr_qq": "QQ",
    "soxr_lq": "LQ",
    "soxr_mq": "MQ",
    "soxr_hq": "HQ",
    "soxr_vhq": "VHQ",
}


@dataclass(frozen=True, slots=True)
class _RawAudioBlock:
    """Raw audio block handed off from the SoundDevice callback."""

    samples: NDArray[np.float32]
    captured_at: datetime
    overflowed: bool = False


class _BoundedLatestQueue:
    """Thread-safe bounded queue that keeps newer blocks when full."""

    def __init__(self, maxsize: int) -> None:
        if maxsize <= 0:
            raise ValueError("queue_maxsize must be a positive integer.")
        self._maxsize = maxsize
        self._items: deque[_RawAudioBlock] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._dropped_blocks = 0
        self._gap_before_next = False

    @property
    def dropped_blocks(self) -> int:
        with self._condition:
            return self._dropped_blocks

    def put_latest(self, block: _RawAudioBlock) -> bool:
        """Push a block without blocking. Drops the oldest block if full.

        Returns True if an older block was dropped.
        """
        dropped = False
        with self._condition:
            if self._closed:
                return False
            if len(self._items) >= self._maxsize:
                self._items.popleft()
                self._dropped_blocks += 1
                self._gap_before_next = True
                dropped = True
            self._items.append(block)
            self._condition.notify()
        return dropped

    def get(self, timeout: float | None = None) -> tuple[_RawAudioBlock | None, bool]:
        """Pop the oldest available block along with a discontinuity flag."""
        with self._condition:
            if not self._items and not self._closed:
                self._condition.wait(timeout=timeout)
            if not self._items:
                return None, False
            block = self._items.popleft()
            had_gap = self._gap_before_next or block.overflowed
            self._gap_before_next = False
            return block, had_gap

    def close(self) -> None:
        """Close the queue and wake any waiting consumer."""
        with self._condition:
            self._closed = True
            self._items.clear()
            self._condition.notify_all()


def validate_audio_chunk(chunk: AudioChunk) -> NDArray[np.float32]:
    """Validate an AudioChunk against the shared module contract."""
    if not isinstance(chunk, dict):
        raise TypeError("chunk must be a dict matching AudioChunk.")

    required_keys = ("chunk_id", "captured_at", "sample_rate_hz", "samples")
    for key in required_keys:
        if key not in chunk:
            raise ValueError(f"AudioChunk is missing required field '{key}'.")

    chunk_id = chunk["chunk_id"]
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("chunk_id must be a non-empty string.")

    captured_at = chunk["captured_at"]
    if not isinstance(captured_at, datetime) or captured_at.tzinfo is None:
        raise ValueError("captured_at must be a timezone-aware datetime.")

    sample_rate_hz = chunk["sample_rate_hz"]
    if sample_rate_hz != SAMPLE_RATE_HZ:
        raise ValueError(
            f"sample_rate_hz must be {SAMPLE_RATE_HZ}, got {sample_rate_hz!r}."
        )

    samples = chunk["samples"]
    if not isinstance(samples, np.ndarray):
        raise TypeError("samples must be a numpy.ndarray.")
    if samples.dtype != np.float32:
        raise ValueError(f"samples dtype must be float32, got {samples.dtype}.")
    if samples.ndim != 1 or samples.shape != (WINDOW_SAMPLES,):
        raise ValueError(
            f"samples shape must be ({WINDOW_SAMPLES},), got {samples.shape}."
        )
    if not np.all(np.isfinite(samples)):
        raise ValueError("samples must contain only finite values.")
    if np.any(samples < -1.0) or np.any(samples > 1.0):
        raise ValueError("samples values must lie within [-1.0, 1.0].")

    return samples


def to_mono_float32(samples: NDArray[Any]) -> NDArray[np.float32]:
    """Convert 1D or 2D (frames, channels) audio samples to mono float32 in [-1, 1]."""
    array = np.asarray(samples)
    if array.ndim == 1:
        mono = array.astype(np.float32, copy=True)
    elif array.ndim == 2:
        if array.shape[1] == 0:
            raise ValueError("Audio array must have at least one channel.")
        if array.shape[1] == 1:
            mono = array[:, 0].astype(np.float32, copy=True)
        else:
            mono = array.mean(axis=1, dtype=np.float64).astype(np.float32)
    else:
        raise ValueError(
            f"Expected 1D or 2D audio samples, got array with ndim={array.ndim}."
        )

    if not np.all(np.isfinite(mono)):
        raise ValueError("Audio samples contain NaN or infinite values.")

    np.clip(mono, -1.0, 1.0, out=mono)
    return mono


def resample_to_target(
    samples: NDArray[np.float32],
    orig_sr: int,
    target_sr: int = SAMPLE_RATE_HZ,
    *,
    res_type: str = DEFAULT_RESAMPLE_TYPE,
) -> NDArray[np.float32]:
    """Resample 1D mono float32 audio to target_sr and clamp to [-1.0, 1.0]."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive integers.")
    if samples.ndim != 1:
        raise ValueError("resample_to_target expects a 1D mono array.")
    if samples.size == 0:
        return np.empty(0, dtype=np.float32)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Input samples contain NaN or infinite values.")

    if orig_sr == target_sr:
        out = samples.astype(np.float32, copy=True)
    else:
        resampled = librosa.resample(
            samples.astype(np.float32, copy=False),
            orig_sr=orig_sr,
            target_sr=target_sr,
            res_type=res_type,
        )
        out = np.asarray(resampled, dtype=np.float32)
        if not np.all(np.isfinite(out)):
            raise ValueError("Resampled audio contains non-finite values.")

    np.clip(out, -1.0, 1.0, out=out)
    return out


def _resolve_soxr_quality(res_type: str) -> str:
    quality = _SOXR_QUALITY_MAP.get(res_type)
    if quality is None:
        supported = ", ".join(sorted(_SOXR_QUALITY_MAP))
        raise ValueError(
            f"Unsupported streaming res_type {res_type!r}; choose from: {supported}."
        )
    return quality


class StreamingResampler:
    """Stateful streaming resampler preserving filter continuity across blocks.

    Uses ``soxr.ResampleStream`` so consecutive blocks produce sample-accurate
    output without block-boundary seam distortion or cumulative sample drift.
    Also tracks the continuous output timeline so ``captured_at`` stays aligned
    with the first input sample even when early small blocks produce zero output
    samples due to linear-phase filter delay.
    """

    def __init__(
        self,
        orig_sr: int,
        target_sr: int = SAMPLE_RATE_HZ,
        *,
        res_type: str = DEFAULT_RESAMPLE_TYPE,
    ) -> None:
        if orig_sr <= 0 or target_sr <= 0:
            raise ValueError("Sample rates must be positive integers.")
        self._orig_sr = orig_sr
        self._target_sr = target_sr
        self._res_type = res_type
        self._quality = _resolve_soxr_quality(res_type)
        self._stream: soxr.ResampleStream | None = None
        self._stream_origin_at: datetime | None = None
        self._emitted_samples = 0
        self._init_stream()

    def _init_stream(self) -> None:
        if self._orig_sr == self._target_sr:
            self._stream = None
        else:
            self._stream = soxr.ResampleStream(
                self._orig_sr,
                self._target_sr,
                1,
                dtype="float32",
                quality=self._quality,
            )

    @property
    def orig_sr(self) -> int:
        return self._orig_sr

    @property
    def target_sr(self) -> int:
        return self._target_sr

    @property
    def emitted_samples(self) -> int:
        return self._emitted_samples

    def reset(self) -> None:
        """Discard filter state and timeline anchor after a discontinuity."""
        self._init_stream()
        self._stream_origin_at = None
        self._emitted_samples = 0

    def process(self, samples: NDArray[np.float32]) -> NDArray[np.float32]:
        """Resample the next contiguous mono block, preserving filter state."""
        if samples.ndim != 1:
            raise ValueError("StreamingResampler expects a 1D mono array.")
        if samples.size == 0:
            return np.empty(0, dtype=np.float32)

        clean = samples.astype(np.float32, copy=False)
        if not np.all(np.isfinite(clean)):
            raise ValueError("Input samples contain NaN or infinite values.")

        if self._stream is None:
            out = clean.copy()
        else:
            resampled = self._stream.resample_chunk(clean, last=False)
            out = np.asarray(resampled, dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(out)):
                raise ValueError("Resampled audio contains non-finite values.")

        if out.size > 0:
            np.clip(out, -1.0, 1.0, out=out)
            self._emitted_samples += int(out.size)
        return out

    def process_with_timestamp(
        self,
        samples: NDArray[np.float32],
        captured_at: datetime,
    ) -> tuple[NDArray[np.float32], datetime | None]:
        """Resample a contiguous block and return its output-aligned UTC timestamp."""
        if captured_at.tzinfo is None:
            raise ValueError("captured_at must be timezone-aware.")
        if samples.ndim != 1:
            raise ValueError("StreamingResampler expects a 1D mono array.")
        if samples.size == 0:
            return np.empty(0, dtype=np.float32), None

        if self._stream_origin_at is None:
            self._stream_origin_at = captured_at.astimezone(UTC)

        output_start_at = self._stream_origin_at + timedelta(
            seconds=self._emitted_samples / self._target_sr
        )
        out = self.process(samples)
        if out.size == 0:
            return out, None
        return out, output_start_at

    def flush(self) -> NDArray[np.float32]:
        """Flush buffered tail samples at stream end and reset internal state."""
        if self._stream is None:
            self.reset()
            return np.empty(0, dtype=np.float32)

        tail = self._stream.resample_chunk(np.empty(0, dtype=np.float32), last=True)
        out = np.asarray(tail, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(out)):
            self.reset()
            raise ValueError("Resampled audio tail contains non-finite values.")
        if out.size > 0:
            np.clip(out, -1.0, 1.0, out=out)
        self.reset()
        return out


class AudioWindowBuffer:
    """Accumulates 16 kHz mono samples and emits overlapping AudioChunk windows."""

    def __init__(
        self,
        *,
        window_samples: int = WINDOW_SAMPLES,
        hop_samples: int = HOP_SAMPLES,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
    ) -> None:
        if window_samples <= 0 or hop_samples <= 0:
            raise ValueError("window_samples and hop_samples must be positive.")
        if hop_samples > window_samples:
            raise ValueError("hop_samples must not exceed window_samples.")
        if sample_rate_hz != SAMPLE_RATE_HZ:
            raise ValueError(f"sample_rate_hz must be {SAMPLE_RATE_HZ}.")

        self._window_samples = window_samples
        self._hop_samples = hop_samples
        self._sample_rate_hz = sample_rate_hz
        self._hop_duration = timedelta(seconds=hop_samples / sample_rate_hz)
        self._buffer = np.empty(0, dtype=np.float32)
        self._buffer_start_at: datetime | None = None

    @property
    def buffered_samples(self) -> int:
        return int(self._buffer.size)

    def reset(self) -> None:
        """Clear discontinuous buffered samples after a dropped or overflowed block."""
        self._buffer = np.empty(0, dtype=np.float32)
        self._buffer_start_at = None

    def push(
        self,
        samples: NDArray[np.float32],
        captured_at: datetime,
    ) -> list[AudioChunk]:
        """Append 16 kHz mono float32 samples and emit all complete windows."""
        if captured_at.tzinfo is None:
            raise ValueError("captured_at must be timezone-aware.")
        if samples.ndim != 1:
            raise ValueError("samples must be a 1D array.")
        if samples.size == 0:
            return []

        clean = samples.astype(np.float32, copy=False)
        if not np.all(np.isfinite(clean)):
            raise ValueError("samples must contain only finite values.")
        if np.any(clean < -1.0) or np.any(clean > 1.0):
            clean = np.clip(clean, -1.0, 1.0)

        captured_utc = captured_at.astimezone(UTC)
        if self._buffer.size == 0:
            self._buffer = clean.copy()
            self._buffer_start_at = captured_utc
        else:
            self._buffer = np.concatenate((self._buffer, clean))

        chunks: list[AudioChunk] = []
        while self._buffer.size >= self._window_samples:
            assert self._buffer_start_at is not None
            window = self._buffer[: self._window_samples].copy()
            window.setflags(write=False)

            chunk: AudioChunk = {
                "chunk_id": f"chunk-{uuid.uuid4().hex}",
                "captured_at": self._buffer_start_at,
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "samples": window,
            }
            chunks.append(chunk)

            remaining = self._buffer[self._hop_samples :]
            if remaining.size == 0:
                self._buffer = np.empty(0, dtype=np.float32)
                self._buffer_start_at = None
            else:
                self._buffer = remaining.copy()
                self._buffer_start_at = self._buffer_start_at + self._hop_duration

        return chunks


def compute_spectrum(
    chunk: AudioChunk,
    *,
    window: SpectrumWindow = DEFAULT_SPECTRUM_WINDOW,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute single-sided linear magnitude spectrum for a validated AudioChunk.

    Returns (frequencies_hz, magnitudes), both 1D finite float32 arrays of equal
    length. Frequencies increase monotonically from 0 Hz to Nyquist (8000 Hz),
    and magnitudes are non-negative linear amplitudes.
    """
    samples = validate_audio_chunk(chunk)
    n_samples = samples.size

    if window == "hann":
        win = np.hanning(n_samples)
    elif window == "hamming":
        win = np.hamming(n_samples)
    elif window == "rect":
        win = np.ones(n_samples, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported spectrum window: {window!r}.")

    win_sum = float(np.sum(win))
    if win_sum <= 0.0 or not math.isfinite(win_sum):
        raise ValueError("Window sum must be positive and finite.")

    windowed = samples.astype(np.float64) * win
    spectrum = np.fft.rfft(windowed)
    magnitudes = np.abs(spectrum) / win_sum
    if n_samples % 2 == 0:
        magnitudes[1:-1] *= 2.0
    else:
        magnitudes[1:] *= 2.0

    frequencies_hz = np.fft.rfftfreq(
        n_samples,
        d=1.0 / chunk["sample_rate_hz"],
    ).astype(np.float32)
    magnitudes_f32 = magnitudes.astype(np.float32)

    return frequencies_hz, magnitudes_f32


def list_input_devices() -> list[dict[str, Any]]:
    """Return available audio input devices reported by SoundDevice."""
    devices = sd.query_devices()
    inputs: list[dict[str, Any]] = []
    for index, info in enumerate(devices):
        if int(info.get("max_input_channels", 0)) > 0:
            inputs.append(
                {
                    "index": index,
                    "name": str(info["name"]),
                    "max_input_channels": int(info["max_input_channels"]),
                    "default_samplerate": float(info["default_samplerate"]),
                }
            )
    return inputs


def _resolve_stream_config(
    device: int | str | None,
    requested_sr: int | None,
    requested_channels: int,
) -> tuple[int, int]:
    """Pick a supported (samplerate, channels) pair, preferring 16 kHz mono."""
    if requested_channels <= 0:
        raise ValueError("channels must be a positive integer.")

    if requested_sr is not None:
        if requested_sr <= 0:
            raise ValueError("input_sample_rate must be a positive integer.")
        return requested_sr, requested_channels

    channels = requested_channels
    try:
        sd.check_input_settings(
            device=device,
            channels=channels,
            samplerate=SAMPLE_RATE_HZ,
            dtype="float32",
        )
        return SAMPLE_RATE_HZ, channels
    except Exception:
        pass

    device_info = sd.query_devices(device, "input")
    default_sr = int(round(float(device_info["default_samplerate"])))
    max_channels = int(device_info["max_input_channels"])
    if max_channels <= 0:
        raise RuntimeError("Selected audio device has no input channels.")

    if channels > max_channels:
        channels = max_channels

    try:
        sd.check_input_settings(
            device=device,
            channels=channels,
            samplerate=default_sr,
            dtype="float32",
        )
        return default_sr, channels
    except Exception:
        if channels != max_channels:
            return default_sr, min(max_channels, 2)
        return default_sr, channels


class AudioCapture:
    """Manages non-blocking SoundDevice capture and background preprocessing."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        input_sample_rate: int | None = None,
        channels: int = 1,
        blocksize: int | None = None,
        queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE,
        res_type: str = DEFAULT_RESAMPLE_TYPE,
        stop_timeout: float = DEFAULT_STOP_TIMEOUT_S,
        on_error: Callable[[Exception], None] | None = None,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        if blocksize is not None and blocksize <= 0:
            raise ValueError("blocksize must be a positive integer or None.")
        if queue_maxsize <= 0:
            raise ValueError("queue_maxsize must be a positive integer.")
        if stop_timeout <= 0 or not math.isfinite(stop_timeout):
            raise ValueError("stop_timeout must be a positive finite number.")
        _resolve_soxr_quality(res_type)

        self._device = device
        self._requested_sample_rate = input_sample_rate
        self._requested_channels = channels
        self._requested_blocksize = blocksize
        self._queue_maxsize = queue_maxsize
        self._res_type = res_type
        self._stop_timeout = float(stop_timeout)
        self._on_error = on_error
        self._stream_factory = stream_factory

        self._lock = threading.Lock()
        self._state_cond = threading.Condition(self._lock)
        self._state: CaptureState = "stopped"
        self._stream_releasing = False
        self._stream: Any | None = None
        self._queue: _BoundedLatestQueue | None = None
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._active_sample_rate: int | None = None
        self._active_channels: int | None = None
        self._active_blocksize: int | None = None
        self._last_dropped_blocks = 0

    def _reconcile_stopped_locked(self) -> None:
        """Transition stopping -> stopped once stream release and worker exit complete."""
        if (
            self._state == "stopping"
            and not self._stream_releasing
            and (self._worker is None or not self._worker.is_alive())
        ):
            self._worker = None
            self._state = "stopped"
            self._state_cond.notify_all()

    @property
    def state(self) -> CaptureState:
        with self._lock:
            self._reconcile_stopped_locked()
            return self._state

    @property
    def is_running(self) -> bool:
        return self.state == "running"

    @property
    def is_stopping(self) -> bool:
        return self.state == "stopping"

    @property
    def dropped_blocks(self) -> int:
        with self._lock:
            if self._queue is not None:
                return self._queue.dropped_blocks
            return self._last_dropped_blocks

    @property
    def input_sample_rate(self) -> int | None:
        with self._lock:
            return self._active_sample_rate

    @property
    def channels(self) -> int | None:
        with self._lock:
            return self._active_channels

    @property
    def blocksize(self) -> int | None:
        with self._lock:
            return self._active_blocksize

    def start(self, on_chunk: Callable[[AudioChunk], None]) -> None:
        """Start capturing microphone audio and emitting AudioChunk windows."""
        if not callable(on_chunk):
            raise TypeError("on_chunk must be callable.")

        with self._lock:
            self._reconcile_stopped_locked()
            if self._state in ("running", "starting"):
                return
            if self._state == "stopping":
                raise RuntimeError(
                    "AudioCapture is currently stopping; wait until cleanup "
                    "completes before starting again."
                )

            self._state = "starting"
            try:
                if self._stream_factory is None:
                    sample_rate, channels = _resolve_stream_config(
                        self._device,
                        self._requested_sample_rate,
                        self._requested_channels,
                    )
                else:
                    sample_rate = self._requested_sample_rate or SAMPLE_RATE_HZ
                    channels = self._requested_channels

                blocksize = (
                    self._requested_blocksize
                    if self._requested_blocksize is not None
                    else max(1, int(round(sample_rate * DEFAULT_BLOCK_DURATION_S)))
                )

                raw_queue = _BoundedLatestQueue(self._queue_maxsize)
                stop_event = threading.Event()
                stream_factory = self._stream_factory or sd.InputStream

                def _audio_callback(
                    indata: NDArray[np.float32],
                    frames: int,
                    time_info: Any,
                    status: Any,
                ) -> None:
                    del time_info
                    block_duration = timedelta(seconds=frames / sample_rate)
                    captured_at = datetime.now(UTC) - block_duration
                    overflowed = bool(getattr(status, "input_overflow", False))
                    raw_block = _RawAudioBlock(
                        samples=np.array(indata, dtype=np.float32, copy=True),
                        captured_at=captured_at,
                        overflowed=overflowed,
                    )
                    raw_queue.put_latest(raw_block)

                stream = stream_factory(
                    samplerate=sample_rate,
                    blocksize=blocksize,
                    device=self._device,
                    channels=channels,
                    dtype="float32",
                    callback=_audio_callback,
                )

                stream_started = False
                try:
                    stream.start()
                    stream_started = True

                    worker = threading.Thread(
                        target=self._worker_loop,
                        args=(raw_queue, stop_event, sample_rate, on_chunk),
                        name="soundguard-audio-worker",
                        daemon=True,
                    )

                    self._stream = stream
                    self._queue = raw_queue
                    self._stop_event = stop_event
                    self._worker = worker
                    self._active_sample_rate = sample_rate
                    self._active_channels = channels
                    self._active_blocksize = blocksize
                    self._last_dropped_blocks = 0
                    self._state = "running"

                    worker.start()
                except Exception:
                    stop_event.set()
                    if stream_started:
                        try:
                            stream.stop()
                        except Exception:
                            logger.debug(
                                "Failed to stop stream after start error.",
                                exc_info=True,
                            )
                    try:
                        stream.close()
                    except Exception:
                        logger.debug(
                            "Failed to close stream after start error.",
                            exc_info=True,
                        )
                    raw_queue.close()
                    self._stream = None
                    self._queue = None
                    self._worker = None
                    self._active_sample_rate = None
                    self._active_channels = None
                    self._active_blocksize = None
                    raise
            except Exception:
                self._state = "stopped"
                self._state_cond.notify_all()
                raise

    def stop(self) -> None:
        """Stop capture, join the worker thread, and release the audio device."""
        deadline = time.monotonic() + self._stop_timeout
        owns_stream_release = False
        stream: Any | None = None
        raw_queue: _BoundedLatestQueue | None = None
        worker: threading.Thread | None = None

        with self._lock:
            self._reconcile_stopped_locked()
            if self._state == "stopped":
                return

            if self._state == "running":
                self._state = "stopping"
                self._stream_releasing = True
                owns_stream_release = True
                stream = self._stream
                raw_queue = self._queue
                worker = self._worker
                stop_event = self._stop_event

                self._stream = None
                if raw_queue is not None:
                    self._last_dropped_blocks = raw_queue.dropped_blocks
                self._queue = None
            else:
                stop_event = self._stop_event
                while self._stream_releasing:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._state_cond.wait(timeout=remaining)
                worker = self._worker
                self._reconcile_stopped_locked()
                if self._state == "stopped":
                    return

        stop_event.set()

        close_error: Exception | None = None
        if owns_stream_release:
            try:
                if stream is not None:
                    try:
                        stream.stop()
                    except Exception as exc:
                        close_error = exc
                        logger.warning("Error stopping audio stream: %s", exc)
                    finally:
                        try:
                            stream.close()
                        except Exception as exc:
                            if close_error is None:
                                close_error = exc
                            logger.warning("Error closing audio stream: %s", exc)

                if raw_queue is not None:
                    with self._lock:
                        self._last_dropped_blocks = max(
                            self._last_dropped_blocks, raw_queue.dropped_blocks
                        )
                    raw_queue.close()
            finally:
                with self._lock:
                    self._stream_releasing = False
                    self._reconcile_stopped_locked()
                    self._state_cond.notify_all()

        if worker is not None and worker is not threading.current_thread():
            join_timeout = (
                self._stop_timeout
                if owns_stream_release
                else max(0.0, deadline - time.monotonic())
            )
            if join_timeout > 0:
                worker.join(timeout=join_timeout)

        with self._lock:
            if worker is not None and self._worker is worker and not worker.is_alive():
                self._worker = None
            self._reconcile_stopped_locked()
            still_stopping = self._state == "stopping"

        if still_stopping and worker is not threading.current_thread():
            logger.warning(
                "AudioCapture cleanup incomplete; retaining 'stopping' state "
                "until stream release and worker exit finish."
            )

        if close_error is not None:
            raise close_error

    def _worker_loop(
        self,
        raw_queue: _BoundedLatestQueue,
        stop_event: threading.Event,
        input_sr: int,
        on_chunk: Callable[[AudioChunk], None],
    ) -> None:
        resampler = StreamingResampler(
            orig_sr=input_sr,
            target_sr=SAMPLE_RATE_HZ,
            res_type=self._res_type,
        )
        window_buffer = AudioWindowBuffer()
        try:
            while not stop_event.is_set():
                block, had_gap = raw_queue.get(timeout=0.1)
                if block is None:
                    continue

                if had_gap:
                    logger.warning(
                        "Audio gap detected; resetting resampler and overlap buffer."
                    )
                    resampler.reset()
                    window_buffer.reset()

                try:
                    mono = to_mono_float32(block.samples)
                    resampled, out_captured_at = resampler.process_with_timestamp(
                        mono,
                        block.captured_at,
                    )
                    chunks = (
                        window_buffer.push(resampled, out_captured_at)
                        if out_captured_at is not None
                        else []
                    )
                except Exception as exc:
                    logger.exception("Error preprocessing audio block.")
                    resampler.reset()
                    window_buffer.reset()
                    self._report_error(exc)
                    continue

                for chunk in chunks:
                    if stop_event.is_set():
                        return
                    try:
                        on_chunk(chunk)
                    except Exception as exc:
                        logger.exception("Unhandled error inside on_chunk callback.")
                        self._report_error(exc)
        finally:
            with self._lock:
                if self._worker is threading.current_thread():
                    self._worker = None
                    if self._state == "stopping" and not self._stream_releasing:
                        self._state = "stopped"
                        self._state_cond.notify_all()

    def _report_error(self, exc: Exception) -> None:
        if self._on_error is not None:
            try:
                self._on_error(exc)
            except Exception:
                logger.exception("Error inside on_error callback.")

    def __enter__(self) -> AudioCapture:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.stop()


_default_capture_lock = threading.Lock()
_default_capture = AudioCapture()


def start_capture(on_chunk: Callable[[AudioChunk], None]) -> None:
    """Start microphone capture using the module-level default AudioCapture."""
    with _default_capture_lock:
        _default_capture.start(on_chunk)


def stop_capture() -> None:
    """Stop microphone capture and release the audio device."""
    with _default_capture_lock:
        capture = _default_capture
    capture.stop()


def get_dropped_blocks() -> int:
    """Return the number of dropped raw blocks for the default capture instance."""
    with _default_capture_lock:
        capture = _default_capture
    return capture.dropped_blocks


def is_capturing() -> bool:
    """Return True if the default capture instance is currently running."""
    with _default_capture_lock:
        capture = _default_capture
    return capture.is_running


def set_capture(capture: AudioCapture | None = None) -> AudioCapture:
    """Replace the module-level capture instance while capture is stopped.

    Intended for dependency injection and testing; raises RuntimeError if either
    the active default capture or the replacement instance is not stopped.
    """
    global _default_capture
    if capture is not None and not isinstance(capture, AudioCapture):
        raise TypeError("capture must be an AudioCapture instance or None.")
    with _default_capture_lock:
        previous = _default_capture
        if previous.state != "stopped":
            raise RuntimeError(
                f"Cannot replace capture while current capture is '{previous.state}'; "
                "call stop_capture() and wait until it is stopped first."
            )
        if capture is not None and capture.state != "stopped":
            raise RuntimeError(
                f"Replacement capture must be in 'stopped' state, got '{capture.state}'."
            )
        replacement = capture if capture is not None else AudioCapture()
        _default_capture = replacement
    return replacement
