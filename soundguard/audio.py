"""Audio capture, preprocessing, windowing, and spectrum computation (Module A)."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import inspect
import logging
import math
import os
import sys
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
DEFAULT_LATENCY_S = 0.25
SpectrumWindow = Literal["hann", "hamming", "rect"]
CaptureState = Literal["stopped", "starting", "running", "stopping", "release_failed"]
CaptureMode = Literal["auto", "read", "callback"]
LatencySetting = float | Literal["low", "high"]
DEFAULT_SPECTRUM_WINDOW: SpectrumWindow = "hann"
DEFAULT_CAPTURE_MODE: CaptureMode = "auto"

ENV_AUDIO_DEVICE = "SOUNDGUARD_AUDIO_DEVICE"
ENV_AUDIO_HOSTAPI = "SOUNDGUARD_AUDIO_HOSTAPI"
ENV_AUDIO_MODE = "SOUNDGUARD_AUDIO_MODE"
ENV_AUDIO_SAMPLERATE = "SOUNDGUARD_AUDIO_SAMPLERATE"
ENV_AUDIO_LATENCY = "SOUNDGUARD_AUDIO_LATENCY"

_WINDOWS_HOSTAPI_PRIORITY: tuple[str, ...] = (
    "wasapi",
    "directsound",
    "mme",
    "wdm-ks",
)

# Host APIs where PortAudio blocking read is unsupported or unstable and
# auto capture_mode must select callback mode instead.
_CALLBACK_ONLY_HOSTAPI_TOKENS: tuple[str, ...] = (
    "directsound",
    "wdm-ks",
)


def _call_stream_method_strict(stream: Any, method_name: str) -> None:
    """Call stream.stop()/abort()/close() with ignore_errors=False when supported."""
    method = getattr(stream, method_name)
    try:
        params = inspect.signature(method).parameters
        supports_ignore_errors = "ignore_errors" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
    except (TypeError, ValueError):
        supports_ignore_errors = False

    if supports_ignore_errors:
        method(ignore_errors=False)
    else:
        method()


def _is_stream_stopped(stream: Any) -> bool:
    """Return True if the stream explicitly reports that it is already stopped."""
    try:
        stopped_attr = getattr(stream, "stopped", None)
    except Exception:
        return False
    return stopped_attr is True


def _is_stream_already_stopped_error(exc: Exception) -> bool:
    """Return True when an exception indicates the audio stream is already stopped."""
    pa_stream_is_stopped = getattr(
        getattr(sd, "_lib", None),
        "paStreamIsStopped",
        -9983,
    )
    if isinstance(exc, sd.PortAudioError):
        if len(exc.args) >= 2 and exc.args[1] == pa_stream_is_stopped:
            return True
    message = str(exc).lower()
    return "stream is stopped" in message or "pastreamisstopped" in message

_SOXR_QUALITY_MAP: dict[str, str] = {
    "soxr_qq": "QQ",
    "soxr_lq": "LQ",
    "soxr_mq": "MQ",
    "soxr_hq": "HQ",
    "soxr_vhq": "VHQ",
}


@dataclass(frozen=True, slots=True)
class ReleaseResult:
    """Explicit outcome of stopping/releasing an audio capture session."""

    released: bool
    stream_closed: bool
    worker_stopped: bool
    state: CaptureState
    dropped_blocks: int
    input_overflows: int
    error: Exception | None = None


class AudioDeviceReleaseError(RuntimeError):
    """Raised when rollback after a failed start cannot confirm stream release."""

    def __init__(self, message: str, *, release_result: ReleaseResult) -> None:
        super().__init__(message)
        self.release_result = release_result


@dataclass(frozen=True, slots=True)
class _RawAudioBlock:
    """Raw audio block handed off from PortAudio to the preprocessing worker."""

    samples: NDArray[np.float32]
    captured_at: datetime
    overflowed: bool = False


class _BoundedLatestQueue:
    """Thread-safe bounded queue that keeps newer blocks when full.

    Tracks raw queue drops (``dropped_blocks``) separately from PortAudio
    ``input_overflow`` flags (``input_overflows``).
    """

    def __init__(self, maxsize: int) -> None:
        if maxsize <= 0:
            raise ValueError("queue_maxsize must be a positive integer.")
        self._maxsize = maxsize
        self._items: deque[_RawAudioBlock] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._dropped_blocks = 0
        self._input_overflows = 0
        self._queue_gap_before_next = False
        self._overflow_gap_before_next = False

    @property
    def dropped_blocks(self) -> int:
        with self._condition:
            return self._dropped_blocks

    @property
    def input_overflows(self) -> int:
        with self._condition:
            return self._input_overflows

    def put_latest(self, block: _RawAudioBlock) -> bool:
        """Push a block without blocking. Drops the oldest block if full.

        Returns True if an older block was dropped due to queue overflow.
        """
        dropped = False
        with self._condition:
            if self._closed:
                return False
            if block.overflowed:
                self._input_overflows += 1
            if len(self._items) >= self._maxsize:
                discarded = self._items.popleft()
                self._dropped_blocks += 1
                self._queue_gap_before_next = True
                if discarded.overflowed:
                    self._overflow_gap_before_next = True
                dropped = True
            self._items.append(block)
            self._condition.notify()
        return dropped

    def get(self, timeout: float | None = None) -> tuple[_RawAudioBlock | None, bool]:
        """Pop the oldest available block along with a discontinuity flag."""
        block, had_gap, _ = self.get_with_reason(timeout=timeout)
        return block, had_gap

    def get_with_reason(
        self,
        timeout: float | None = None,
    ) -> tuple[_RawAudioBlock | None, bool, str | None]:
        """Pop the oldest block along with a discontinuity flag and cause."""
        with self._condition:
            if not self._items and not self._closed:
                self._condition.wait(timeout=timeout)
            if not self._items:
                return None, False, None
            block = self._items.popleft()
            had_queue_drop = self._queue_gap_before_next
            had_overflow = self._overflow_gap_before_next or block.overflowed
            self._queue_gap_before_next = False
            self._overflow_gap_before_next = False

            if had_queue_drop and had_overflow:
                reason: str | None = "portaudio_input_overflow+raw_queue_drop"
            elif had_overflow:
                reason = "portaudio_input_overflow"
            elif had_queue_drop:
                reason = "raw_queue_drop"
            else:
                reason = None
            return block, (had_queue_drop or had_overflow), reason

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


# ---------------------------------------------------------------------------
# Device discovery, Host API selection, and environment overrides
# ---------------------------------------------------------------------------


def _safe_query_hostapis() -> list[dict[str, Any]]:
    try:
        raw = sd.query_hostapis()
    except Exception:
        return []
    if isinstance(raw, dict):
        return [dict(raw)]
    return [dict(item) for item in raw]


def _default_input_device_index() -> int | None:
    try:
        default_dev = sd.default.device
    except Exception:
        default_dev = None

    if isinstance(default_dev, (int, np.integer)) and not isinstance(default_dev, bool):
        candidate: Any = int(default_dev)
    elif default_dev is not None and not isinstance(default_dev, (str, bytes)):
        try:
            candidate = default_dev[0] if len(default_dev) > 0 else None
        except (TypeError, IndexError):
            candidate = None
    else:
        candidate = None

    if isinstance(candidate, (int, np.integer)) and not isinstance(candidate, bool):
        idx = int(candidate)
        if idx >= 0:
            return idx

    hostapis = _safe_query_hostapis()
    if hostapis:
        try:
            default_api = int(sd.default.hostapi)
        except Exception:
            default_api = 0
        if 0 <= default_api < len(hostapis):
            api_default = hostapis[default_api].get("default_input_device", -1)
            if isinstance(api_default, (int, np.integer)) and int(api_default) >= 0:
                return int(api_default)
    return None


def _hostapi_priority_rank(hostapi_name: str) -> int:
    lower = hostapi_name.lower()
    for rank, token in enumerate(_WINDOWS_HOSTAPI_PRIORITY):
        if token in lower:
            return rank
    return len(_WINDOWS_HOSTAPI_PRIORITY)


def list_input_devices(*, hostapi: str | None = None) -> list[dict[str, Any]]:
    """Return available audio input devices with Host API and latency metadata."""
    devices = sd.query_devices()
    hostapis = _safe_query_hostapis()
    default_input_idx = _default_input_device_index()
    hostapi_filter = hostapi.strip().lower() if hostapi is not None else None

    inputs: list[dict[str, Any]] = []
    for index, info in enumerate(devices):
        if int(info.get("max_input_channels", 0)) <= 0:
            continue
        hostapi_idx = int(info.get("hostapi", -1))
        if 0 <= hostapi_idx < len(hostapis):
            hostapi_name = str(hostapis[hostapi_idx].get("name", ""))
        else:
            hostapi_name = ""
        if hostapi_filter and hostapi_filter not in hostapi_name.lower():
            continue
        inputs.append(
            {
                "index": index,
                "name": str(info["name"]),
                "hostapi": hostapi_idx,
                "hostapi_name": hostapi_name,
                "max_input_channels": int(info["max_input_channels"]),
                "default_samplerate": float(info["default_samplerate"]),
                "default_low_input_latency": float(
                    info.get("default_low_input_latency", 0.0)
                ),
                "default_high_input_latency": float(
                    info.get("default_high_input_latency", 0.0)
                ),
                "is_default": index == default_input_idx,
            }
        )
    return inputs


def _parse_env_device(raw: str | None) -> int | str | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return stripped


def _parse_env_samplerate(raw: str | None) -> int | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        value = int(stripped)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_AUDIO_SAMPLERATE} value {raw!r}; expected a positive integer."
        ) from exc
    if value <= 0:
        raise ValueError(
            f"Invalid {ENV_AUDIO_SAMPLERATE} value {raw!r}; expected a positive integer."
        )
    return value


def _parse_env_latency(raw: str | None) -> LatencySetting | None:
    if raw is None:
        return None
    stripped = raw.strip().lower()
    if not stripped:
        return None
    if stripped in ("low", "high"):
        return stripped  # type: ignore[return-value]
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {ENV_AUDIO_LATENCY} value {raw!r}; expected 'low', 'high', or seconds."
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"Invalid {ENV_AUDIO_LATENCY} value {raw!r}; expected a positive finite float."
        )
    return value


def _parse_env_capture_mode(raw: str | None) -> CaptureMode | None:
    if raw is None:
        return None
    stripped = raw.strip().lower()
    if not stripped:
        return None
    if stripped not in ("auto", "read", "callback"):
        raise ValueError(
            f"Invalid {ENV_AUDIO_MODE} value {raw!r}; choose 'auto', 'read', or 'callback'."
        )
    return stripped  # type: ignore[return-value]


def _normalize_device_name(name: str) -> str:
    return " ".join(name.lower().split())


def resolve_input_device(
    device: int | str | None = None,
    *,
    hostapi: str | None = None,
    prefer_wasapi_on_windows: bool = True,
) -> tuple[int | None, dict[str, Any] | None, bool]:
    """Resolve a device selector and optional Host API filter to a device index.

    Returns ``(device_index, device_metadata, used_windows_wasapi_auto)``.
    """
    inputs = list_input_devices()
    if not inputs:
        if device is not None or hostapi is not None:
            raise ValueError("No audio input devices are available.")
        return None, None, False

    by_index = {item["index"]: item for item in inputs}
    hostapi_token = hostapi.strip().lower() if hostapi is not None and hostapi.strip() else None

    if isinstance(device, bool):
        raise TypeError("device must be an int index, device name string, or None.")

    if isinstance(device, int):
        info = by_index.get(device)
        if info is None:
            raise ValueError(
                f"Input audio device index {device} was not found or has no input channels."
            )
        if hostapi_token and hostapi_token not in info["hostapi_name"].lower():
            raise ValueError(
                f"Device index {device} ({info['name']!r}) belongs to Host API "
                f"{info['hostapi_name']!r}, which does not match requested hostapi {hostapi!r}."
            )
        return device, info, False

    if isinstance(device, str):
        needle = device.strip()
        if not needle:
            raise ValueError("device name must be a non-empty string or None.")
        candidates = inputs
        if hostapi_token:
            candidates = [
                item for item in candidates if hostapi_token in item["hostapi_name"].lower()
            ]
        needle_norm = _normalize_device_name(needle)
        exact = [
            item for item in candidates if _normalize_device_name(item["name"]) == needle_norm
        ]
        matched = exact or [
            item for item in candidates if needle_norm in _normalize_device_name(item["name"])
        ]
        if not matched:
            scope = f" under Host API {hostapi!r}" if hostapi_token else ""
            raise ValueError(f"No input audio device matching {device!r}{scope}.")
        matched.sort(
            key=lambda item: (
                _hostapi_priority_rank(item["hostapi_name"]),
                0 if item["is_default"] else 1,
                item["index"],
            )
        )
        chosen = matched[0]
        return int(chosen["index"]), chosen, False

    if device is not None:
        raise TypeError("device must be an int index, device name string, or None.")

    # device is None
    if hostapi_token:
        hostapis = _safe_query_hostapis()
        matching_apis = [
            (idx, api)
            for idx, api in enumerate(hostapis)
            if hostapi_token in str(api.get("name", "")).lower()
        ]
        for _, api in matching_apis:
            api_default = api.get("default_input_device", -1)
            if isinstance(api_default, int) and api_default in by_index:
                return api_default, by_index[api_default], False
        filtered = [
            item for item in inputs if hostapi_token in item["hostapi_name"].lower()
        ]
        if not filtered:
            raise ValueError(f"No input audio devices found for Host API {hostapi!r}.")
        chosen = filtered[0]
        return int(chosen["index"]), chosen, False

    default_idx = _default_input_device_index()
    default_info = by_index.get(default_idx) if default_idx is not None else None

    # On Windows, PortAudio defaults to MME, which frequently suffers from
    # input_overflow under CPU/GIL contention. Prefer WASAPI when available.
    if prefer_wasapi_on_windows and sys.platform == "win32":
        wasapi_inputs = [
            item for item in inputs if "wasapi" in item["hostapi_name"].lower()
        ]
        if wasapi_inputs and (
            default_info is None or "wasapi" not in default_info["hostapi_name"].lower()
        ):
            # 1) Try matching the name of the current default device under WASAPI.
            if default_info is not None:
                default_norm = _normalize_device_name(default_info["name"])
                for candidate in wasapi_inputs:
                    cand_norm = _normalize_device_name(candidate["name"])
                    if (
                        cand_norm == default_norm
                        or default_norm in cand_norm
                        or cand_norm in default_norm
                    ):
                        return int(candidate["index"]), candidate, True
            # 2) Otherwise use WASAPI's own default input device.
            for api in _safe_query_hostapis():
                if "wasapi" in str(api.get("name", "")).lower():
                    api_default = api.get("default_input_device", -1)
                    if isinstance(api_default, int) and api_default in by_index:
                        return api_default, by_index[api_default], True

    if default_info is not None:
        return int(default_info["index"]), default_info, False
    return None, None, False


def _resolve_stream_config(
    device: int | str | None,
    requested_sr: int | None,
    requested_channels: int,
    *,
    prefer_native_samplerate: bool = True,
) -> tuple[int, int]:
    """Pick a supported (samplerate, channels) pair.

    When ``prefer_native_samplerate`` is True (default), prefers the device's
    native ``default_samplerate`` over 16 kHz so Windows MME/WASAPI avoids
    OS-level resampling and shared-mode mismatches, letting ``StreamingResampler``
    convert cleanly to 16 kHz in C.
    """
    if requested_channels <= 0:
        raise ValueError("channels must be a positive integer.")

    if requested_sr is not None:
        if requested_sr <= 0:
            raise ValueError("input_sample_rate must be a positive integer.")
        try:
            sd.check_input_settings(
                device=device,
                channels=requested_channels,
                samplerate=requested_sr,
                dtype="float32",
            )
            return requested_sr, requested_channels
        except Exception:
            try:
                device_info = sd.query_devices(device, "input")
                max_channels = int(device_info["max_input_channels"])
                if max_channels >= 2 and requested_channels == 1:
                    sd.check_input_settings(
                        device=device,
                        channels=2,
                        samplerate=requested_sr,
                        dtype="float32",
                    )
                    return requested_sr, 2
            except Exception:
                pass
            return requested_sr, requested_channels

    device_info = sd.query_devices(device, "input")
    default_sr = int(round(float(device_info["default_samplerate"])))
    max_channels = int(device_info["max_input_channels"])
    if max_channels <= 0:
        raise RuntimeError("Selected audio device has no input channels.")

    primary_channels = min(requested_channels, max_channels)
    fallback_channels = [primary_channels]
    if max_channels >= 2 and 2 not in fallback_channels:
        fallback_channels.append(2)
    if max_channels not in fallback_channels:
        fallback_channels.append(max_channels)

    candidate_rates: list[int] = []
    if prefer_native_samplerate:
        if default_sr > 0:
            candidate_rates.append(default_sr)
        if SAMPLE_RATE_HZ not in candidate_rates:
            candidate_rates.append(SAMPLE_RATE_HZ)
    else:
        candidate_rates.append(SAMPLE_RATE_HZ)
        if default_sr > 0 and default_sr not in candidate_rates:
            candidate_rates.append(default_sr)

    for sr in candidate_rates:
        for ch in fallback_channels:
            try:
                sd.check_input_settings(
                    device=device,
                    channels=ch,
                    samplerate=sr,
                    dtype="float32",
                )
                return sr, ch
            except Exception:
                continue

    return (default_sr if default_sr > 0 else SAMPLE_RATE_HZ), primary_channels


def _resolve_latency(
    requested_latency: LatencySetting | None,
    device_info: dict[str, Any] | None,
) -> LatencySetting:
    if requested_latency is not None:
        return requested_latency
    high_lat = 0.0
    if device_info is not None:
        high_lat = float(device_info.get("default_high_input_latency", 0.0))
    return max(DEFAULT_LATENCY_S, high_lat)


def _validate_latency(latency: LatencySetting | None) -> LatencySetting | None:
    if latency is None:
        return None
    if isinstance(latency, str):
        if latency not in ("low", "high"):
            raise ValueError(
                f"latency string must be 'low' or 'high', got {latency!r}."
            )
        return latency
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise TypeError("latency must be a positive float, 'low', 'high', or None.")
    value = float(latency)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("latency must be a positive finite number.")
    return value


class AudioCapture:
    """Manages non-blocking SoundDevice capture and background preprocessing."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        hostapi: str | None = None,
        input_sample_rate: int | None = None,
        channels: int = 1,
        blocksize: int | None = None,
        latency: LatencySetting | None = None,
        capture_mode: CaptureMode | None = None,
        prefer_native_samplerate: bool = True,
        queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE,
        res_type: str = DEFAULT_RESAMPLE_TYPE,
        stop_timeout: float = DEFAULT_STOP_TIMEOUT_S,
        on_gap: Callable[[], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        if blocksize is not None and blocksize <= 0:
            raise ValueError("blocksize must be a positive integer or None.")
        if queue_maxsize <= 0:
            raise ValueError("queue_maxsize must be a positive integer.")
        if stop_timeout <= 0 or not math.isfinite(stop_timeout):
            raise ValueError("stop_timeout must be a positive finite number.")
        if on_gap is not None and not callable(on_gap):
            raise TypeError("on_gap must be callable or None.")
        if on_error is not None and not callable(on_error):
            raise TypeError("on_error must be callable or None.")
        _resolve_soxr_quality(res_type)

        env_device = (
            _parse_env_device(os.environ.get(ENV_AUDIO_DEVICE))
            if stream_factory is None
            else None
        )
        env_hostapi = (
            os.environ.get(ENV_AUDIO_HOSTAPI) if stream_factory is None else None
        )
        env_sr = (
            _parse_env_samplerate(os.environ.get(ENV_AUDIO_SAMPLERATE))
            if stream_factory is None
            else None
        )
        env_latency = (
            _parse_env_latency(os.environ.get(ENV_AUDIO_LATENCY))
            if stream_factory is None
            else None
        )
        env_mode = (
            _parse_env_capture_mode(os.environ.get(ENV_AUDIO_MODE))
            if stream_factory is None
            else None
        )

        resolved_mode = capture_mode if capture_mode is not None else (env_mode or DEFAULT_CAPTURE_MODE)
        if resolved_mode not in ("auto", "read", "callback"):
            raise ValueError(
                f"Unsupported capture_mode {resolved_mode!r}; choose 'auto', 'read', or 'callback'."
            )

        self._device = device if device is not None else env_device
        self._hostapi = hostapi if hostapi is not None else env_hostapi
        self._requested_sample_rate = (
            input_sample_rate if input_sample_rate is not None else env_sr
        )
        self._requested_channels = channels
        self._requested_blocksize = blocksize
        self._requested_latency = _validate_latency(
            latency if latency is not None else env_latency
        )
        self._requested_capture_mode: CaptureMode = resolved_mode
        self._prefer_native_samplerate = prefer_native_samplerate
        self._queue_maxsize = queue_maxsize
        self._res_type = res_type
        self._stop_timeout = float(stop_timeout)
        self._on_gap = on_gap
        self._on_error = on_error
        self._stream_factory = stream_factory

        self._lock = threading.Lock()
        self._state_cond = threading.Condition(self._lock)
        self._state: CaptureState = "stopped"
        self._stream_releasing = False
        self._stream_closed_confirmed = True
        self._stream_close_error: Exception | None = None
        self._stream: Any | None = None
        self._queue: _BoundedLatestQueue | None = None
        self._reader: threading.Thread | None = None
        self._worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._active_sample_rate: int | None = None
        self._active_channels: int | None = None
        self._active_blocksize: int | None = None
        self._active_device_index: int | None = None
        self._active_device_name: str | None = None
        self._active_hostapi_name: str | None = None
        self._active_latency: float | None = None
        self._active_capture_mode: Literal["read", "callback"] | None = None
        self._last_dropped_blocks = 0
        self._last_input_overflows = 0
        self._last_release_result: ReleaseResult | None = None

    def _threads_stopped_locked(self) -> bool:
        worker_dead = self._worker is None or not self._worker.is_alive()
        reader_dead = self._reader is None or not self._reader.is_alive()
        return worker_dead and reader_dead

    def _build_release_result_locked(
        self,
        *,
        timeout_error: Exception | None = None,
    ) -> ReleaseResult:
        dropped = (
            self._queue.dropped_blocks
            if self._queue is not None
            else self._last_dropped_blocks
        )
        overflows = (
            self._queue.input_overflows
            if self._queue is not None
            else self._last_input_overflows
        )
        worker_stopped = self._threads_stopped_locked()
        stream_closed = (
            self._stream_closed_confirmed
            and self._stream is None
            and not self._stream_releasing
        )
        released = (
            self._state == "stopped"
            and stream_closed
            and worker_stopped
            and self._stream_close_error is None
        )
        error = (
            self._stream_close_error
            if self._stream_close_error is not None
            else timeout_error
        )
        return ReleaseResult(
            released=released,
            stream_closed=stream_closed,
            worker_stopped=worker_stopped,
            state=self._state,
            dropped_blocks=dropped,
            input_overflows=overflows,
            error=error,
        )

    def _reconcile_stopped_locked(self) -> None:
        """Transition stopping -> stopped or release_failed once cleanup finishes."""
        if self._worker is not None and not self._worker.is_alive():
            self._worker = None
        if self._reader is not None and not self._reader.is_alive():
            self._reader = None

        if (
            self._state == "stopping"
            and not self._stream_releasing
            and self._threads_stopped_locked()
        ):
            if self._stream_closed_confirmed and self._stream_close_error is None:
                self._state = "stopped"
            else:
                self._state = "release_failed"
            self._last_release_result = self._build_release_result_locked()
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
    def device_released(self) -> bool:
        """True iff no stream is open, prior stream close was confirmed, and no threads run."""
        with self._lock:
            self._reconcile_stopped_locked()
            return (
                self._state == "stopped"
                and self._stream is None
                and not self._stream_releasing
                and self._stream_closed_confirmed
                and self._stream_close_error is None
                and self._threads_stopped_locked()
            )

    @property
    def last_release_result(self) -> ReleaseResult | None:
        with self._lock:
            self._reconcile_stopped_locked()
            return self._last_release_result

    @property
    def dropped_blocks(self) -> int:
        """Raw audio blocks dropped because the internal queue was full."""
        with self._lock:
            if self._queue is not None:
                return self._queue.dropped_blocks
            return self._last_dropped_blocks

    @property
    def input_overflows(self) -> int:
        """Number of blocks where PortAudio reported input_overflow."""
        with self._lock:
            if self._queue is not None:
                return self._queue.input_overflows
            return self._last_input_overflows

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

    @property
    def active_device_index(self) -> int | None:
        with self._lock:
            return self._active_device_index

    @property
    def active_device_name(self) -> str | None:
        with self._lock:
            return self._active_device_name

    @property
    def active_hostapi_name(self) -> str | None:
        with self._lock:
            return self._active_hostapi_name

    @property
    def active_latency(self) -> float | None:
        with self._lock:
            return self._active_latency

    @property
    def active_capture_mode(self) -> Literal["read", "callback"] | None:
        with self._lock:
            return self._active_capture_mode

    def _effective_capture_mode(
        self,
        hostapi_name: str | None = None,
    ) -> Literal["read", "callback"]:
        if self._requested_capture_mode == "auto":
            if self._stream_factory is not None:
                return "callback"
            if hostapi_name:
                lower = hostapi_name.lower()
                if any(token in lower for token in _CALLBACK_ONLY_HOSTAPI_TOKENS):
                    return "callback"
            return "read"
        return self._requested_capture_mode

    def _select_mode_for_device(
        self,
        device_info: dict[str, Any] | None,
    ) -> Literal["read", "callback"]:
        hostapi_name = (
            str(device_info.get("hostapi_name", ""))
            if device_info is not None
            else (self._hostapi or "")
        )
        return self._effective_capture_mode(hostapi_name or None)

    def _open_and_start_stream(
        self,
        *,
        device: int | str | None,
        device_info: dict[str, Any] | None,
        mode: Literal["read", "callback"],
        raw_queue: _BoundedLatestQueue,
    ) -> tuple[Any, int, int, int, float | None]:
        if self._stream_factory is None:
            sample_rate, channels = _resolve_stream_config(
                device,
                self._requested_sample_rate,
                self._requested_channels,
                prefer_native_samplerate=self._prefer_native_samplerate,
            )
        else:
            sample_rate = self._requested_sample_rate or SAMPLE_RATE_HZ
            channels = self._requested_channels

        read_or_blocksize = (
            self._requested_blocksize
            if self._requested_blocksize is not None
            else max(1, int(round(sample_rate * DEFAULT_BLOCK_DURATION_S)))
        )

        stream_factory = self._stream_factory or sd.InputStream
        stream_kwargs: dict[str, Any] = {
            "samplerate": sample_rate,
            "device": device,
            "channels": channels,
            "dtype": "float32",
        }

        if self._stream_factory is None:
            stream_kwargs["latency"] = _resolve_latency(
                self._requested_latency,
                device_info,
            )
        elif self._requested_latency is not None:
            stream_kwargs["latency"] = self._requested_latency

        if mode == "callback":
            stream_kwargs["blocksize"] = (
                self._requested_blocksize
                if self._requested_blocksize is not None
                else (0 if self._stream_factory is None else read_or_blocksize)
            )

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

            stream_kwargs["callback"] = _audio_callback
        else:
            # In blocking read mode, letting PortAudio pick its optimal hardware
            # period size (blocksize=0) while reading fixed frames avoids extra
            # host re-blocking on Windows MME/WASAPI.
            stream_kwargs["blocksize"] = (
                self._requested_blocksize
                if self._requested_blocksize is not None
                else 0
            )

        stream = stream_factory(**stream_kwargs)
        stream_started = False
        try:
            stream.start()
            stream_started = True
            actual_latency_raw = getattr(stream, "latency", None)
            actual_latency = (
                float(actual_latency_raw)
                if isinstance(actual_latency_raw, (int, float))
                and not isinstance(actual_latency_raw, bool)
                and math.isfinite(float(actual_latency_raw))
                else None
            )
        except Exception as start_exc:
            rollback_error = self._close_stream_strict(stream, started=stream_started)
            if rollback_error is not None:
                raise _StreamStartRollbackError(
                    original=start_exc,
                    rollback_error=rollback_error,
                    stream=stream,
                ) from start_exc
            raise

        return stream, sample_rate, channels, read_or_blocksize, actual_latency

    @staticmethod
    def _close_stream_strict(stream: Any, *, started: bool) -> Exception | None:
        if started and not _is_stream_stopped(stream) and hasattr(stream, "stop"):
            try:
                _call_stream_method_strict(stream, "stop")
            except Exception as exc:
                if _is_stream_already_stopped_error(exc):
                    logger.debug(
                        "Audio stream was already stopped before close: %s",
                        exc,
                    )
                else:
                    logger.warning(
                        "Error stopping audio stream before close: %s",
                        exc,
                    )
        try:
            _call_stream_method_strict(stream, "close")
        except Exception as exc:
            logger.warning("Error closing audio stream: %s", exc)
            return exc
        return None

    def _release_stream_sync(
        self,
        *,
        stream: Any | None,
        raw_queue: _BoundedLatestQueue | None,
        reader: threading.Thread | None,
        deadline: float,
    ) -> None:
        close_error: Exception | None = None
        stream_closed = False
        try:
            reader_alive = False
            aborted_ok = False
            abort_error: Exception | None = None
            if reader is not None and reader is not threading.current_thread():
                # Reserve a small margin before the caller's stop_timeout deadline
                # so non-hanging abort() + reader timeout finalizes state cleanly
                # before stop() returns.
                join_margin = min(0.015, self._stop_timeout * 0.2)
                reader_deadline = max(time.monotonic(), deadline - join_margin)
                # Let the reader finish its current short read() cleanly to avoid
                # racing Pa_ReadStream against Pa_StopStream/Pa_CloseStream.
                remaining = max(0.0, reader_deadline - time.monotonic())
                grace = min(0.5, remaining * 0.5)
                if grace > 0:
                    reader.join(timeout=grace)
                if reader.is_alive():
                    abort_started_at = time.monotonic()
                    if stream is not None:
                        try:
                            if hasattr(stream, "abort"):
                                _call_stream_method_strict(stream, "abort")
                            elif hasattr(stream, "stop"):
                                _call_stream_method_strict(stream, "stop")
                            aborted_ok = True
                        except Exception as exc:
                            if _is_stream_already_stopped_error(exc):
                                aborted_ok = True
                                logger.debug(
                                    "Audio stream was already stopped during abort: %s",
                                    exc,
                                )
                            else:
                                abort_error = exc
                                logger.warning("Error aborting audio stream: %s", exc)
                    abort_finished_at = time.monotonic()
                    remaining = max(0.0, reader_deadline - abort_finished_at)
                    if (
                        remaining <= 0
                        and abort_finished_at > deadline
                        and abort_started_at < deadline
                    ):
                        # Native abort() itself overran the caller's deadline; give
                        # the reader a brief window to unwind now that abort() returned.
                        remaining = min(0.2, self._stop_timeout)
                    if remaining > 0:
                        reader.join(timeout=remaining)
                reader_alive = reader.is_alive()

            if reader_alive:
                stream_closed = False
                close_error = abort_error or TimeoutError(
                    "Audio reader thread did not exit before stream release timeout."
                )
                logger.warning(
                    "Skipping stream.close() because audio reader thread is still active."
                )
            elif stream is None:
                stream_closed = True
            else:
                err = self._close_stream_strict(stream, started=not aborted_ok)
                if err is not None:
                    close_error = err
                    stream_closed = False
                else:
                    stream_closed = True
        except Exception as exc:
            stream_closed = False
            if close_error is None:
                close_error = exc
            logger.warning("Unexpected error releasing audio stream: %s", exc)
        finally:
            if raw_queue is not None:
                try:
                    with self._lock:
                        self._last_dropped_blocks = max(
                            self._last_dropped_blocks, raw_queue.dropped_blocks
                        )
                        self._last_input_overflows = max(
                            self._last_input_overflows, raw_queue.input_overflows
                        )
                    raw_queue.close()
                except Exception as exc:
                    logger.warning(
                        "Error closing raw audio queue during release: %s",
                        exc,
                    )
            with self._lock:
                if reader is not None and self._reader is reader and not reader.is_alive():
                    self._reader = None
                self._stream = stream if (not stream_closed and stream is not None) else None
                self._stream_closed_confirmed = stream_closed
                self._stream_close_error = close_error
                self._stream_releasing = False
                self._reconcile_stopped_locked()
                self._state_cond.notify_all()

    def _mark_stream_release_spawn_failed_locked(
        self,
        *,
        stream: Any | None,
        raw_queue: _BoundedLatestQueue | None,
        error: Exception,
    ) -> None:
        if raw_queue is not None:
            self._last_dropped_blocks = max(
                self._last_dropped_blocks, raw_queue.dropped_blocks
            )
            self._last_input_overflows = max(
                self._last_input_overflows, raw_queue.input_overflows
            )
        if stream is not None:
            self._stream = stream
        self._stream_closed_confirmed = False
        self._stream_close_error = error
        self._stream_releasing = False
        self._reconcile_stopped_locked()
        self._state_cond.notify_all()

    def _spawn_stream_release(
        self,
        *,
        stream: Any | None,
        raw_queue: _BoundedLatestQueue | None,
        reader: threading.Thread | None,
        deadline: float,
    ) -> None:
        try:
            release_thread = threading.Thread(
                target=self._release_stream_sync,
                kwargs={
                    "stream": stream,
                    "raw_queue": raw_queue,
                    "reader": reader,
                    "deadline": deadline,
                },
                name="soundguard-audio-release",
                daemon=True,
            )
            release_thread.start()
        except Exception as exc:
            # Never fall back to synchronous stream.abort()/close(), which could
            # block past stop_timeout. Report unconfirmed release and retain
            # device ownership instead.
            logger.warning(
                "Failed to start audio stream release thread; "
                "leaving device release unconfirmed: %s",
                exc,
            )
            if raw_queue is not None:
                try:
                    raw_queue.close()
                except Exception:
                    pass
            with self._lock:
                self._mark_stream_release_spawn_failed_locked(
                    stream=stream,
                    raw_queue=raw_queue,
                    error=exc,
                )

    def start(
        self,
        on_chunk: Callable[[AudioChunk], None],
        *,
        on_gap: Callable[[], None] | None = None,
    ) -> None:
        """Start capturing microphone audio and emitting AudioChunk windows."""
        if not callable(on_chunk):
            raise TypeError("on_chunk must be callable.")
        if on_gap is not None and not callable(on_gap):
            raise TypeError("on_gap must be callable or None.")

        effective_on_gap = on_gap if on_gap is not None else self._on_gap

        with self._lock:
            self._reconcile_stopped_locked()
            if self._state in ("running", "starting"):
                return
            if self._state == "stopping":
                raise RuntimeError(
                    "AudioCapture is currently stopping; wait until cleanup "
                    "completes before starting again."
                )
            if self._state == "release_failed":
                raise RuntimeError(
                    "AudioCapture failed to confirm release of the previous audio "
                    "stream and cannot restart safely."
                )

            self._state = "starting"
            self._stream_closed_confirmed = False
            self._stream_close_error = None

            try:
                resolved_device: int | str | None = self._device
                device_info: dict[str, Any] | None = None
                used_wasapi_auto = False

                if self._stream_factory is None:
                    resolved_device, device_info, used_wasapi_auto = resolve_input_device(
                        self._device,
                        hostapi=self._hostapi,
                    )

                mode = self._select_mode_for_device(device_info)
                raw_queue = _BoundedLatestQueue(self._queue_maxsize)
                stop_event = threading.Event()

                try:
                    (
                        stream,
                        sample_rate,
                        channels,
                        blocksize,
                        actual_latency,
                    ) = self._open_and_start_stream(
                        device=resolved_device,
                        device_info=device_info,
                        mode=mode,
                        raw_queue=raw_queue,
                    )
                except _StreamStartRollbackError:
                    raise
                except Exception as first_exc:
                    if not used_wasapi_auto:
                        raise
                    logger.warning(
                        "Auto-selected Windows WASAPI device (%r) failed to start (%s); "
                        "falling back to system default input device.",
                        resolved_device,
                        first_exc,
                    )
                    resolved_device, device_info, _ = resolve_input_device(
                        None,
                        hostapi=None,
                        prefer_wasapi_on_windows=False,
                    )
                    mode = self._select_mode_for_device(device_info)
                    (
                        stream,
                        sample_rate,
                        channels,
                        blocksize,
                        actual_latency,
                    ) = self._open_and_start_stream(
                        device=resolved_device,
                        device_info=device_info,
                        mode=mode,
                        raw_queue=raw_queue,
                    )

                worker: threading.Thread | None = None
                reader: threading.Thread | None = None
                worker_started = False
                reader_started = False
                try:
                    worker = threading.Thread(
                        target=self._worker_loop,
                        args=(raw_queue, stop_event, sample_rate, on_chunk, effective_on_gap),
                        name="soundguard-audio-worker",
                        daemon=True,
                    )
                    if mode == "read":
                        reader = threading.Thread(
                            target=self._reader_loop,
                            args=(stream, raw_queue, stop_event, sample_rate, blocksize),
                            name="soundguard-audio-reader",
                            daemon=True,
                        )

                    self._stream = stream
                    self._queue = raw_queue
                    self._stop_event = stop_event
                    self._worker = worker
                    self._reader = reader
                    self._active_sample_rate = sample_rate
                    self._active_channels = channels
                    self._active_blocksize = blocksize
                    self._active_device_index = (
                        int(device_info["index"])
                        if device_info is not None
                        else (resolved_device if isinstance(resolved_device, int) else None)
                    )
                    self._active_device_name = (
                        str(device_info["name"]) if device_info is not None else None
                    )
                    self._active_hostapi_name = (
                        str(device_info["hostapi_name"]) if device_info is not None else None
                    )
                    self._active_latency = actual_latency
                    self._active_capture_mode = mode
                    self._last_dropped_blocks = 0
                    self._last_input_overflows = 0
                    self._last_release_result = None
                    self._state = "running"

                    worker.start()
                    worker_started = True
                    if reader is not None:
                        reader.start()
                        reader_started = True

                    logger.info(
                        "AudioCapture started (mode=%s, device=%r, hostapi=%r, sr=%d, ch=%d, blocksize=%d, latency=%s).",
                        mode,
                        self._active_device_name or resolved_device,
                        self._active_hostapi_name,
                        sample_rate,
                        channels,
                        blocksize,
                        f"{actual_latency:.4f}s" if actual_latency is not None else "n/a",
                    )
                except Exception as start_exc:
                    rollback_deadline = time.monotonic() + self._stop_timeout
                    stop_event.set()
                    raw_queue.close()

                    self._stream = None
                    self._queue = None
                    self._worker = worker if worker_started else None
                    self._reader = reader if reader_started else None
                    self._active_sample_rate = None
                    self._active_channels = None
                    self._active_blocksize = None
                    self._active_device_index = None
                    self._active_device_name = None
                    self._active_hostapi_name = None
                    self._active_latency = None
                    self._active_capture_mode = None
                    self._state = "stopping"
                    self._stream_releasing = True
                    self._stream_closed_confirmed = False
                    self._stream_close_error = None

                    try:
                        release_thread = threading.Thread(
                            target=self._release_stream_sync,
                            kwargs={
                                "stream": stream,
                                "raw_queue": raw_queue,
                                "reader": reader if reader_started else None,
                                "deadline": rollback_deadline,
                            },
                            name="soundguard-audio-release",
                            daemon=True,
                        )
                        release_thread.start()
                    except Exception as spawn_exc:
                        logger.warning(
                            "Failed to start rollback stream release thread; "
                            "leaving device release unconfirmed: %s",
                            spawn_exc,
                        )
                        self._mark_stream_release_spawn_failed_locked(
                            stream=stream,
                            raw_queue=raw_queue,
                            error=spawn_exc,
                        )

                    self._reconcile_stopped_locked()
                    while self._stream_releasing or not self._threads_stopped_locked():
                        remaining = rollback_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._state_cond.wait(timeout=remaining)
                        self._reconcile_stopped_locked()

                    self._reconcile_stopped_locked()
                    if self._state == "stopped":
                        raise

                    timeout_err: Exception | None = None
                    if self._state == "stopping" and self._stream_close_error is None:
                        timeout_err = TimeoutError(
                            "Timed out waiting for audio stream release during start rollback."
                        )
                    release_result = self._build_release_result_locked(
                        timeout_error=timeout_err
                    )
                    self._last_release_result = release_result
                    self._state_cond.notify_all()
                    detail = (
                        str(release_result.error)
                        if release_result.error is not None
                        else "background thread still alive"
                    )
                    raise AudioDeviceReleaseError(
                        f"AudioCapture failed to start ({start_exc}) and could not "
                        f"confirm stream release ({detail}).",
                        release_result=release_result,
                    ) from start_exc
            except AudioDeviceReleaseError:
                raise
            except _StreamStartRollbackError as exc:
                self._stream = exc.stream
                self._queue = None
                self._worker = None
                self._reader = None
                self._stream_closed_confirmed = False
                self._stream_close_error = exc.rollback_error
                self._state = "release_failed"
                release_result = self._build_release_result_locked()
                self._last_release_result = release_result
                self._state_cond.notify_all()
                raise AudioDeviceReleaseError(
                    f"AudioCapture failed to start ({exc.original}) and could not "
                    f"confirm stream release ({exc.rollback_error}).",
                    release_result=release_result,
                ) from (exc.original or exc.rollback_error)
            except Exception:
                self._stream = None
                self._queue = None
                self._worker = None
                self._reader = None
                self._stream_closed_confirmed = True
                self._stream_close_error = None
                self._state = "stopped"
                self._last_release_result = self._build_release_result_locked()
                self._state_cond.notify_all()
                raise

    def stop(self) -> ReleaseResult:
        """Stop capture, join background threads, release the device, and return ReleaseResult."""
        deadline = time.monotonic() + self._stop_timeout
        owns_stream_release = False
        stream: Any | None = None
        raw_queue: _BoundedLatestQueue | None = None
        reader: threading.Thread | None = None
        worker: threading.Thread | None = None

        with self._lock:
            self._reconcile_stopped_locked()
            if self._state in ("stopped", "release_failed"):
                result = self._build_release_result_locked()
                self._last_release_result = result
                return result

            if self._state == "running":
                self._state = "stopping"
                self._stream_releasing = True
                self._stream_closed_confirmed = False
                self._stream_close_error = None
                owns_stream_release = True
                stream = self._stream
                raw_queue = self._queue
                reader = self._reader
                worker = self._worker
                stop_event = self._stop_event

                self._stream = None
                if raw_queue is not None:
                    self._last_dropped_blocks = raw_queue.dropped_blocks
                    self._last_input_overflows = raw_queue.input_overflows
                self._queue = None
            else:
                stop_event = self._stop_event
                while self._stream_releasing:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._state_cond.wait(timeout=remaining)
                reader = self._reader
                worker = self._worker
                self._reconcile_stopped_locked()
                if self._state in ("stopped", "release_failed"):
                    result = self._build_release_result_locked()
                    self._last_release_result = result
                    return result

        stop_event.set()

        if owns_stream_release:
            if raw_queue is not None:
                raw_queue.close()
            self._spawn_stream_release(
                stream=stream,
                raw_queue=raw_queue,
                reader=reader,
                deadline=deadline,
            )
            with self._lock:
                while self._stream_releasing:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._state_cond.wait(timeout=remaining)
                reader = self._reader
                worker = self._worker

        if reader is not None and reader is not threading.current_thread() and reader.is_alive():
            remaining = max(0.0, deadline - time.monotonic())
            if remaining > 0:
                reader.join(timeout=remaining)

        if worker is not None and worker is not threading.current_thread():
            join_timeout = max(0.0, deadline - time.monotonic())
            if join_timeout > 0:
                worker.join(timeout=join_timeout)

        with self._lock:
            if reader is not None and self._reader is reader and not reader.is_alive():
                self._reader = None
            if worker is not None and self._worker is worker and not worker.is_alive():
                self._worker = None
            self._reconcile_stopped_locked()
            timeout_error: Exception | None = None
            if self._state == "stopping" and self._stream_close_error is None:
                if self._stream_releasing:
                    timeout_error = TimeoutError(
                        "Timed out waiting for audio stream release."
                    )
                elif (
                    worker is not threading.current_thread()
                    and reader is not threading.current_thread()
                ):
                    timeout_error = TimeoutError(
                        "Timed out waiting for audio capture threads to stop."
                    )
            result = self._build_release_result_locked(timeout_error=timeout_error)
            self._last_release_result = result
            still_stopping = self._state == "stopping"

        if still_stopping and worker is not threading.current_thread():
            logger.warning(
                "AudioCapture cleanup incomplete; retaining 'stopping' state "
                "until stream release and background threads exit."
            )

        return result

    def _reader_loop(
        self,
        stream: Any,
        raw_queue: _BoundedLatestQueue,
        stop_event: threading.Event,
        input_sr: int,
        read_frames: int,
    ) -> None:
        try:
            while not stop_event.is_set():
                try:
                    data, overflowed = stream.read(read_frames)
                except Exception as exc:
                    if stop_event.is_set():
                        return
                    logger.exception("Error reading from audio input stream.")
                    self._report_error(exc)
                    return

                if stop_event.is_set():
                    return

                arr = np.array(data, dtype=np.float32, copy=True)
                frames = int(arr.shape[0]) if arr.ndim >= 1 else 0
                if frames == 0:
                    continue

                queued_frames = 0
                try:
                    avail = getattr(stream, "read_available", 0)
                    if isinstance(avail, int) and avail > 0:
                        queued_frames = avail
                except Exception:
                    queued_frames = 0

                block_duration = timedelta(seconds=(frames + queued_frames) / input_sr)
                captured_at = datetime.now(UTC) - block_duration
                raw_block = _RawAudioBlock(
                    samples=arr,
                    captured_at=captured_at,
                    overflowed=bool(overflowed),
                )
                raw_queue.put_latest(raw_block)
        finally:
            with self._lock:
                if self._reader is threading.current_thread():
                    self._reader = None
                    self._reconcile_stopped_locked()

    def _worker_loop(
        self,
        raw_queue: _BoundedLatestQueue,
        stop_event: threading.Event,
        input_sr: int,
        on_chunk: Callable[[AudioChunk], None],
        on_gap: Callable[[], None] | None,
    ) -> None:
        resampler = StreamingResampler(
            orig_sr=input_sr,
            target_sr=SAMPLE_RATE_HZ,
            res_type=self._res_type,
        )
        window_buffer = AudioWindowBuffer()
        try:
            while not stop_event.is_set():
                block, had_gap, gap_reason = raw_queue.get_with_reason(timeout=0.1)
                if block is None:
                    continue

                if had_gap:
                    logger.warning(
                        "Audio gap detected (%s); resetting resampler and overlap buffer.",
                        gap_reason,
                    )
                    resampler.reset()
                    window_buffer.reset()
                    if not stop_event.is_set():
                        self._report_gap(on_gap)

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
                    if not stop_event.is_set():
                        self._report_gap(on_gap)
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
                    self._reconcile_stopped_locked()

    def _report_gap(self, on_gap: Callable[[], None] | None) -> None:
        if on_gap is not None:
            try:
                on_gap()
            except Exception as exc:
                logger.exception("Unhandled error inside on_gap callback.")
                self._report_error(exc)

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


class _StreamStartRollbackError(Exception):
    """Internal wrapper carrying a failed rollback exception from stream.start()."""

    def __init__(
        self,
        *,
        original: Exception | None,
        rollback_error: Exception,
        stream: Any | None = None,
    ) -> None:
        super().__init__(str(rollback_error))
        self.original = original
        self.rollback_error = rollback_error
        self.stream = stream


_default_capture_lock = threading.Lock()
_default_capture = AudioCapture()


def start_capture(
    on_chunk: Callable[[AudioChunk], None],
    *,
    on_gap: Callable[[], None] | None = None,
    on_error: Callable[[Exception], None] | None = None,
    device: int | str | None = None,
    hostapi: str | None = None,
    input_sample_rate: int | None = None,
    latency: LatencySetting | None = None,
    capture_mode: CaptureMode | None = None,
) -> None:
    """Start microphone capture using the module-level default AudioCapture.

    When device or stream configuration overrides are supplied, configures a
    fresh default ``AudioCapture`` instance (requiring the current capture to
    be stopped first).
    """
    global _default_capture
    has_overrides = any(
        value is not None
        for value in (
            on_error,
            device,
            hostapi,
            input_sample_rate,
            latency,
            capture_mode,
        )
    )
    with _default_capture_lock:
        if has_overrides:
            if _default_capture.state != "stopped":
                raise RuntimeError(
                    f"Cannot reconfigure default capture while state is '{_default_capture.state}'; "
                    "call stop_capture() first."
                )
            _default_capture = AudioCapture(
                device=device,
                hostapi=hostapi,
                input_sample_rate=input_sample_rate,
                latency=latency,
                capture_mode=capture_mode,
                on_gap=on_gap,
                on_error=on_error,
            )
            _default_capture.start(on_chunk)
        else:
            _default_capture.start(on_chunk, on_gap=on_gap)


def stop_capture() -> ReleaseResult:
    """Stop microphone capture, release the audio device, and return ReleaseResult."""
    with _default_capture_lock:
        capture = _default_capture
    return capture.stop()


def get_dropped_blocks() -> int:
    """Return raw-queue dropped blocks for the default capture instance."""
    with _default_capture_lock:
        capture = _default_capture
    return capture.dropped_blocks


def get_input_overflows() -> int:
    """Return PortAudio input_overflow count for the default capture instance."""
    with _default_capture_lock:
        capture = _default_capture
    return capture.input_overflows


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


# ---------------------------------------------------------------------------
# Diagnostic CLI for evaluating Host API / sample rate / capture mode combos
# ---------------------------------------------------------------------------


def _run_gil_stress_worker(stop_evt: threading.Event) -> None:
    """Simulate Python-level GIL contention (e.g. Streamlit/Plotly/TF glue)."""
    while not stop_evt.is_set():
        acc = 0
        for i in range(250_000):
            acc += i * i
        del acc
        time.sleep(0.01)


def diagnose_audio_inputs(
    *,
    duration_s: float = 4.0,
    device: int | str | None = None,
    hostapi: str | None = None,
    gil_stress: bool = False,
) -> list[dict[str, Any]]:
    """Run short capture trials across capture modes and sample rates for diagnostics."""
    targets: list[tuple[int | str | None, str | None]] = []
    if device is not None or hostapi is not None:
        targets.append((device, hostapi))
    else:
        seen_apis: set[str] = set()
        for item in list_input_devices():
            api_name = item["hostapi_name"]
            if api_name and api_name not in seen_apis:
                seen_apis.add(api_name)
                targets.append((None, api_name))
        if not targets:
            targets.append((None, None))

    trials: list[dict[str, Any]] = []
    for target_device, target_hostapi in targets:
        for mode in ("callback", "read"):
            for req_sr in (None, SAMPLE_RATE_HZ):
                chunks = 0
                gaps = 0
                errors: list[str] = []

                def _on_chunk(_: AudioChunk) -> None:
                    nonlocal chunks
                    chunks += 1

                def _on_gap() -> None:
                    nonlocal gaps
                    gaps += 1

                def _on_error(exc: Exception) -> None:
                    errors.append(str(exc))

                stress_stop = threading.Event()
                stress_threads: list[threading.Thread] = []
                if gil_stress:
                    for idx in range(2):
                        t = threading.Thread(
                            target=_run_gil_stress_worker,
                            args=(stress_stop,),
                            name=f"soundguard-gil-stress-{idx}",
                            daemon=True,
                        )
                        t.start()
                        stress_threads.append(t)

                cap = AudioCapture(
                    device=target_device,
                    hostapi=target_hostapi,
                    input_sample_rate=req_sr,
                    capture_mode=mode,  # type: ignore[arg-type]
                    on_gap=_on_gap,
                    on_error=_on_error,
                )
                row: dict[str, Any] = {
                    "hostapi": target_hostapi or "(default)",
                    "device": target_device,
                    "mode": mode,
                    "requested_sr": req_sr or "native",
                }
                try:
                    cap.start(_on_chunk)
                    time.sleep(duration_s)
                    release = cap.stop()
                    all_errors = list(errors)
                    if release.error is not None:
                        all_errors.append(str(release.error))
                    row.update(
                        {
                            "hostapi": cap.active_hostapi_name or row["hostapi"],
                            "device": cap.active_device_name or cap.active_device_index,
                            "actual_sr": cap.input_sample_rate,
                            "channels": cap.channels,
                            "latency_s": cap.active_latency,
                            "chunks": chunks,
                            "gaps": gaps,
                            "input_overflows": release.input_overflows,
                            "dropped_blocks": release.dropped_blocks,
                            "released": release.released,
                            "error": "; ".join(all_errors) if all_errors else None,
                        }
                    )
                except Exception as exc:
                    release = cap.stop()
                    all_errors = [str(exc)]
                    if release.error is not None and str(release.error) != str(exc):
                        all_errors.append(str(release.error))
                    row.update(
                        {
                            "actual_sr": None,
                            "channels": None,
                            "latency_s": None,
                            "chunks": chunks,
                            "gaps": gaps,
                            "input_overflows": release.input_overflows,
                            "dropped_blocks": release.dropped_blocks,
                            "released": release.released,
                            "error": "; ".join(all_errors),
                        }
                    )
                finally:
                    stress_stop.set()
                    for t in stress_threads:
                        t.join(timeout=1.0)
                trials.append(row)
    return trials


def _sanitize_for_stream(text: str, stream: Any) -> str:
    """Ensure text can be encoded by stream's encoding (e.g. Windows cp950)."""
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        text.encode(encoding)
        return text
    except UnicodeEncodeError:
        return text.encode(encoding, errors="replace").decode(
            encoding, errors="replace"
        )
    except LookupError:
        return text.encode("ascii", errors="replace").decode("ascii")


def _safe_print(text: str, *, stream: Any | None = None) -> None:
    out = sys.stdout if stream is None else stream
    print(_sanitize_for_stream(text, out), file=out)


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m soundguard.audio",
        description="Inspect SoundGuard audio devices and diagnose PortAudio overflows.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List all available audio input devices with Host API metadata.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Benchmark capture modes and Host APIs for PortAudio input_overflow.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Seconds per trial in --diagnose mode (default: 4.0).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional input device index or name substring.",
    )
    parser.add_argument(
        "--hostapi",
        default=None,
        help="Optional Host API filter (e.g. WASAPI, MME, DirectSound).",
    )
    parser.add_argument(
        "--gil-stress",
        action="store_true",
        help="Add background Python GIL contention during --diagnose.",
    )
    args = parser.parse_args(argv)

    parsed_device = _parse_env_device(args.device)

    if args.list_devices or not args.diagnose:
        devices = list_input_devices(hostapi=args.hostapi)
        if not devices:
            _safe_print("No matching input devices found.")
        for item in devices:
            marker = " [default]" if item["is_default"] else ""
            _safe_print(
                f"[{item['index']:>2}] {item['name']} | {item['hostapi_name']} | "
                f"ch={item['max_input_channels']} | sr={int(item['default_samplerate'])} Hz | "
                f"lat={item['default_low_input_latency']:.3f}s..{item['default_high_input_latency']:.3f}s"
                f"{marker}"
            )
        if not args.diagnose:
            return 0

    if args.diagnose:
        _safe_print(
            f"\nRunning diagnostics (duration={args.duration}s, gil_stress={args.gil_stress})..."
        )
        rows = diagnose_audio_inputs(
            duration_s=args.duration,
            device=parsed_device,
            hostapi=args.hostapi,
            gil_stress=args.gil_stress,
        )
        for row in rows:
            lat = (
                f"{row['latency_s']:.3f}s"
                if isinstance(row["latency_s"], float)
                else "n/a"
            )
            _safe_print(
                f"mode={row['mode']:<8} | api={row['hostapi']:<18} | sr={str(row['actual_sr']):<6} "
                f"(req={str(row['requested_sr']):<6}) | ch={row['channels']} | lat={lat:<7} | "
                f"chunks={row['chunks']:<3} | gaps={row['gaps']:<3} | "
                f"overflows={row['input_overflows']:<3} | drops={row['dropped_blocks']:<3} | "
                f"released={row['released']} | err={row['error']}"
            )
        if not any(row.get("error") is None and bool(row.get("released")) for row in rows):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
