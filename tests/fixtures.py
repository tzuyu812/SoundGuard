"""Synthetic samples and independent model and alert fixtures."""

from datetime import UTC, datetime

import numpy as np

from soundguard.contracts import (
    WINDOW_SAMPLES,
    AlertEvent,
    AudioChunk,
    ClassificationResult,
)


def mock_audio_chunk() -> AudioChunk:
    return {
        "chunk_id": "mock-silence-001",
        "captured_at": datetime(2026, 12, 10, 12, tzinfo=UTC),
        "sample_rate_hz": 16_000,
        "samples": np.zeros(WINDOW_SAMPLES, dtype=np.float32),
    }


def mock_classification() -> ClassificationResult:
    return {
        "chunk_id": "mock-horn-001",
        "predictions": [{"label_id": "car_horn", "score": 0.86}],
    }


def mock_alert_event() -> AlertEvent:
    return {
        "event_id": "mock-event-001",
        "chunk_id": "mock-horn-001",
        "detected_at": datetime(2026, 12, 10, 12, 0, 1, tzinfo=UTC),
        "label_id": "car_horn",
        "score": 0.86,
        "level": "high",
        "mode": "outdoor",
        "status": "active",
        "acknowledged_at": None,
    }
