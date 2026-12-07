"""Shared types at the SoundGuard module boundaries."""

from datetime import datetime
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 15_600
HOP_SAMPLES = 7_680

LabelId = Literal["car_horn", "smoke_alarm", "glass_break"]
AlertLevel = Literal["low", "medium", "high"]
Mode = Literal["general", "indoor", "outdoor"]
AlertStatus = Literal["active", "acknowledged"]


class AudioChunk(TypedDict):
    chunk_id: str
    captured_at: datetime
    sample_rate_hz: Literal[16000]
    samples: NDArray[np.float32]


class Prediction(TypedDict):
    label_id: LabelId
    score: float


class ClassificationResult(TypedDict):
    chunk_id: str
    predictions: list[Prediction]


class AlertEvent(TypedDict):
    event_id: str
    chunk_id: str
    detected_at: datetime
    label_id: LabelId
    score: float
    level: AlertLevel
    mode: Mode
    status: AlertStatus
    acknowledged_at: datetime | None
