"""Unit tests for soundguard.classifier using synthetic audio."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from soundguard.classifier import (
    ClassifierConfig,
    SoundClassifier,
    _parse_class_map_csv,
)
from soundguard.contracts import SAMPLE_RATE_HZ, WINDOW_SAMPLES, AudioChunk
from tests.fixtures import mock_audio_chunk


class FakeYamnetModel:
    """模擬 YAMNet 模型，輸出固定形狀 (frames, 521) 的合成類別分數。"""

    def __init__(self, class_map_csv: Path, score_profile: dict[int, float]) -> None:
        self._class_map_csv = str(class_map_csv)
        self._score_profile = score_profile
        self.call_count = 0

    def class_map_path(self) -> bytes:
        return self._class_map_csv.encode("utf-8")

    def __call__(self, waveform: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.call_count += 1
        num_frames = 2
        num_classes = 521
        scores = np.zeros((num_frames, num_classes), dtype=np.float32)

        for idx, val in self._score_profile.items():
            if 0 <= idx < num_classes:
                scores[0, idx] = val * 0.7
                scores[1, idx] = val

        embeddings = np.zeros((num_frames, 1024), dtype=np.float32)
        spectrogram = np.zeros((64, 64), dtype=np.float32)
        return scores, embeddings, spectrogram


def _write_sample_class_map(tmp_path: Path) -> Path:
    """建立包含目標類別索引與 MID 的測試用 class_map.csv。"""
    csv_path = tmp_path / "yamnet_class_map.csv"
    rows: list[tuple[int, str, str]] = []
    for i in range(521):
        mid = f"/m/fake_{i:03d}"
        name = f"Class_{i}"
        if i == 302:
            mid, name = "/m/0912c9", "Vehicle horn, car horn, honking"
        elif i == 393:
            mid, name = "/m/01y3hg", "Smoke detector, smoke alarm"
        elif i == 437:
            mid, name = "/m/07rn7sz", "Shatter"
        rows.append((i, mid, name))

    lines = ["index,mid,display_name"]
    for idx, mid, name in rows:
        lines.append(f'{idx},{mid},"{name}"')

    csv_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path


def _make_synthetic_tone_chunk(
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
    chunk_id: str = "syn-tone-001",
) -> AudioChunk:
    """產生合成正弦波 AudioChunk（16 kHz, 15600 樣本, float32）。"""
    t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / np.float32(SAMPLE_RATE_HZ)
    samples = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return {
        "chunk_id": chunk_id,
        "captured_at": datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": samples,
    }


def test_silence_returns_empty_predictions(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, score_profile={})

    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )
    clf.load_model()
    result = clf.classify(mock_audio_chunk())

    assert result["chunk_id"] == "mock-silence-001"
    assert result["predictions"] == []
    assert fake_model.call_count == 1


def test_maps_target_classes_and_sorts_descending(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(
        csv_path,
        score_profile={
            302: 0.45,  # car_horn
            393: 0.91,  # smoke_alarm
            437: 0.72,  # glass_break
        },
    )

    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )
    chunk = _make_synthetic_tone_chunk(freq_hz=1000.0, chunk_id="syn-alert-002")
    result = clf.classify(chunk)

    assert result["chunk_id"] == "syn-alert-002"
    assert [p["label_id"] for p in result["predictions"]] == [
        "smoke_alarm",
        "glass_break",
        "car_horn",
    ]
    scores = [p["score"] for p in result["predictions"]]
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores)
    assert pytest.approx(scores[0], rel=1e-6) == 0.91


def test_load_model_is_idempotent(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, score_profile={302: 0.8})

    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )
    clf.load_model()
    clf.load_model()

    assert fake_model.call_count == 0
    _ = clf.classify(mock_audio_chunk())
    _ = clf.classify(mock_audio_chunk())
    assert fake_model.call_count == 2


def test_invalid_samples_shape_raises_value_error(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, score_profile={})
    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )

    bad_chunk: AudioChunk = {
        "chunk_id": "bad-shape",
        "captured_at": datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": np.zeros((2, WINDOW_SAMPLES), dtype=np.float32),
    }

    with pytest.raises(ValueError):
        clf.classify(bad_chunk)


def test_parse_class_map_csv_reads_expected_rows(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    entries = _parse_class_map_csv(csv_path)
    assert len(entries) == 521
    assert entries[302].mid == "/m/0912c9"
    assert entries[393].mid == "/m/01y3hg"
    assert entries[437].mid == "/m/07rn7sz"