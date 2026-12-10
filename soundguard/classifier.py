"""YAMNet-based environmental sound classifier for SoundGuard."""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

from soundguard.contracts import (
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    AudioChunk,
    ClassificationResult,
    LabelId,
    Prediction,
)

DEFAULT_YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"

# 專案類別 -> (起始索引, AudioSet MID) 映射表（依 docs/interfaces.md）
TARGET_MAPPINGS: dict[LabelId, tuple[int, str]] = {
    "car_horn": (302, "/m/0912c9"),
    "smoke_alarm": (393, "/m/01y3hg"),
    "glass_break": (437, "/m/07rn7sz"),
}


@dataclass(frozen=True)
class ClassMapEntry:
    index: int
    mid: str
    display_name: str


@dataclass
class ClassifierConfig:
    model_handle_or_path: str | Path = DEFAULT_YAMNET_HANDLE
    local_saved_model_dir: Path | None = None
    class_map_csv_path: Path | None = None
    min_score: float = 0.0
    target_mappings: dict[LabelId, tuple[int, str]] = field(
        default_factory=lambda: dict(TARGET_MAPPINGS)
    )


def _parse_class_map_csv(csv_path: Path) -> list[ClassMapEntry]:
    """解析 YAMNet class map CSV，保留索引、MID 與顯示名稱。"""
    entries: list[ClassMapEntry] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_idx = (row.get("index") or "").strip()
            mid = (row.get("mid") or "").strip()
            display_name = (row.get("display_name") or "").strip()
            if raw_idx.isdigit():
                entries.append(
                    ClassMapEntry(
                        index=int(raw_idx),
                        mid=mid,
                        display_name=display_name,
                    )
                )
    return entries


def _clamp_finite_score(value: float) -> float:
    """確保分數為 [0.0, 1.0] 之間的有限 Python float。"""
    val = float(value)
    if not math.isfinite(val):
        return 0.0
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


class SoundClassifier:
    """封裝 YAMNet 模型載入、推論與專案類別映射。"""

    def __init__(
        self,
        config: ClassifierConfig | None = None,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.config = config or ClassifierConfig()
        self._model_loader = model_loader or self._default_loader
        self._model: Any = None
        self._entries: list[ClassMapEntry] = []
        self._resolved_indices: dict[LabelId, list[int]] = {}

    @staticmethod
    def _default_loader(source: str) -> Any:
        """優先支援本機 SavedModel 目錄，否則透過 TF Hub 載入。"""
        source_path = Path(source)
        if source_path.exists() and source_path.is_dir():
            return tf.saved_model.load(str(source_path))
        return hub.load(source)

    def _resolve_model_source(self) -> str:
        """決定模型來源（本機 SavedModel > 環境變數指定 > 預設 TF Hub）。"""
        if self.config.local_saved_model_dir is not None:
            local_dir = Path(self.config.local_saved_model_dir)
            if local_dir.exists():
                return str(local_dir)

        env_model_dir = os.environ.get("SOUNDGUARD_YAMNET_MODEL_DIR", "").strip()
        if env_model_dir and Path(env_model_dir).exists():
            return env_model_dir

        return str(self.config.model_handle_or_path)

    def _load_entries_from_model(self, model: Any) -> list[ClassMapEntry]:
        """從載入的模型呼叫 class_map_path()（或指定的 CSV）取得類別表。"""
        if self.config.class_map_csv_path is not None:
            csv_path = Path(self.config.class_map_csv_path)
            if csv_path.exists():
                return _parse_class_map_csv(csv_path)

        if hasattr(model, "class_map_path") and callable(model.class_map_path):
            raw_path = model.class_map_path()
            if hasattr(raw_path, "numpy"):
                raw_val = raw_path.numpy()
                path_str = (
                    raw_val.decode("utf-8")
                    if isinstance(raw_val, (bytes, bytearray))
                    else str(raw_val)
                )
            elif isinstance(raw_path, (bytes, bytearray)):
                path_str = raw_path.decode("utf-8")
            else:
                path_str = str(raw_path)

            csv_path = Path(path_str)
            if csv_path.exists():
                return _parse_class_map_csv(csv_path)

        raise FileNotFoundError("無法取得 YAMNet 類別表（class_map_path 不存在或無效）。")

    def _build_index_lookup(self, entries: list[ClassMapEntry]) -> dict[LabelId, list[int]]:
        """依起始索引與 MID 核對並建立各專案類別對應的索引清單。"""
        by_index: dict[int, ClassMapEntry] = {entry.index: entry for entry in entries}
        lookup: dict[LabelId, list[int]] = {}

        for label_id, (expected_idx, expected_mid) in self.config.target_mappings.items():
            matched_indices: list[int] = []

            entry_at_idx = by_index.get(expected_idx)
            if entry_at_idx is not None and entry_at_idx.mid == expected_mid:
                matched_indices.append(entry_at_idx.index)

            for entry in entries:
                if entry.mid == expected_mid and entry.index not in matched_indices:
                    matched_indices.append(entry.index)

            lookup[label_id] = matched_indices

        return lookup

    def load_model(self) -> None:
        """載入 YAMNet 模型與類別表（若已載入則不重複載入）。"""
        if self._model is not None and self._resolved_indices:
            return

        source = self._resolve_model_source()
        model = self._model_loader(source)
        entries = self._load_entries_from_model(model)

        self._model = model
        self._entries = entries
        self._resolved_indices = self._build_index_lookup(entries)

    def _prepare_waveform(self, chunk: AudioChunk) -> tf.Tensor:
        """驗證並將 AudioChunk.samples 轉為 YAMNet 預期的 1D float32 張量。"""
        if chunk["sample_rate_hz"] != SAMPLE_RATE_HZ:
            raise ValueError(
                f"不支援的取樣率 {chunk['sample_rate_hz']}，預期為 {SAMPLE_RATE_HZ}。"
            )

        samples = np.asarray(chunk["samples"], dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError(f"samples 必須為一維陣列，目前維度為 {samples.ndim}。")

        if samples.shape[0] != WINDOW_SAMPLES:
            raise ValueError(
                f"samples 長度必須為 {WINDOW_SAMPLES}，目前為 {samples.shape[0]}。"
            )

        if not np.all(np.isfinite(samples)):
            raise ValueError("samples 包含非有限數值（NaN 或 Inf）。")

        return tf.convert_to_tensor(samples, dtype=tf.float32)

    def _aggregate_frame_scores(self, raw_scores: Any) -> np.ndarray:
        """將 YAMNet 輸出的 (frames, num_classes) 分數彙整為單一類別向量。"""
        scores_np = np.asarray(raw_scores, dtype=np.float32)
        if scores_np.ndim == 0:
            return np.zeros((0,), dtype=np.float32)
        if scores_np.ndim == 1:
            return scores_np
        if scores_np.shape[0] == 0:
            return np.zeros((scores_np.shape[1],), dtype=np.float32)
        return np.max(scores_np, axis=0)

    def classify(self, chunk: AudioChunk) -> ClassificationResult:
        """對單一 AudioChunk 執行推論並回傳符合 ClassificationResult 的結果。"""
        if self._model is None or not self._resolved_indices:
            self.load_model()

        waveform = self._prepare_waveform(chunk)
        outputs = self._model(waveform)

        if isinstance(outputs, (tuple, list)):
            raw_scores = outputs[0]
        else:
            raw_scores = outputs

        if hasattr(raw_scores, "numpy"):
            raw_scores = raw_scores.numpy()

        aggregated = self._aggregate_frame_scores(raw_scores)

        predictions: list[Prediction] = []
        for label_id, indices in self._resolved_indices.items():
            best_score = 0.0
            for idx in indices:
                if 0 <= idx < aggregated.shape[0]:
                    candidate = _clamp_finite_score(float(aggregated[idx]))
                    if candidate > best_score:
                        best_score = candidate

            if best_score > self.config.min_score:
                predictions.append(
                    Prediction(
                        label_id=label_id,
                        score=_clamp_finite_score(best_score),
                    )
                )

        predictions.sort(key=lambda item: item["score"], reverse=True)

        return ClassificationResult(
            chunk_id=chunk["chunk_id"],
            predictions=predictions,
        )


_default_classifier: SoundClassifier | None = None


def _get_default_classifier() -> SoundClassifier:
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = SoundClassifier()
    return _default_classifier


def load_model() -> None:
    """模組層級介面：載入 YAMNet 模型一次。"""
    _get_default_classifier().load_model()


def classify(chunk: AudioChunk) -> ClassificationResult:
    """模組層級介面：對單一 AudioChunk 視窗進行分類。"""
    return _get_default_classifier().classify(chunk)