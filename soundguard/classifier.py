"""YAMNet-based environmental sound classifier for SoundGuard."""

from __future__ import annotations

import csv
import math
import os
import threading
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
YAMNET_NUM_CLASSES = 521

# 專案類別 -> (預期索引, AudioSet MID) 映射表（依 docs/interfaces.md）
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
    expected_num_classes: int = YAMNET_NUM_CLASSES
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


def _validate_score(value: float) -> float:
    """驗證分數為 [0.0, 1.0] 之間的有限數值，異常時拋出 ValueError。"""
    if isinstance(value, bool):
        raise ValueError("模型輸出分數不可為布林值。")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"模型輸出分數超出合法範圍 [0.0, 1.0]：{val!r}。")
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
        self._load_lock = threading.RLock()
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
        """決定模型來源；若明確指定本機路徑但不存在則直接報錯。"""
        if self.config.local_saved_model_dir is not None:
            local_dir = Path(self.config.local_saved_model_dir)
            if not local_dir.exists() or not local_dir.is_dir():
                raise FileNotFoundError(
                    f"指定的本機模型目錄不存在或不是資料夾：{local_dir}"
                )
            return str(local_dir)

        env_model_dir = os.environ.get("SOUNDGUARD_YAMNET_MODEL_DIR", "").strip()
        if env_model_dir:
            env_path = Path(env_model_dir)
            if not env_path.exists() or not env_path.is_dir():
                raise FileNotFoundError(
                    f"環境變數 SOUNDGUARD_YAMNET_MODEL_DIR 指定的目錄不存在：{env_path}"
                )
            return str(env_path)

        return str(self.config.model_handle_or_path)

    def _extract_model_class_map_path(self, model: Any) -> Path:
        """從模型呼叫 class_map_path() 取得內附類別表路徑。"""
        if not hasattr(model, "class_map_path") or not callable(model.class_map_path):
            raise FileNotFoundError("模型缺少可呼叫的 class_map_path() 方法。")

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

        csv_path = Path(path_str.strip())
        if not path_str.strip() or not csv_path.exists() or not csv_path.is_file():
            raise FileNotFoundError(f"模型內附類別表檔案不存在：{csv_path}")

        return csv_path

    def _build_and_verify_index_lookup(
        self, entries: list[ClassMapEntry], *, source_label: str
    ) -> dict[LabelId, list[int]]:
        """嚴格核對每個必要類別的預期索引與 MID 是否精確配對。"""
        if not entries:
            raise ValueError(f"{source_label} 類別表為空，無法建立類別映射。")

        by_index: dict[int, ClassMapEntry] = {entry.index: entry for entry in entries}
        lookup: dict[LabelId, list[int]] = {}

        for label_id, (expected_idx, expected_mid) in self.config.target_mappings.items():
            entry_at_idx = by_index.get(expected_idx)
            if entry_at_idx is None:
                raise ValueError(
                    f"[{source_label}] 目標類別 {label_id!r} 預期索引 {expected_idx} "
                    f"（MID {expected_mid!r}）不存在於類別表中。"
                )

            if entry_at_idx.mid != expected_mid:
                raise ValueError(
                    f"[{source_label}] 目標類別 {label_id!r} 索引 {expected_idx} 的 MID "
                    f"為 {entry_at_idx.mid!r}，與預期的 {expected_mid!r} 不符。"
                )

            lookup[label_id] = [expected_idx]

        return lookup

    def _load_and_verify_class_mappings(
        self, model: Any
    ) -> tuple[list[ClassMapEntry], dict[LabelId, list[int]]]:
        """優先驗證模型內附類別表；若指定外部 CSV，則一併驗證並比對映射一致性。"""
        model_csv_path = self._extract_model_class_map_path(model)
        model_entries = _parse_class_map_csv(model_csv_path)
        model_lookup = self._build_and_verify_index_lookup(
            model_entries, source_label="模型內附類別表"
        )

        if self.config.class_map_csv_path is None:
            return model_entries, model_lookup

        external_csv_path = Path(self.config.class_map_csv_path)
        if not external_csv_path.exists() or not external_csv_path.is_file():
            raise FileNotFoundError(f"指定的外部類別表 CSV 不存在：{external_csv_path}")

        external_entries = _parse_class_map_csv(external_csv_path)
        external_lookup = self._build_and_verify_index_lookup(
            external_entries, source_label="外部類別表 CSV"
        )

        if external_lookup != model_lookup:
            raise ValueError(
                f"外部類別表 CSV（{external_csv_path}）與模型內附類別表（{model_csv_path}）"
                f"的必要類別映射不一致：外部={external_lookup}，模型={model_lookup}。"
            )

        return external_entries, model_lookup

    def load_model(self) -> None:
        """執行緒安全地載入 YAMNet 模型與類別表；失敗時不保留半成品狀態。"""
        with self._load_lock:
            if self._model is not None and self._resolved_indices:
                return

            try:
                source = self._resolve_model_source()
                model = self._model_loader(source)
                if model is None or not callable(model):
                    raise RuntimeError("載入的模型無效或不可呼叫。")
                entries, resolved = self._load_and_verify_class_mappings(model)
            except Exception:
                self._model = None
                self._entries = []
                self._resolved_indices = {}
                raise

            self._model = model
            self._entries = entries
            self._resolved_indices = resolved

    def _prepare_waveform(self, chunk: AudioChunk) -> tf.Tensor:
        """驗證並將 AudioChunk 轉為 YAMNet 預期的 1D float32 張量。"""
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("chunk_id 必須為非空字串。")

        if chunk["sample_rate_hz"] != SAMPLE_RATE_HZ:
            raise ValueError(
                f"不支援的取樣率 {chunk['sample_rate_hz']}，預期為 {SAMPLE_RATE_HZ}。"
            )

        raw_samples = chunk["samples"]
        samples_arr = np.asarray(raw_samples)
        if samples_arr.dtype != np.float32:
            raise ValueError(
                f"samples 必須為 float32 型別，目前為 {samples_arr.dtype}。"
            )

        if samples_arr.ndim != 1:
            raise ValueError(
                f"samples 必須為一維陣列，目前維度為 {samples_arr.ndim}。"
            )

        if samples_arr.shape[0] != WINDOW_SAMPLES:
            raise ValueError(
                f"samples 長度必須為 {WINDOW_SAMPLES}，目前為 {samples_arr.shape[0]}。"
            )

        if not np.all(np.isfinite(samples_arr)):
            raise ValueError("samples 包含非有限數值（NaN 或 Inf）。")

        if np.any(samples_arr < -1.0) or np.any(samples_arr > 1.0):
            raise ValueError("samples 數值超出合法範圍 [-1.0, 1.0]。")

        return tf.convert_to_tensor(samples_arr, dtype=tf.float32)

    def _extract_and_validate_scores(self, outputs: Any) -> np.ndarray:
        """擷取並嚴格驗證 YAMNet 輸出的 (frames, num_classes) 分數矩陣。"""
        if isinstance(outputs, (tuple, list)):
            if not outputs:
                raise ValueError("模型輸出為空序列，缺少分數矩陣。")
            raw_scores = outputs[0]
        elif isinstance(outputs, dict):
            if "scores" not in outputs:
                raise ValueError("模型輸出字典缺少 'scores' 欄位。")
            raw_scores = outputs["scores"]
        else:
            raw_scores = outputs

        if hasattr(raw_scores, "numpy"):
            raw_scores = raw_scores.numpy()

        scores_arr = np.asarray(raw_scores)
        if scores_arr.ndim != 2:
            raise ValueError(
                f"模型輸出分數必須為二維矩陣 (frames, classes)，目前維度為 {scores_arr.ndim}。"
            )

        num_frames, num_classes = scores_arr.shape
        if num_frames <= 0 or num_classes <= 0:
            raise ValueError(
                f"模型輸出分數維度不可為空，目前形狀為 {scores_arr.shape}。"
            )

        expected_classes = self.config.expected_num_classes
        if expected_classes > 0 and num_classes != expected_classes:
            raise ValueError(
                f"模型輸出類別數為 {num_classes}，與預期的 {expected_classes} 不符。"
            )

        if not np.issubdtype(scores_arr.dtype, np.number) or scores_arr.dtype == np.bool_:
            raise ValueError(f"模型輸出分數型別無效：{scores_arr.dtype}。")

        if not np.all(np.isfinite(scores_arr)):
            raise ValueError("模型輸出分數包含 NaN 或 Inf。")

        if np.any(scores_arr < 0.0) or np.any(scores_arr > 1.0):
            raise ValueError("模型輸出分數超出合法範圍 [0.0, 1.0]。")

        return scores_arr.astype(np.float64, copy=False)

    def _aggregate_frame_scores(self, scores_2d: np.ndarray) -> np.ndarray:
        """將已驗證的 (frames, num_classes) 分數彙整為單一類別向量。"""
        return np.max(scores_2d, axis=0)

    def classify(self, chunk: AudioChunk) -> ClassificationResult:
        """對單一 AudioChunk 執行推論並回傳符合 ClassificationResult 的結果。"""
        waveform = self._prepare_waveform(chunk)

        if self._model is None or not self._resolved_indices:
            self.load_model()

        with self._load_lock:
            model = self._model
            resolved_indices = dict(self._resolved_indices)

        outputs = model(waveform)
        scores_2d = self._extract_and_validate_scores(outputs)
        aggregated = self._aggregate_frame_scores(scores_2d)

        predictions: list[Prediction] = []
        for label_id, indices in resolved_indices.items():
            best_score: float | None = None
            for idx in indices:
                if idx < 0 or idx >= aggregated.shape[0]:
                    raise ValueError(
                        f"類別 {label_id!r} 映射索引 {idx} 超出模型輸出類別數 {aggregated.shape[0]}。"
                    )
                score_val = _validate_score(float(aggregated[idx]))
                if best_score is None or score_val > best_score:
                    best_score = score_val

            if best_score is not None and best_score > self.config.min_score:
                predictions.append(
                    Prediction(
                        label_id=label_id,
                        score=best_score,
                    )
                )

        predictions.sort(key=lambda item: item["score"], reverse=True)

        return ClassificationResult(
            chunk_id=chunk["chunk_id"],
            predictions=predictions,
        )


_default_classifier: SoundClassifier | None = None
_default_classifier_lock = threading.Lock()


def _get_default_classifier() -> SoundClassifier:
    global _default_classifier
    if _default_classifier is None:
        with _default_classifier_lock:
            if _default_classifier is None:
                _default_classifier = SoundClassifier()
    return _default_classifier


def load_model() -> None:
    """模組層級介面：載入 YAMNet 模型一次。"""
    _get_default_classifier().load_model()


def classify(chunk: AudioChunk) -> ClassificationResult:
    """模組層級介面：對單一 AudioChunk 視窗進行分類。"""
    return _get_default_classifier().classify(chunk)