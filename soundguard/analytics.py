"""統計與模型評估模組（E）。

- summarize 等函式：把警示事件整理成 pandas 表格，供 UI 的 Plotly 使用。
- evaluate_labels / evaluate_results：計算辨識的精確率、召回率、F1 與混淆矩陣。
- summarize_latency：統計收音到畫面警示的延遲。
- scikit-learn 為開發套件，只在評估函式內才匯入。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from datetime import timedelta, timezone
from typing import Any, get_args

import numpy as np
import pandas as pd

from soundguard.contracts import AlertEvent, AlertLevel, ClassificationResult, LabelId

LABELS: tuple[str, ...] = get_args(LabelId)
LEVELS: tuple[str, ...] = get_args(AlertLevel)  # ordered low -> high

NO_SOUND = "none"
EVALUATION_LABELS: tuple[str, ...] = (*LABELS, NO_SOUND)

TAIWAN_TZ = timezone(timedelta(hours=8))

EVENT_COLUMNS = (
    "event_id",
    "chunk_id",
    "detected_at",
    "detected_at_local",
    "label_id",
    "score",
    "level",
    "mode",
    "status",
    "acknowledged_at",
)


# ---------- 事件統計 ----------
def _count_by(
    events: Iterable[AlertEvent], key: str, order: Sequence[str]
) -> pd.DataFrame:
    counts = dict.fromkeys(order, 0)
    for event in events:
        value = event[key]
        if value in counts:
            counts[value] += 1
    return pd.DataFrame({key: list(counts), "count": list(counts.values())}).astype(
        {"count": "int64"}
    )


def summarize(events: list[AlertEvent]) -> pd.DataFrame:
    """各類別事件數，回傳 label_id、count 兩欄。

    固定依 car_horn、smoke_alarm、glass_break 排列，沒有事件的類別為 0。
    """
    return _count_by(events, "label_id", LABELS)


def summarize_by_level(events: list[AlertEvent]) -> pd.DataFrame:
    """各危險等級事件數（level、count），由低到高。"""
    return _count_by(events, "level", LEVELS)


def summarize_by_mode(events: list[AlertEvent]) -> pd.DataFrame:
    """各情境模式事件數（mode、count）。"""
    return _count_by(events, "mode", ("general", "indoor", "outdoor"))


def summarize_status(events: list[AlertEvent]) -> dict[str, Any]:
    """回傳事件總數、未確認數、已確認數與確認率。"""
    total = len(events)
    acknowledged = sum(1 for e in events if e["status"] == "acknowledged")
    return {
        "total": total,
        "active": total - acknowledged,
        "acknowledged": acknowledged,
        "acknowledged_rate": acknowledged / total if total else 0.0,
    }


def events_to_dataframe(events: list[AlertEvent]) -> pd.DataFrame:
    """事件轉成表格；detected_at 維持 UTC，detected_at_local 為台灣時間（UTC+8）。"""
    rows = []
    for event in events:
        row = dict(event)
        row["detected_at_local"] = event["detected_at"].astimezone(TAIWAN_TZ)
        rows.append(row)
    return pd.DataFrame(rows, columns=list(EVENT_COLUMNS))


# ---------- 模型評估 ----------
def _check_score(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return value


def top_label(result: ClassificationResult, threshold: float = 0.5) -> str:
    """回傳分數達門檻的最高分類別；沒有達標則回傳 "none"。

    預測的類別必須是專案類別、分數必須在 0～1，否則拋出 ValueError。
    """
    threshold = _check_score(threshold, "threshold")
    if not isinstance(result, dict) or not isinstance(
        result.get("predictions"), (list, tuple)
    ):
        raise ValueError("result must be a dict with a predictions list")

    best_label, best_score = NO_SOUND, -1.0
    for prediction in result["predictions"]:
        if not isinstance(prediction, dict) or not {"label_id", "score"} <= set(
            prediction
        ):
            raise ValueError("each prediction needs label_id and score")
        if prediction["label_id"] not in LABELS:
            raise ValueError(f"unknown prediction label: {prediction['label_id']!r}")
        score = _check_score(prediction["score"], "prediction score")
        if score >= threshold and score > best_score:
            best_label, best_score = prediction["label_id"], score
    return best_label


def evaluate_labels(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> dict[str, Any]:
    """比較預期與預測的類別。

    沒有目標聲音的樣本（如木頭、塑膠破裂聲）請用 "none"，誤報會反映在精確率。
    回傳 dict：accuracy（整體正確率）、report（各類別 precision、recall、f1、support）、
    confusion_matrix（列為預期、欄為預測）。
    """
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    y_true, y_pred = list(y_true), list(y_pred)
    if not y_true:
        raise ValueError("at least one sample is required")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    unknown = (set(y_true) | set(y_pred)) - set(EVALUATION_LABELS)
    if unknown:
        raise ValueError(f"unknown labels: {sorted(unknown)}")

    labels = list(EVALUATION_LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    report = pd.DataFrame(
        {
            "label": labels,
            "precision": precision.astype(float),
            "recall": recall.astype(float),
            "f1": f1.astype(float),
            "support": support.astype("int64"),
        }
    )
    matrix = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=pd.Index(labels, name="expected"),
        columns=pd.Index(labels, name="predicted"),
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "report": report,
        "confusion_matrix": matrix,
    }


def evaluate_results(
    samples: Sequence[tuple[str, ClassificationResult]], threshold: float = 0.5
) -> dict[str, Any]:
    """評估分類器輸出。

    samples 為 (預期類別, ClassificationResult) 清單，預期類別可為 "none"。
    """
    expected = [label for label, _ in samples]
    predicted = [top_label(result, threshold) for _, result in samples]
    return evaluate_labels(expected, predicted)


def summarize_latency(seconds: Sequence[float]) -> dict[str, float]:
    """統計延遲（收音到畫面警示，單位秒）：筆數、平均、中位數、P95、最大值。"""
    try:
        values = np.asarray(
            seconds if isinstance(seconds, np.ndarray) else list(seconds), dtype=float
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("latency values must be a one-dimensional sequence of numbers") from exc
    if values.ndim != 1:
        raise ValueError("latency values must be a one-dimensional sequence")
    if values.size == 0:
        raise ValueError("at least one latency value is required")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("latency values must be finite and non-negative")
    return {
        "count": float(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }