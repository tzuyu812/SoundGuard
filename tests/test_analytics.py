"""統計與模型評估（analytics.py）的測試。"""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from soundguard import analytics
from tests.fixtures import mock_alert_event, mock_classification

T0 = datetime(2026, 12, 10, 12, tzinfo=UTC)


def make_event(n, label="car_horn", level="high", mode="outdoor", status="active"):
    event = mock_alert_event()
    event.update(
        event_id=f"e{n}",
        detected_at=T0 + timedelta(seconds=n),
        label_id=label,
        level=level,
        mode=mode,
        status=status,
        acknowledged_at=T0 if status == "acknowledged" else None,
    )
    return event


def result(**scores):
    predictions = [{"label_id": k, "score": float(v)} for k, v in scores.items()]
    predictions.sort(key=lambda p: p["score"], reverse=True)
    return {"chunk_id": "c", "predictions": predictions}


def test_summarize_counts_with_zero_rows_in_fixed_order():
    events = [
        make_event(1, "glass_break"),
        make_event(2, "car_horn"),
        make_event(3, "glass_break"),
    ]
    df = analytics.summarize(events)
    assert list(df.columns) == ["label_id", "count"]
    assert df.to_dict("records") == [
        {"label_id": "car_horn", "count": 1},
        {"label_id": "smoke_alarm", "count": 0},
        {"label_id": "glass_break", "count": 2},
    ]
    assert df["count"].dtype == "int64"


def test_summarize_empty():
    df = analytics.summarize([])
    assert df["count"].tolist() == [0, 0, 0]


def test_summarize_by_level_and_mode():
    events = [make_event(1, level="low"), make_event(2), make_event(3, mode="indoor")]
    levels = analytics.summarize_by_level(events)
    assert levels["level"].tolist() == ["low", "medium", "high"]
    assert levels["count"].tolist() == [1, 0, 2]
    modes = analytics.summarize_by_mode(events)
    assert dict(zip(modes["mode"], modes["count"])) == {
        "general": 0,
        "indoor": 1,
        "outdoor": 2,
    }


def test_summarize_status():
    events = [make_event(1), make_event(2, status="acknowledged")]
    assert analytics.summarize_status(events) == {
        "total": 2,
        "active": 1,
        "acknowledged": 1,
        "acknowledged_rate": 0.5,
    }
    assert analytics.summarize_status([])["acknowledged_rate"] == 0.0


def test_events_to_dataframe_has_taiwan_time():
    df = analytics.events_to_dataframe([make_event(1)])
    assert list(df.columns) == list(analytics.EVENT_COLUMNS)
    assert df["detected_at_local"][0].hour == 20
    assert df["detected_at_local"][0] == df["detected_at"][0]
    assert analytics.events_to_dataframe([]).empty


def test_top_label():
    assert analytics.top_label(mock_classification()) == "car_horn"
    assert analytics.top_label(mock_classification(), threshold=0.9) == "none"
    assert analytics.top_label({"chunk_id": "c", "predictions": []}) == "none"
    assert analytics.top_label(result(car_horn=0.6, glass_break=0.8)) == "glass_break"
    with pytest.raises(ValueError):
        analytics.top_label(mock_classification(), threshold=2)


def test_evaluate_labels_perfect():
    labels = ["car_horn", "smoke_alarm", "glass_break", "none"]
    out = analytics.evaluate_labels(labels, labels)
    assert out["accuracy"] == 1.0
    assert out["report"]["f1"].tolist() == [1.0] * 4
    assert out["confusion_matrix"].values.trace() == 4


def test_evaluate_labels_counts_false_alarm_and_miss():
    y_true = ["glass_break", "none", "none", "car_horn"]
    y_pred = ["glass_break", "glass_break", "none", "none"]
    out = analytics.evaluate_labels(y_true, y_pred)
    report = out["report"].set_index("label")
    assert report.loc["glass_break", "precision"] == 0.5
    assert report.loc["glass_break", "recall"] == 1.0
    assert report.loc["car_horn", "recall"] == 0.0
    assert report.loc["smoke_alarm", "support"] == 0
    assert out["confusion_matrix"].loc["none", "glass_break"] == 1
    assert out["accuracy"] == 0.5


def test_evaluate_labels_validation():
    with pytest.raises(ValueError):
        analytics.evaluate_labels([], [])
    with pytest.raises(ValueError):
        analytics.evaluate_labels(["none"], ["none", "none"])
    with pytest.raises(ValueError):
        analytics.evaluate_labels(["dog_bark"], ["none"])


def test_evaluate_results_uses_threshold():
    samples = [
        ("car_horn", result(car_horn=0.9)),
        ("smoke_alarm", result(smoke_alarm=0.3)),
        ("none", result()),
    ]
    out = analytics.evaluate_results(samples, threshold=0.5)
    assert isinstance(out["report"], pd.DataFrame)
    assert out["accuracy"] == pytest.approx(2 / 3)
    assert analytics.evaluate_results(samples, threshold=0.2)["accuracy"] == 1.0


def test_summarize_latency():
    out = analytics.summarize_latency([0.5, 1.0, 1.5, 2.0])
    assert out["count"] == 4
    assert out["mean"] == pytest.approx(1.25)
    assert out["median"] == pytest.approx(1.25)
    assert out["max"] == 2.0
    assert out["p95"] == pytest.approx(1.925)
    for bad in ([], [-1.0], [float("nan")]):
        with pytest.raises(ValueError):
            analytics.summarize_latency(bad)


# ---------- 輸入驗證 ----------
def _bad_results():
    ok = {"label_id": "car_horn", "score": 0.9}
    return [
        {"chunk_id": "c", "predictions": [{"label_id": "dog_bark", "score": 0.9}]},
        {"chunk_id": "c", "predictions": [{"label_id": "none", "score": 0.9}]},
        {"chunk_id": "c", "predictions": [{"label_id": "car_horn", "score": 1.5}]},
        {"chunk_id": "c", "predictions": [{"label_id": "car_horn", "score": -0.1}]},
        {"chunk_id": "c", "predictions": [{"label_id": "car_horn", "score": float("nan")}]},
        {"chunk_id": "c", "predictions": [{"label_id": "car_horn", "score": float("inf")}]},
        {"chunk_id": "c", "predictions": [{"label_id": "car_horn", "score": True}]},
        {"chunk_id": "c", "predictions": [{"label_id": "car_horn", "score": "0.9"}]},
        {"chunk_id": "c", "predictions": [{"label_id": "car_horn"}]},
        {"chunk_id": "c", "predictions": [{"score": 0.9}]},
        {"chunk_id": "c", "predictions": ["car_horn"]},
        {"chunk_id": "c", "predictions": [ok, {"label_id": "x", "score": 0.1}]},
        {"chunk_id": "c", "predictions": None},
        {"chunk_id": "c"},
        None,
        "car_horn",
    ]


@pytest.mark.parametrize("bad", _bad_results())
def test_top_label_rejects_invalid_results(bad):
    with pytest.raises(ValueError):
        analytics.top_label(bad)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True, "0.5", None])
def test_top_label_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        analytics.top_label(mock_classification(), threshold=threshold)


def test_top_label_accepts_boundary_scores_and_integers():
    assert analytics.top_label(result(car_horn=1.0), threshold=1.0) == "car_horn"
    assert analytics.top_label(result(car_horn=0.0), threshold=0.0) == "car_horn"
    one = {"chunk_id": "c", "predictions": [{"label_id": "smoke_alarm", "score": 1}]}
    assert analytics.top_label(one) == "smoke_alarm"


def test_evaluate_results_rejects_invalid_result():
    bad = {"chunk_id": "c", "predictions": [{"label_id": "car_horn", "score": 2.0}]}
    with pytest.raises(ValueError):
        analytics.evaluate_results([("car_horn", bad)])


def test_summarize_latency_requires_one_dimensional_input():
    for bad in ([[0.1, 0.2], [0.3, 0.4]], 0.5, "0.5", [0.1, [0.2]], [0.1, "x"], None):
        with pytest.raises(ValueError):
            analytics.summarize_latency(bad)


def test_summarize_latency_accepts_common_sequences():
    expected = analytics.summarize_latency([0.5, 1.0])
    assert analytics.summarize_latency((0.5, 1.0)) == expected
    assert analytics.summarize_latency(np.array([0.5, 1.0])) == expected
    assert analytics.summarize_latency(x for x in (0.5, 1.0)) == expected
    with pytest.raises(ValueError):
        analytics.summarize_latency(np.array([[0.5, 1.0]]))