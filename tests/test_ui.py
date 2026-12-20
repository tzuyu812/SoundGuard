"""從 Streamlit 入口驗證實際操作。"""

from datetime import UTC, datetime, timedelta
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from soundguard.events import save_event
from soundguard.controller import MockController, MonitoringSnapshot, STEP_SECONDS
from soundguard import ui
from tests.fixtures import mock_alert_event, mock_audio_chunk


def test_mock_monitoring_uses_session_state_and_prioritizes_high_alert() -> None:
    elapsed = 0
    origin = datetime(2026, 12, 10, tzinfo=UTC)
    controller = MockController(lambda: elapsed, lambda: origin + timedelta(seconds=elapsed))
    app = AppTest.from_file("app.py")
    app.session_state["soundguard_controller"] = controller
    app.run()

    assert not app.exception
    assert any("Mock 模擬模式" in element.proto.body for element in app.get("html"))
    assert app.metric[0].value == "已停止"
    assert "監測已停止" in app.info[0].value
    app.button[0].click().run()
    assert app.metric[0].value == "監測中"
    assert not app.get("plotly_chart")
    app.toggle(key="sg-analysis").set_value(True).run()
    assert len(app.get("plotly_chart")) == 2
    app.toggle(key="sg-analysis").set_value(False).run()
    assert not app.get("plotly_chart")
    assert not app.dataframe
    app.radio(key="sg-mode").set_value("indoor").run()
    app.radio(key="sg-view").set_value("歷史紀錄").run()

    # 喇叭的分數較高，但煙霧警報的危險等級更高。
    elapsed += STEP_SECONDS
    app.run()
    assert not app.exception
    assert app.radio(key="sg-view").value == "歷史紀錄"
    assert not app.get("plotly_chart")
    assert len(app.dataframe[0].value) == 2
    assert any("高危險" in item.proto.body and "煙霧警報器" in item.proto.body for item in app.get("html"))
    high = next(event for event in controller.get_snapshot().recent_events if event["level"] == "high")
    confirmations = [button for button in app.button if button.label == "確認已看見警示"]
    assert confirmations[0].key == f"ack-{high['event_id']}"
    confirmations[0].click().run()
    assert not any('class="sg-high-alert' in item.proto.body for item in app.get("html"))
    assert app.radio(key="sg-view").value == "歷史紀錄"
    assert app.dataframe[0].value.iloc[0]["狀態"] == "已確認"

    app.button[1].click().run()
    elapsed += STEP_SECONDS * 3
    app.run()
    assert not app.exception
    assert app.metric[0].value == "已停止"
    assert app.radio(key="sg-view").value == "歷史紀錄"
    app.radio(key="sg-view").set_value("事件統計").run()
    assert [metric.value for metric in app.metric[1:]] == ["2", "1", "1"]
    assert len(app.get("plotly_chart")) == 1
    assert not app.dataframe
    assert [event["mode"] for event in controller.get_snapshot().recent_events] == ["indoor", "general"]


def test_analysis_preference_survives_navigation_without_rendering_live_charts() -> None:
    app = AppTest.from_file("app.py").run()
    app.button[0].click().run()
    app.toggle(key="sg-analysis").set_value(True).run()
    assert len(app.get("plotly_chart")) == 2
    app.radio(key="sg-view").set_value("歷史紀錄").run()
    assert not app.toggle and not app.get("plotly_chart")
    app.radio(key="sg-view").set_value("事件統計").run()
    assert not app.toggle and len(app.get("plotly_chart")) == 1
    app.radio(key="sg-view").set_value("即時監測").run()
    assert not app.exception
    assert app.toggle(key="sg-analysis").value
    assert len(app.get("plotly_chart")) == 2
    app.toggle(key="sg-analysis").set_value(False).run()
    app.radio(key="sg-view").set_value("歷史紀錄").run()
    app.radio(key="sg-view").set_value("即時監測").run()
    assert not app.toggle(key="sg-analysis").value
    assert not app.get("plotly_chart")


def test_restart_preserves_confirmed_event_in_same_session() -> None:
    elapsed = 0
    origin = datetime(2026, 12, 10, tzinfo=UTC)
    controller = MockController(lambda: elapsed, lambda: origin + timedelta(seconds=elapsed))
    app = AppTest.from_file("app.py")
    app.session_state["soundguard_controller"] = controller
    app.run()

    app.button[0].click().run()
    event_id = controller.get_snapshot().recent_events[0]["event_id"]
    elapsed += 1
    app.button(key=f"ack-{event_id}").click().run()
    assert "模擬監測中" in app.info[0].value
    acknowledged = controller.get_snapshot().recent_events[0]
    assert acknowledged["acknowledged_at"] == origin + timedelta(seconds=1)
    app.radio(key="sg-view").set_value("歷史紀錄").run()
    app.button[1].click().run()

    # 停止時往前推進時間也不會增加事件。
    elapsed += STEP_SECONDS * 2
    app.run()
    assert len(app.dataframe[0].value) == 1
    app.button[0].click().run()
    assert not app.exception
    assert app.radio(key="sg-view").value == "歷史紀錄"
    assert len(app.dataframe[0].value) == 2
    events = controller.get_snapshot().recent_events
    assert events[0]["event_id"] != event_id
    assert events[0]["status"] == "active"
    assert events[1] == acknowledged
    history = app.dataframe[0].value
    assert history.iloc[1]["狀態"] == "已確認"
    assert history.iloc[1]["確認時間"] == "12/10 08:00:01"


def test_classification_states_and_quiet_audio_readout() -> None:
    audio = mock_audio_chunk()
    audio["samples"] = np.full(audio["samples"].shape, 0.000092, dtype=np.float32)
    snapshot = MonitoringSnapshot("starting", "general", None, None, None, [], pending_events=[])
    fake = SimpleNamespace(get_snapshot=lambda: snapshot, start=lambda: None,
                           stop=lambda: None, set_mode=lambda mode: None)
    app = AppTest.from_file("app.py")
    app.session_state["soundguard_controller"] = fake
    for phase, name in ui.STARTUP_NAMES.items():
        snapshot = replace(snapshot, startup_phase=phase)
        app.run()
        assert app.metric[0].value == name
    snapshot = replace(snapshot, status="running", startup_phase=None)
    app.run()
    assert any("等待第一個完整音訊視窗" in item.value for item in app.caption)
    snapshot = replace(snapshot, received_windows=1)
    app.run()
    assert any("等待推論結果" in item.value for item in app.caption)
    snapshot = replace(
        snapshot, latest_audio=audio,
        classification={"chunk_id": audio["chunk_id"], "predictions": []},
        processed_windows=1, empty_results=1, last_inference_ms=12.3,
        input_overflows=3, dropped_blocks=2, dropped_windows=1,
    )
    app.run()
    assert any("最近一筆推論已完成" in item.value for item in app.caption)
    assert any("空結果 1" in item.value and "12.3 ms" in item.value for item in app.caption)
    diagnostics = app.get("expander")[0]
    assert diagnostics.proto.label == "監測診斷" and not diagnostics.proto.expanded
    assert any("PortAudio overflow 3 · A 原始佇列丟棄 2 · D 推論視窗丟棄 1" in item.value
               for item in app.caption)
    assert not app.warning
    app.toggle(key="sg-analysis").set_value(True).run()
    assert any("峰值 92 μ · RMS 92 μ" in item.value for item in app.caption)
    snapshot = replace(
        snapshot,
        classification={"chunk_id": audio["chunk_id"], "predictions": [{"label_id": "car_horn", "score": 0.06}]},
        inference_in_progress=True,
    )
    app.run()
    assert any("下一個視窗正在推論" in item.value for item in app.caption)
    assert any("尚未觸發新警示" in item.value for item in app.caption)
    snapshot = replace(
        snapshot, inference_in_progress=False,
        classification={"chunk_id": audio["chunk_id"], "predictions": [{"label_id": "car_horn", "score": 0.0012}]},
    )
    app.run()
    assert "0.0012" in app.get("progress")[0].proto.text
    assert not app.exception


def test_monitor_only_requests_full_rerun_when_polling_changes(monkeypatch):
    initial = MonitoringSnapshot("running", "general", None, None, None, [], pending_events=[])
    current = replace(initial, error="new alert", received_windows=1)
    state = {"sg-render-generation": "first",
             ui.VIEW_KEY: "歷史紀錄", ui._VIEW_PREFERENCE: "即時監測"}
    reads = []
    heartbeats = []
    rendered = []
    controller = SimpleNamespace(
        heartbeat=lambda: heartbeats.append(True),
        get_snapshot=lambda: reads.append(True) or current,
    )

    class Rerun(Exception):
        pass

    def rerun():
        raise Rerun

    monkeypatch.setattr(ui.st, "session_state", state)
    monkeypatch.setattr(ui.st, "rerun", rerun)
    monkeypatch.setattr(ui.st, "container", nullcontext)
    monkeypatch.setattr(ui.st, "radio", lambda *args, **kwargs: ui.VIEWS[0])
    monkeypatch.setattr(ui.st, "toggle", lambda *args, **kwargs: False)
    monkeypatch.setattr(ui, "_show_monitor", lambda snapshot, controller: rendered.append(snapshot))
    monkeypatch.setattr(ui, "_live_view", lambda snapshot: None)

    ui._monitor(controller, initial, "first")
    assert reads == [] and rendered == [initial]
    assert state[ui.VIEW_KEY] == "即時監測"
    ui._monitor(controller, initial, "first")
    assert reads == [True] and rendered[-1] == current
    current = replace(current, status="stopped", needs_polling=False)
    with pytest.raises(Rerun):
        ui._monitor(controller, initial, "first")
    state["sg-render-generation"] = "second"
    ui._monitor(controller, initial, "first")
    assert reads == [True, True]
    assert len(heartbeats) == 3


def test_polling_tracks_mock_monitoring_and_real_background_work():
    stopped = MonitoringSnapshot("stopped", "general", None, None, None, [])
    assert not ui._needs_polling(stopped)
    assert ui._needs_polling(replace(stopped, status="running"))
    real = replace(stopped, pending_events=[], needs_polling=False)
    assert not ui._needs_polling(real)
    # 歷史讀取或確認可能在停止監測後執行，仍必須更新結果。
    assert ui._needs_polling(replace(real, needs_polling=True))


def test_chart_polling_keeps_one_window_per_second_and_clears_on_stop(monkeypatch):
    now = 1.0
    plotted = []
    audio = mock_audio_chunk()
    snapshot = MonitoringSnapshot("running", "general", audio, None, None, [])
    state = {}
    monkeypatch.setattr(ui.st, "session_state", state)
    monkeypatch.setattr(ui.st, "caption", lambda text: None)
    monkeypatch.setattr(ui, "monotonic", lambda: now)
    monkeypatch.setattr(ui, "_show_signals", lambda item: plotted.append(item.latest_audio["chunk_id"]))

    ui._render_analysis(snapshot)
    now += 0.5
    ui._render_analysis(replace(snapshot, latest_audio=dict(audio, chunk_id="intermediate")))
    now += 0.5
    ui._render_analysis(replace(snapshot, latest_audio=dict(audio, chunk_id="next")))
    ui._render_analysis(replace(snapshot, status="stopped", latest_audio=None))
    assert plotted == [audio["chunk_id"], audio["chunk_id"], "next"]
    assert "sg-chart-snapshot" not in state

def test_downsampling_keeps_narrow_peaks() -> None:
    values = np.zeros(15600, dtype=np.float32)
    values[[301, 302]] = [-0.8, 0.9]
    indices = ui._bucket_indices(values, 256, extrema=True)
    assert len(indices) <= 512
    assert {301, 302}.issubset(indices)
    assert np.all(np.diff(indices) >= 0)
    assert 302 in ui._bucket_indices(values, 510)


def test_real_mode_renders_sqlite_history_and_analytics(monkeypatch, tmp_path) -> None:
    from tests.test_real_controller import wait_for

    database = tmp_path / "soundguard.sqlite3"
    event = mock_alert_event()
    save_event(event, db_path=database)
    monkeypatch.setenv("SOUNDGUARD_MODE", "real")
    monkeypatch.setenv("SOUNDGUARD_DB_PATH", str(database))
    app = AppTest.from_file("app.py").run()
    controller = app.session_state["soundguard_controller"]
    wait_for(lambda: len(controller.get_snapshot().recent_events) == 1)
    app.radio(key="sg-view").set_value("歷史紀錄").run()
    assert not app.exception
    assert any("真實監測模式" in item.proto.body for item in app.get("html"))
    assert not app.button[0].disabled
    assert app.dataframe[0].value.iloc[0]["聲音"] == "汽車喇叭"
    app.radio(key="sg-view").set_value("事件統計").run()
    assert [metric.value for metric in app.metric[1:]] == ["1", "1", "1"]
    assert len(app.get("plotly_chart")) == 1
    app.button(key=f"ack-{event['event_id']}").click().run()
    wait_for(lambda: not controller.get_snapshot().pending_events)
    app.run()
    assert app.radio(key="sg-view").value == "事件統計"
    assert [metric.value for metric in app.metric[1:]] == ["1", "0", "1"]
    app.radio(key="sg-view").set_value("歷史紀錄").run()
    assert app.dataframe[0].value.iloc[0]["狀態"] == "已確認"


def test_unsaved_real_alert_is_visible_but_not_in_history() -> None:
    snapshot = MonitoringSnapshot(
        "error", "general", None, None, None, [],
        error="警示寫入失敗", pending_events=[], unsaved_events=[mock_alert_event()],
    )
    fake = SimpleNamespace(
        get_snapshot=lambda: snapshot, start=lambda: None, stop=lambda: None,
        set_mode=lambda mode: None,
    )
    app = AppTest.from_file("app.py")
    app.session_state["soundguard_controller"] = fake
    app.run()
    app.radio(key="sg-view").set_value("歷史紀錄").run()

    assert not app.exception
    assert any("高危險" in item.proto.body and "汽車喇叭" in item.proto.body for item in app.get("html"))
    assert "尚未儲存" in app.warning[0].value
    assert "警示寫入失敗" in app.error[0].value
    assert not app.dataframe
    assert not any(button.label.startswith("確認") for button in app.button)


@pytest.mark.parametrize("high_is_saved", [True, False])
def test_mixed_storage_alerts_prioritize_high_and_disable_unsaved_confirmation(high_is_saved) -> None:
    high = mock_alert_event()
    low = dict(high, event_id="low", level="low", label_id="glass_break")
    saved, unsaved = (high, low) if high_is_saved else (low, high)
    confirmed = []
    refreshed = []
    snapshot = MonitoringSnapshot(
        "error", "general", None, None, None, [saved],
        pending_events=[saved], unsaved_events=[unsaved],
    )
    fake = SimpleNamespace(
        get_snapshot=lambda: snapshot, start=lambda: None, stop=lambda: None,
        set_mode=lambda mode: None, acknowledge=confirmed.append,
        refresh_history=lambda: refreshed.append(True),
    )
    app = AppTest.from_file("app.py")
    app.session_state["soundguard_controller"] = fake
    app.run()

    assert not app.exception
    assert any("sg-high-alert" in item.proto.body and "汽車喇叭" in item.proto.body for item in app.get("html"))
    assert not any("玻璃破裂" in message.value for message in app.info)
    other_event = app.selectbox(key="sg-other-event")
    assert ("尚未儲存" in other_event.options[0]) == high_is_saved
    assert app.button(key="sg-other-event-ack").disabled == high_is_saved
    if high_is_saved:
        app.button(key=f"ack-{high['event_id']}").click().run()
        assert confirmed == [high["event_id"]]
    else:
        assert not any(button.key == f"ack-{high['event_id']}" for button in app.button)
        assert "尚未儲存" in app.warning[0].value
        app.button(key="sg-other-event-ack").click().run()
        assert confirmed == [low["event_id"]]

    app.radio(key="sg-view").set_value("歷史紀錄").run()
    next(button for button in app.button if button.label == "重新整理歷史紀錄").click().run()
    assert refreshed == [True]
    assert app.radio(key="sg-view").value == "歷史紀錄"
