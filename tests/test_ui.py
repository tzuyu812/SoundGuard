"""從 Streamlit 入口驗證實際操作。"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from soundguard.controller import MockController, MonitoringSnapshot, STEP_SECONDS
from tests.fixtures import mock_alert_event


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
    assert len(app.get("plotly_chart")) == 2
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


def test_real_mode_without_official_modules_is_explicitly_unavailable(monkeypatch) -> None:
    monkeypatch.setenv("SOUNDGUARD_MODE", "real")
    app = AppTest.from_file("app.py").run()
    assert not app.exception
    assert any("真實監測模式" in item.proto.body for item in app.get("html"))
    assert app.button[0].disabled
    assert "需要正式分類器與事件儲存模組" in app.error[0].value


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
