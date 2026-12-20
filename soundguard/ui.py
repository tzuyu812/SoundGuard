"""以繁體中文呈現監測狀態、警示與訊號。"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import declare_component

from soundguard.contracts import AlertEvent
from soundguard.controller import MonitoringController, MonitoringSnapshot

_alert_announcer = declare_component("alert_announcer", path=str(Path(__file__).with_name("alert_announcer")))
_ANALYSIS_WIDGET = "sg-analysis"
_ANALYSIS_PREFERENCE = "sg-analysis-preference"

MODE_NAMES = {"general": "一般", "indoor": "室內", "outdoor": "室外"}
LABEL_NAMES = {"car_horn": "汽車喇叭", "smoke_alarm": "煙霧警報器", "glass_break": "玻璃破裂"}
LEVEL_NAMES = {"high": "高危險", "medium": "中危險", "low": "低危險"}
LEVEL_ORDER = {"high": 0, "medium": 1, "low": 2}
HIGH_ALERT_ACTIONS = {
    "car_horn": "留意車輛來向，先移到遠離車流的位置。",
    "smoke_alarm": "留意周遭與疏散指示，必要時往安全出口移動。",
    "glass_break": "遠離破裂聲來源，留意地面碎片。",
}
STATUS_NAMES = {
    "stopped": "已停止", "starting": "啟動中", "running": "監測中",
    "stopping": "停止中", "error": "監測異常",
}
STARTUP_NAMES = {
    "initializing": "模型初始化中",
    "loading_model": "模型載入中",
    "opening_microphone": "麥克風啟動中",
}
VIEWS = ("即時監測", "歷史紀錄", "事件統計")
VIEW_KEY = "sg-view"
_VIEW_PREFERENCE = "sg-view-preference"
SNAPSHOT_KEY = "sg-snapshot"
TAIPEI = timezone(timedelta(hours=8))

STYLES = """
<style>
.block-container {max-width: 1200px; padding-top: max(4.5rem, calc(3.75rem + env(safe-area-inset-top)));}
.sg-intro {
    padding: clamp(1.3rem, 4vw, 2.6rem);
    border-radius: 1.5rem;
    background: linear-gradient(120deg, #102132, #153b43 75%, #24554e);
    color: #fff;
}
.sg-intro h1 {color: #fff; padding: 0; margin: 0.45rem 0;}
.sg-intro p {color: #e5f4f2; margin: 0; line-height: 1.55;}
.sg-mode {
    display: inline-block;
    border: 1px solid #93dac9;
    background: #193b3d;
    color: #c5fff0;
    border-radius: 2rem;
    padding: .25rem .7rem;
    font-size: .85rem;
    font-weight: 700;
}
.sg-high-alert {
    background: #321d28;
    border: 2px solid #f37880;
    border-left-width: .4rem;
    border-radius: .9rem;
    padding: clamp(.9rem, 3vw, 1.5rem);
    color: #fff1f3;
}
.sg-high-alert h3 {color: #fff1f3; padding: 0; margin: .25rem 0 .35rem;}
.sg-high-alert p {margin: 0 0 .4rem;}
.sg-alert-meta {color: #f6c0c6;}
.st-key-sg-announcements {position: absolute; width: 1px; height: 1px;}
@media (max-width: 700px) {
    .block-container {padding: max(4.15rem, calc(3.75rem + env(safe-area-inset-top))) .75rem 2rem;}
    .sg-intro {padding: .8rem .9rem; border-radius: .9rem;}
    .sg-intro h1 {font-size: 1.75rem; margin: .2rem 0;}
    .sg-intro p {font-size: .9rem;}
    .st-key-sg-controls [data-testid="stMetricValue"] {font-size: 1.25rem;}
    .st-key-sg-controls [data-testid="stHorizontalBlock"] {gap: .5rem; flex-wrap: wrap;}
    .st-key-sg-controls [data-testid="stColumn"] {flex: 1 1 100%; min-width: 0;}
    .st-key-sg-actions [data-testid="stHorizontalBlock"] {flex-wrap: nowrap;}
    .st-key-sg-actions [data-testid="stColumn"] {flex: 1 1 0; min-width: 0;}
    .st-key-sg-metrics [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
    }
    .st-key-sg-metrics [data-testid="stColumn"] {min-width: 44%;}
}
</style>
"""


def render() -> None:
    controller: MonitoringController = st.session_state["soundguard_controller"]
    snapshot = controller.get_snapshot()
    # 先標記新一輪版面，讓被中斷的舊 fragment 不再寫入舊版面。
    st.session_state["sg-render-generation"] = uuid4().hex
    mock = snapshot.pending_events is None
    badge = "Mock 模擬模式 · 未使用麥克風" if mock else "真實監測模式 · 本機麥克風"
    st.html(STYLES)
    st.html(f"""
        <section class="sg-intro" aria-label="SoundGuard 環境聲音監測">
            <span class="sg-mode">{badge}</span>
            <h1>SoundGuard</h1>
            <p>環境聲音監測 · 以視覺警示掌握周遭狀況</p>
        </section>
    """)
    # 唯一的 fragment 自行建立並更新所有互動元素，沒有外部 placeholder。
    with st.container(key="sg-dashboard"):
        monitor = _active_monitor if _needs_polling(snapshot) else _idle_monitor
        monitor(controller, snapshot, st.session_state["sg-render-generation"])


def _needs_polling(snapshot: MonitoringSnapshot) -> bool:
    if snapshot.pending_events is None:
        return snapshot.status == "running"
    return snapshot.needs_polling


def _monitor(controller: MonitoringController, initial: MonitoringSnapshot, generation: str) -> None:
    if st.session_state.get("sg-render-generation") != generation:
        return
    heartbeat = getattr(controller, "heartbeat", None)
    if heartbeat is not None:
        heartbeat()
    # 首次完成原快照的版面，後續 fragment rerun 才讀取新快照。
    first = st.session_state.get("sg-rendered-generation") != generation
    snapshot = initial if first else controller.get_snapshot()
    if not first and _needs_polling(snapshot) != _needs_polling(initial):
        # 只有開始或結束背景工作時才整頁重跑，以切換 auto-rerun 定時器。
        st.rerun()
    st.session_state[SNAPSHOT_KEY] = snapshot
    monitor_area = st.container()
    if first:
        # 完整重跑可能丟棄前一輪 widget 狀態。明確同步 radio 的選取值，
        # 避免瀏覽器仍選中舊頁面，後端卻使用預設頁面。
        st.session_state[VIEW_KEY] = st.session_state.get(
            _VIEW_PREFERENCE, st.session_state.get(VIEW_KEY, VIEWS[0])
        )
    view = st.radio("功能區", VIEWS, horizontal=True, key=VIEW_KEY,
                    on_change=_save_view_preference)
    with monitor_area:
        _show_monitor(snapshot, controller)
    if view == "歷史紀錄":
        st.session_state.pop("sg-chart-snapshot", None)
        _show_history(snapshot, controller)
    elif view == "事件統計":
        st.session_state.pop("sg-chart-snapshot", None)
        _show_statistics(snapshot)
    else:
        _live_view(snapshot)
        if _ANALYSIS_WIDGET not in st.session_state:
            st.session_state[_ANALYSIS_WIDGET] = st.session_state.get(_ANALYSIS_PREFERENCE, False)
        if st.toggle("進階音訊分析", key=_ANALYSIS_WIDGET, on_change=_save_analysis_preference):
            _render_analysis(snapshot)
        else:
            st.session_state.pop("sg-chart-snapshot", None)
    st.session_state["sg-rendered-generation"] = generation


# 兩個包裝器使用相同函式及容器路徑，只有定時器設定不同。
_active_monitor = st.fragment(run_every=0.5)(_monitor)
_idle_monitor = st.fragment(_monitor)


def _save_view_preference() -> None:
    st.session_state[_VIEW_PREFERENCE] = st.session_state[VIEW_KEY]


def _save_analysis_preference() -> None:
    # 切頁會移除 Widget 的狀態，偏好另外存在本次 Session。
    st.session_state[_ANALYSIS_PREFERENCE] = st.session_state[_ANALYSIS_WIDGET]


def _show_monitor(snapshot: MonitoringSnapshot, controller: MonitoringController) -> None:
    # 固定位置在變動的警告區之前，避免錯誤訊息增減時重建播報區。
    with st.container(key="sg-announcements"):
        _announce_high_alerts(snapshot)
    with st.container(border=True, key="sg-controls"):
        status, mode, actions = st.columns([1, 1.5, 1.4], vertical_alignment="center")
        with status:
            label = "模擬監測狀態" if snapshot.pending_events is None else "監測狀態"
            status_name = STATUS_NAMES[snapshot.status]
            if snapshot.status == "starting" and snapshot.startup_phase:
                status_name = STARTUP_NAMES[snapshot.startup_phase]
            st.metric(label, status_name)
        with mode:
            st.radio(
                "監測情境", list(MODE_NAMES), format_func=MODE_NAMES.__getitem__,
                index=list(MODE_NAMES).index(snapshot.mode), horizontal=True, key="sg-mode",
                on_change=lambda: controller.set_mode(st.session_state["sg-mode"]),
            )
        with actions, st.container(key="sg-actions"):
            start, stop = st.columns(2)
            start.button(
                "開始監測", type="primary", width="stretch", on_click=controller.start,
                disabled=not snapshot.can_start or snapshot.status not in ("stopped", "error"),
            )
            stop.button(
                "停止監測", width="stretch", on_click=controller.stop,
                disabled=snapshot.status not in ("starting", "running"),
            )
    if snapshot.error:
        st.error(f"監測異常：{snapshot.error}")
    if snapshot.suppressed_events:
        st.warning(
            f"曾有 {snapshot.suppressed_events} 筆模擬事件因歷史已滿且全數待確認而未新增。"
            "請先確認現有警示，已確認的舊事件才能讓位。"
        )
    _show_alerts(snapshot, controller)


def _announce_high_alerts(snapshot: MonitoringSnapshot) -> None:
    if "sg-announcer-session" not in st.session_state:
        st.session_state["sg-announcer-session"] = uuid4().hex
    _alert_announcer(
        session=st.session_state["sg-announcer-session"],
        alerts=[
            {"id": event["event_id"],
             "text": f"高危險警示：{LABEL_NAMES[event['label_id']]}。{HIGH_ALERT_ACTIONS[event['label_id']]}"}
            for event in snapshot.new_high_alerts
        ],
        key="sg-alert-announcer",
    )


def _live_view(snapshot: MonitoringSnapshot) -> None:
    st.subheader("聲音辨識結果")
    message = st.empty()
    bars = [st.empty() for _ in LABEL_NAMES]
    conclusion = st.empty()
    _show_classification(snapshot, message, bars, conclusion)
    with st.expander("監測診斷"):
        elapsed = "—" if snapshot.last_inference_ms is None else f"{snapshot.last_inference_ms:.1f} ms"
        st.caption(
            f"收到視窗 {snapshot.received_windows} · 已處理 {snapshot.processed_windows} · "
            f"空結果 {snapshot.empty_results} · 最近推論 {elapsed}"
        )
        st.caption(
            f"PortAudio overflow {snapshot.input_overflows} · "
            f"A 原始佇列丟棄 {snapshot.dropped_blocks} · D 推論視窗丟棄 {snapshot.dropped_windows}"
        )


def _render_analysis(snapshot: MonitoringSnapshot) -> None:
    st.caption("波形看聲音隨時間的強弱，頻譜看聲音主要集中在哪些頻率。兩張圖使用同一段音訊。")
    if snapshot.latest_audio is None:
        st.session_state.pop("sg-chart-snapshot", None)
        st.caption("收到完整音訊後顯示波形與頻譜。")
        return
    now = monotonic()
    cached = st.session_state.get("sg-chart-snapshot")
    # Fragment 每次建立完整圖表區，圖表資料仍以每秒最多一個新視窗更新。
    if cached is None or (
        cached[1].latest_audio["chunk_id"] != snapshot.latest_audio["chunk_id"]
        and now - cached[0] >= 1.0
    ):
        cached = (now, snapshot)
        st.session_state["sg-chart-snapshot"] = cached
    _show_signals(cached[1])


def _show_alerts(snapshot: MonitoringSnapshot, controller: MonitoringController) -> None:
    st.subheader("待確認警示")
    unsaved = snapshot.unsaved_events or []
    unsaved_ids = {event["event_id"] for event in unsaved}
    # 先按危險等級排列所有警示，儲存狀態只影響標示與確認。
    active = sorted(
        [*unsaved, *(event for event in _pending_events(snapshot)
                     if event["event_id"] not in unsaved_ids)],
        key=lambda event: (LEVEL_ORDER[event["level"]], -event["detected_at"].timestamp()),
    )
    if not active:
        if snapshot.status == "running":
            text = "模擬監測中" if snapshot.pending_events is None else "監測中"
            st.info(f"{text}，目前沒有待確認警示。")
        elif snapshot.status == "stopped":
            text = "模擬警示" if snapshot.pending_events is None else "新警示"
            st.info(f"監測已停止。開始監測後才會產生{text}。")
        else:
            st.info("目前沒有待確認警示。")
        return

    event = active[0]
    level = event["level"]
    label = LABEL_NAMES[event["label_id"]]
    with st.container(border=True):
        _show_event_card(event)
        if event["event_id"] in unsaved_ids:
            st.warning("這筆即時警示尚未儲存。儲存成功前不會加入歷史，也不能確認。")
        else:
            st.button(
                "確認已看見警示", key=f"ack-{event['event_id']}",
                help=f"{LEVEL_NAMES[level]}｜{label}",
                on_click=controller.acknowledge, args=(event["event_id"],),
            )
    if len(active) > 1:
        others = active[1:]
        unsaved_count = sum(item["event_id"] in unsaved_ids for item in others)
        extra = f"，{unsaved_count} 筆尚未儲存" if unsaved_count else ""
        with st.expander(f"其他待確認警示（{len(others)} 筆{extra}）"):
            _acknowledge_from_list(others, controller, "sg-other-event", unsaved_ids)


def _pending_events(snapshot: MonitoringSnapshot) -> list[AlertEvent]:
    if snapshot.pending_events is not None:
        return snapshot.pending_events
    return [event for event in snapshot.recent_events if event["status"] == "active"]


def _show_event_card(event: AlertEvent) -> None:
    level = event["level"]
    label = LABEL_NAMES[event["label_id"]]
    detail = f"偵測時間 {_local_time(event['detected_at'])} · {MODE_NAMES[event['mode']]}情境"
    message = f"**{LEVEL_NAMES[level]}｜{label}**\n\n{detail}"
    if level == "high":
        _show_high_alert(event, label, detail)
    elif level == "medium":
        st.warning(message, icon="⚠️")
    else:
        st.info(message, icon="ℹ️")


def _show_high_alert(event: AlertEvent, label: str, detail: str) -> None:
    st.html(f"""
        <section class="sg-high-alert" aria-label="高危險警示">
            <p><span aria-hidden="true">🚨</span> <strong>高危險</strong></p>
            <h3>{label}</h3>
            <p class="sg-alert-meta">{detail}</p>
            <p><strong>行動建議</strong>　{HIGH_ALERT_ACTIONS[event["label_id"]]}</p>
        </section>
    """)


def _show_classification(snapshot: MonitoringSnapshot, message, bars, conclusion) -> None:
    predictions = snapshot.classification["predictions"] if snapshot.classification else []
    if snapshot.status != "running":
        message.caption("監測開始後顯示即時分類結果。")
        predictions = []
    elif snapshot.classification is None:
        if snapshot.received_windows:
            message.caption("已收到完整音訊視窗，等待推論結果。")
        else:
            message.caption("等待第一個完整音訊視窗。")
    elif not predictions:
        message.caption("最近一筆推論已完成，沒有辨識到目標聲音。")
    elif snapshot.inference_in_progress:
        message.caption("下一個視窗正在推論，以下顯示上一筆結果。")
    else:
        message.empty()
    for index, bar in enumerate(bars):
        if index >= len(predictions):
            bar.empty()
            continue
        item = predictions[index]
        score = item["score"]
        displayed = f"{score:.2g}" if 0 < score < 0.005 else f"{score:.2f}"
        bar.progress(score, text=f"{LABEL_NAMES[item['label_id']]} · 分類分數 {displayed}")
    if predictions and not snapshot.latest_triggered_alert:
        conclusion.caption("已取得辨識結果，這個視窗尚未觸發新警示。")
    else:
        conclusion.empty()


def _show_signals(snapshot: MonitoringSnapshot) -> None:
    waveform, spectrum = st.columns(2)
    with waveform:
        st.markdown("#### 音訊波形")
        audio = snapshot.latest_audio
        if audio is None:
            st.caption("開始監測後顯示音訊波形。")
        else:
            samples = audio["samples"]
            indices = _bucket_indices(samples, 256, extrema=True)
            seconds = indices.astype(np.float32) / audio["sample_rate_hz"]
            _plot(seconds, samples[indices], "時間（秒）", "相對振幅", "waveform")
            peak = float(np.abs(samples).max())
            rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
            st.caption(f"音訊視窗 {samples.size / audio['sample_rate_hz']:.3f} 秒 · 峰值 {_amplitude(peak)} · RMS {_amplitude(rms)}")

    with spectrum:
        st.markdown("#### 音訊頻譜")
        if snapshot.spectrum is None:
            st.caption("開始監測後顯示音訊頻譜。")
        else:
            frequencies, amplitudes = snapshot.spectrum
            indices = _bucket_indices(amplitudes, 510)
            indices = np.unique(np.r_[0, indices, amplitudes.size - 1])
            _plot(frequencies[indices], amplitudes[indices], "頻率（Hz）", "線性振幅", "spectrum")
            st.caption(f"主要頻率約 {frequencies[int(np.argmax(amplitudes))]:.0f} Hz")


def _bucket_indices(values: np.ndarray, buckets: int, *, extrema: bool = False) -> np.ndarray:
    # 波形保留每小段的正負峰，頻譜則保留每一頻帶的最高峰。
    if values.size <= buckets:
        return np.arange(values.size)
    width = (values.size + buckets - 1) // buckets
    padded = np.pad(values, (0, (-values.size) % width), mode="edge").reshape(-1, width)
    starts = np.arange(padded.shape[0]) * width
    maxima = starts + padded.argmax(axis=1)
    if extrema:
        minima = starts + padded.argmin(axis=1)
        maxima = np.sort(np.column_stack((minima, maxima)), axis=1).ravel()
    return np.minimum(maxima, values.size - 1)


def _amplitude(value: float) -> str:
    if 0 < value < 0.001:
        return f"{value * 1_000_000:.3g} μ"
    return f"{value:.3g}"


def _plot(x: np.ndarray, y: np.ndarray, x_label: str, y_label: str, key: str) -> None:
    figure = go.Figure(go.Scatter(x=x, y=y, mode="lines", line={"color": "#198c79", "width": 2}))
    figure.update_layout(
        height=255, margin={"l": 5, "r": 12, "t": 8, "b": 8},
        xaxis_title=x_label, yaxis_title=y_label, uirevision=key,
    )
    st.plotly_chart(figure, key=key, width="stretch", config={"displayModeBar": False})


def _show_statistics(snapshot: MonitoringSnapshot) -> None:
    mock = snapshot.pending_events is None
    events = snapshot.recent_events
    st.subheader("模擬事件統計" if mock else "已儲存事件統計")
    if not mock:
        st.caption("分類與危險等級以最近 100 筆已儲存事件計算，待確認數包含所有已儲存的待確認事件。")
    with st.container(key="sg-metrics"):
        total, pending, high = st.columns(3)
        total.metric("保留事件", len(events), border=True)
        pending.metric("待確認", len(_pending_events(snapshot)), border=True)
        high.metric("高危險", sum(event["level"] == "high" for event in events), border=True)
    if not events:
        st.caption("尚無模擬事件。" if mock else "尚無已儲存事件。")
        return

    if mock:
        counts = [sum(event["label_id"] == label for event in events) for label in LABEL_NAMES]
    else:
        from soundguard.analytics import summarize

        summary = summarize(events).set_index("label_id")
        counts = [int(summary.at[label, "count"]) for label in LABEL_NAMES]
    figure = go.Figure(go.Bar(
        x=list(LABEL_NAMES.values()), y=counts, text=counts,
        textposition="auto", marker_color="#198c79",
    ))
    figure.update_layout(height=240, margin={"l": 5, "r": 12, "t": 8, "b": 8}, yaxis_title="事件筆數")
    st.plotly_chart(figure, key="event-counts", width="stretch", config={"displayModeBar": False})
    st.caption(" · ".join(f"{label} {count} 筆" for label, count in zip(LABEL_NAMES.values(), counts)))


def _show_history(snapshot: MonitoringSnapshot, controller: MonitoringController) -> None:
    events = snapshot.recent_events
    mock = snapshot.pending_events is None
    st.subheader("歷史紀錄")
    if mock:
        st.caption(f"台灣時間 · 本次工作階段共 {len(events)} 筆，最多保留 100 筆。額滿時優先移除最舊的已確認事件。")
    else:
        st.caption("台灣時間 · 顯示最近 100 筆已儲存事件，可確認更早的警示。")
        refresh = getattr(controller, "refresh_history", None)
        if refresh is not None:
            st.button("重新整理歷史紀錄", on_click=refresh)

    if events:
        st.dataframe(
            [{
                "偵測時間": _local_time(event["detected_at"]),
                "聲音": LABEL_NAMES[event["label_id"]],
                "等級": LEVEL_NAMES[event["level"]],
                "情境": MODE_NAMES[event["mode"]],
                "狀態": "已確認" if event["status"] == "acknowledged" else "待確認",
                "確認時間": _local_time(event["acknowledged_at"]) if event["acknowledged_at"] else "—",
            } for event in events],
            hide_index=True, width="stretch",
        )
    else:
        st.caption("尚無模擬事件。" if mock else "尚無已儲存事件。")
    pending = _pending_events(snapshot)
    if pending:
        _acknowledge_from_list(pending, controller, "sg-history-event")


def _acknowledge_from_list(
    events: list[AlertEvent],
    controller: MonitoringController,
    key: str,
    unsaved_ids: set[str] | None = None,
) -> None:
    # 未儲存警示可查看，但不能送出確認。
    options = {event["event_id"]: event for event in events}
    unsaved = unsaved_ids or set()
    selected = st.selectbox(
        "選擇待確認事件", list(options), key=key,
        format_func=lambda event_id: _event_option(options[event_id])
        + (" · 尚未儲存" if event_id in unsaved else ""),
    )
    st.button(
        "確認已看見所選警示", key=f"{key}-ack",
        disabled=selected is None or selected in unsaved,
        on_click=lambda: controller.acknowledge(st.session_state[key]),
    )


def _event_option(event: AlertEvent) -> str:
    return f"{LEVEL_NAMES[event['level']]} · {LABEL_NAMES[event['label_id']]} · {_local_time(event['detected_at'])}"


def _local_time(timestamp: datetime) -> str:
    return timestamp.astimezone(TAIPEI).strftime("%m/%d %H:%M:%S")
