"""SoundGuard 的 Streamlit 入口。"""

from os import getenv

import streamlit as st

from soundguard.controller import MockController
from soundguard.ui import render

st.set_page_config(page_title="SoundGuard | 環境聲音監測", page_icon="🛡️", layout="wide")

# 按鈕或畫面重跑時，沿用同一份監測狀態與歷史。
if "soundguard_controller" not in st.session_state:
    if getenv("SOUNDGUARD_MODE", "mock") == "real":
        from soundguard.real_controller import SESSION_GRACE_SECONDS, create_real_controller

        # 正式模式讓背景工作載入模型、讀取 SQLite。
        controller = create_real_controller(
            db_path=getenv("SOUNDGUARD_DB_PATH") or None, session_timeout=SESSION_GRACE_SECONDS
        )
        controller.refresh_history()
    else:
        controller = MockController()
    st.session_state["soundguard_controller"] = controller

render()
