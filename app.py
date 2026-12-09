"""SoundGuard 的 Streamlit 入口。"""

from os import getenv

import streamlit as st

from soundguard.controller import MockController
from soundguard.ui import render

st.set_page_config(page_title="SoundGuard | 環境聲音監測", page_icon="🛡️", layout="wide")

# 按鈕或畫面重跑時，沿用同一份監測狀態與歷史。
if "soundguard_controller" not in st.session_state:
    if getenv("SOUNDGUARD_MODE", "mock") == "real":
        from soundguard.real_controller import create_real_controller

        # 正式分類與儲存接上後，才提供這兩項依賴。
        controller = create_real_controller()
        controller.refresh_history()
    else:
        controller = MockController()
    st.session_state["soundguard_controller"] = controller

render()
