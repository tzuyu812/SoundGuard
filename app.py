"""SoundGuard 的 Streamlit 入口。"""

import streamlit as st

from soundguard.controller import MockController
from soundguard.ui import render

st.set_page_config(page_title="SoundGuard | 環境聲音監測", page_icon="🛡️", layout="wide")

# 按鈕或畫面重跑時，沿用同一份監測狀態與歷史。
if "soundguard_controller" not in st.session_state:
    st.session_state["soundguard_controller"] = MockController()

render()
