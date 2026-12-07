# SoundGuard
115-1 Python程式設計期末專案 － 聽障者環境聲音即時警示系統

SoundGuard 透過本機麥克風監測環境聲音，目標是辨識汽車喇叭、煙霧警報器與玻璃破裂，依情境顯示分級警示並記錄事件。這是安全輔助原型，無法保證辨識所有危險聲音。

MVP 使用執行 Python 的電腦所連接的麥克風。Streamlit 在瀏覽器顯示畫面，第一版的範圍限於本機收音，瀏覽器音訊串流與手機收音留待後續版本。

## 開發環境

以 Windows x64、Python 3.11 和 CPU 推論為 Demo 基準。Windows 如遇 TensorFlow DLL 載入錯誤，請依官方安裝說明檢查 Visual C++ Redistributable。[TensorFlow 安裝說明](https://www.tensorflow.org/install/pip)

先安裝 Git 與 64 位元的 Python 3.11，再從預計存放專案的上層目錄開啟 Windows PowerShell。開發人員**只需安裝 `requirements-dev.txt`**，它會一併安裝 `requirements.txt` 中的執行依賴。只需要執行環境時，才改用 `requirements.txt`。TensorFlow 的下載與解壓縮需要較多時間和磁碟空間，請為下載快取與虛擬環境預留空間。

```powershell
git clone https://github.com/tzuyu812/SoundGuard.git
Set-Location SoundGuard
py -3.11 --version
```

確認輸出為 `Python 3.11.x` 後，再建立虛擬環境。若沒有 `py` 啟動器，可先用 `python --version` 確認版本，再以 `python` 取代下方的 `py -3.11`。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "from tests.fixtures import mock_audio_chunk; print(mock_audio_chunk()['samples'].shape)"
```

最後一行應輸出 `(15600,)`。

執行環境使用 `requirements.txt`。開發清單另外安裝 Scikit-learn（離線評估）與 Pytest（測試）。資料分析與 UI 統計共用的 Pandas 屬於執行依賴。SQLite 使用 Python 內建的 `sqlite3`。YAMNet 是由 TensorFlow Hub 載入的模型，首次使用需要取得模型，快取放在本機 `models/`。TensorFlow Hub 所需的 TF-Keras 版本與 TensorFlow 對齊，並保留提供 `pkg_resources` 的 setuptools 版本。

目前可匯入資料契約及合成 Mock Data。D 完成 `app.py` 後，使用 `.\.venv\Scripts\python.exe -m streamlit run app.py` 啟動應用程式。

整合模型時，可在啟動前設定 `$env:TFHUB_CACHE_DIR = Join-Path (Get-Location) 'models'`，讓下載的模型使用已排除的本機目錄。B 以官方教學的 YAMNet v1 為基準，支援從本機 SavedModel 路徑載入以便離線 Demo。[官方 YAMNet 教學](https://www.tensorflow.org/hub/tutorials/yamnet)

## Team Members（團隊分工）

| 組員 | GitHub Username | 負責功能 |
| --- | --- | --- |
| A | [@leahcimm](https://github.com/leahcimm) | 音訊擷取與前處理 |
| B | [@paige666](https://github.com/paige666) | AI 聲音辨識 |
| C | [@Yuki-AGI](https://github.com/Yuki-AGI) | 情境與智慧警示 |
| D | [@tzuyu812](https://github.com/tzuyu812) | 網頁介面與系統整合 |
| E | [@hwaa815](https://github.com/hwaa815) | 事件紀錄、分析與整合驗證 |

## 開發文件

- [協作流程與分支](docs/CONTRIBUTING.md)
- [模組介面與 Mock Data](docs/interfaces.md)
- [分工、交付與驗收](docs/development-plan.md)
