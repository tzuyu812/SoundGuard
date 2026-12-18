# SoundGuard

115-1 Python 程式設計期末專案 — 聽障者環境聲音即時警示系統

## 專案介紹（Project Overview）

SoundGuard 是一套以聽障者為主要使用對象的環境聲音即時警示系統，透過本機麥克風監測周遭聲音，使用 AI 模型辨識潛在危險聲音，並依據使用者所在情境提供分級視覺警示及事件紀錄。

本專案希望透過聲音辨識與視覺化介面，協助聽障者察覺日常生活中可能忽略的環境警訊。

本系統為安全輔助原型，無法保證辨識所有危險聲音，亦不能取代正式的安全警報設備。

### 專案範圍（MVP）

第一版使用執行 Python 的電腦所連接的麥克風進行收音，並透過 Streamlit 在瀏覽器呈現操作介面。

瀏覽器音訊串流、手機收音及背景監測等功能留待後續版本開發。

## 預計功能（Features）

- 即時環境聲音擷取與音訊前處理。
- AI 環境聲音辨識：
  - 汽車喇叭（Car Horn）
  - 煙霧警報器（Smoke Alarm）
  - 玻璃破裂（Glass Break）
- 一般、室內及室外情境模式。
- 低、中、高危險等級警示。
- 重複警示抑制與防誤報機制。
- 即時音訊波形及頻譜視覺化。
- 警示確認與歷史事件紀錄。
- 事件統計及模型辨識效果評估。
- 無障礙視覺警示與操作介面。

## 使用技術（Tech Stack）

| 技術／Python 套件 | 用途 |
| --- | --- |
| Python 3.11 | 主要開發語言 |
| SoundDevice | 麥克風即時音訊擷取 |
| NumPy | 音訊陣列及數值運算 |
| Librosa | 音訊前處理與重取樣 |
| TensorFlow | AI 模型推論 |
| TensorFlow Hub | 載入預訓練模型 |
| YAMNet | 環境聲音分類模型 |
| Streamlit | 網頁操作介面 |
| Plotly | 音訊與統計資料視覺化 |
| SQLite（sqlite3） | 警示事件儲存與查詢 |
| Pandas | 資料整理與統計分析 |
| Scikit-learn | 模型辨識效果評估 |
| Pytest | 單元測試與整合測試 |
| Git / GitHub | 版本控制與團隊協作 |

其中 YAMNet 為預訓練聲音分類模型，SQLite 使用 Python 內建的 `sqlite3` 模組。

Scikit-learn 與 Pytest 為開發及離線評估所需套件，不屬於正式執行環境的必要依賴。

## 專案結構（Project Structure）

目前已建立的專案基礎架構如下：

```text
SoundGuard/
├── .github/
│   └── pull_request_template.md  # PR 提交範本
├── docs/
│   ├── CONTRIBUTING.md           # Git 協作與開發規範
│   ├── development-plan.md       # 小組分工與開發時程
│   └── interfaces.md             # 模組介面與資料交換規格
├── soundguard/
│   ├── __init__.py
│   └── contracts.py              # 共用資料型別與參數
├── tests/
│   ├── __init__.py
│   └── fixtures.py               # 模擬測試資料
├── .gitignore                    # Git 檔案排除規則
├── README.md                     # 專案說明
├── requirements.txt              # 執行所需套件
└── requirements-dev.txt          # 開發與測試所需套件
```

各功能模組將依照小組分工陸續建立，詳細負責檔案請參考 [開發計畫](docs/development-plan.md)。

### 共用介面與資料契約

為了讓各組員能夠獨立開發，專案已事先建立以下內容：

| 檔案 | 用途 |
| --- | --- |
| `docs/interfaces.md` | 定義各模組的函式介面、輸入與輸出規格 |
| `soundguard/contracts.py` | 定義共用資料型別、音訊參數及警示狀態 |
| `tests/fixtures.py` | 提供可獨立使用的模擬測試資料（Mock Data） |

各組員開發時應遵守共用介面及資料契約，避免因資料格式不同而造成後續整合問題。

## 系統架構（System Architecture）

```text
環境聲音 / 麥克風
        │
        ▼
 A：音訊擷取與前處理
        │ AudioChunk
        ▼
 B：AI 聲音辨識
        │ ClassificationResult
        ▼
 C：情境與智慧警示
        │ AlertEvent
        ├──────────────────┐
        ▼                  ▼
 D：網頁介面          E：事件紀錄與分析
        │                  │
        ▼                  ▼
   視覺化警示          SQLite / 統計分析
```

以上為系統主要資料流。實際模組呼叫、背景工作、狀態管理及系統整合由 `controller.py` 負責協調。

## 開發環境（Getting Started）

本專案以以下環境作為開發與 Demo 基準：

- Windows x64
- Python 3.11（64 位元）
- CPU 模型推論
- Git

Windows 如遇 TensorFlow DLL 載入錯誤，請依官方安裝說明檢查 Visual C++ Redistributable。

參考：[TensorFlow 官方安裝說明](https://www.tensorflow.org/install/pip)

### 1. 下載專案

先安裝 Git 與 64 位元的 Python 3.11，再從預計存放專案的上層目錄開啟 Windows PowerShell。

```powershell
git clone https://github.com/tzuyu812/SoundGuard.git
Set-Location SoundGuard
py -3.11 --version
```

確認輸出為 `Python 3.11.x`。

若已經下載過專案，不需要重新 Clone，請切回 `main` 並取得最新版本：

```powershell
git switch main
git pull origin main
```

### 2. 建立 Python 虛擬環境

```powershell
py -3.11 -m venv .venv
```

若沒有 `py` 啟動器，可先使用 `python --version` 確認版本，再執行：

```powershell
python -m venv .venv
```

Python 本體應安裝在固定位置，避免使用 `%TEMP%` 或 `%LOCALAPPDATA%\Temp` 下的 Python 建立虛擬環境。Windows 清理暫存檔案時可能造成標準庫缺失，導致 Streamlit 或 TensorFlow 無法啟動。

使用 uv 的組員可將 Python 3.11 安裝至 uv 預設的固定目錄（Windows 通常為 `%APPDATA%\uv\python`）。先用 `uv python dir` 確認安裝位置，如有自訂 `UV_PYTHON_INSTALL_DIR`，請確認其指向非暫存目錄。

```powershell
uv python install 3.11.15 --no-bin
uv venv --python 3.11.15 --seed .venv
```

以上建環境指令適用於新環境。若舊環境已損壞，請先備份原本的 `.venv`，再建立新環境及重新安裝下節的依賴。

```powershell
.\.venv\Scripts\python.exe -c "import sys, codecs, encodings.utf_16_le, ftplib, ssl, sqlite3, asyncio, threading, venv; print(sys.base_prefix); print(codecs.lookup('utf-16-le').name)"
```

確認輸出的基礎 Python 路徑位於固定目錄，且標準庫皆能載入。

### 3. 安裝所需套件

開發人員**只需安裝 `requirements-dev.txt`**，它會一併安裝 `requirements.txt` 中的執行依賴。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

若只需要正式執行環境，則使用：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

TensorFlow 的下載與解壓縮需要較多時間及磁碟空間，請為下載快取與虛擬環境預留足夠空間。

TensorFlow Hub 所需的 TF-Keras 版本與 TensorFlow 對齊，並保留提供 `pkg_resources` 的 setuptools 版本。

### 4. 驗證開發環境

```powershell
.\.venv\Scripts\python.exe -m pip check
```

確認套件依賴沒有衝突後，測試共用資料契約與 Mock Data：

```powershell
.\.venv\Scripts\python.exe -c "from tests.fixtures import mock_audio_chunk; print(mock_audio_chunk()['samples'].shape)"
```

預期輸出：

```text
(15600,)
```

### 5. 啟動應用程式

預設為 Mock 模擬模式，可用合成資料操作介面：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

真實模式使用執行 Python 的電腦所連接的麥克風。請將完整的 YAMNet v1 SavedModel 放在專案的 `models/yamnet/`。該目錄已由 Git 排除，請保留在專案內，供日後重啟使用。

```powershell
$modelDir = Join-Path (Get-Location) 'models\yamnet'
foreach ($file in @('saved_model.pb', 'variables\variables.index',
                    'variables\variables.data-00000-of-00001', 'assets\yamnet_class_map.csv')) {
    if (-not (Test-Path -LiteralPath (Join-Path $modelDir $file) -PathType Leaf)) {
        throw "YAMNet 模型不完整，缺少：$file。請補齊 models/yamnet/。"
    }
}
$env:SOUNDGUARD_MODE = 'real'
$env:SOUNDGUARD_AUDIO_MODE = 'auto'
$env:SOUNDGUARD_YAMNET_MODEL_DIR = $modelDir
.\.venv\Scripts\python.exe -m streamlit run app.py --server.fileWatcherType=none --runner.postScriptGC=false
```

上面的實機驗收指令會關閉開發用的檔案監看及 Streamlit 每輪結束時強制執行的完整垃圾回收，減少載入 TensorFlow 和定時更新時的額外工作。Python 自動回收仍啟用。修改程式後需手動重啟，開發時可移除這兩個選項。

開啟監測台後，按「開始監測」才會載入模型與開啟麥克風。歷史預設儲存在 `data/local/`，可在啟動前用 `SOUNDGUARD_DB_PATH` 指定另一個 SQLite 檔案路徑。要回到 Mock 模式，將 `SOUNDGUARD_MODE` 設為 `mock` 後重啟 Streamlit。

#### 選擇音訊裝置與診斷

在專案根目錄先列出本機音訊裝置，依輸出填入裝置索引或 Host API。以下設定只影響從同一個 PowerShell 啟動的程序。

```powershell
.\.venv\Scripts\python.exe -m soundguard.audio --list-devices
# 選用：以實際列出的裝置索引替換下方的值
# $env:SOUNDGUARD_AUDIO_DEVICE = '9'
# $env:SOUNDGUARD_AUDIO_HOSTAPI = 'WASAPI'
.\.venv\Scripts\python.exe -m soundguard.audio --diagnose --duration 5 --gil-stress
```

| 環境變數 | 設定值 |
| --- | --- |
| `SOUNDGUARD_AUDIO_DEVICE` | 裝置索引或名稱。省略時依 A 的預設選擇流程使用裝置，Windows 優先嘗試 WASAPI。 |
| `SOUNDGUARD_AUDIO_HOSTAPI` | 可指定 `WASAPI`、`MME` 等。若同時指定裝置，兩者必須相符。診斷 CLI 可用 `--device` 與 `--hostapi` 縮小比較範圍。 |
| `SOUNDGUARD_AUDIO_MODE` | 正式介面預設 `auto`，也可指定 `read` 或 `callback`。以診斷 CLI 比較兩種模式時，CLI 會明確試跑兩種模式。 |
| `SOUNDGUARD_AUDIO_SAMPLERATE`、`SOUNDGUARD_AUDIO_LATENCY` | 可分別指定輸入取樣率和 `low`、`high` 或秒數。省略時使用 A 的預設策略，交給模型的視窗仍為 16 kHz。 |

真實模式下，在「即時監測 → 監測診斷」可分別查看 PortAudio overflow、A 的原始佇列丟棄及 D 的推論視窗丟棄。五秒診斷只反映短時間的音訊擷取與 GIL 壓力。完整 Streamlit 與 YAMNet 負載需另行驗收。

#### Windows 收音異常排查

若麥克風可以啟動，但播放警報聲時波形微弱或辨識結果持續為空，請先確認 Windows 的輸入設定。

1. 開啟「設定 → 系統 → 音效 → 輸入裝置 → 麥克風排列 → 進階設定 → 音訊增強」，將音訊增強設為「關閉」。不同 Windows 版本或驅動程式的選單名稱可能略有差異。
2. 確認選到實際使用的麥克風，輸入未靜音，並檢查麥克風音量及 Windows 的輸入測試指示。音訊增強、降噪及語音強化可能抑制非人聲的環境聲音，影響危險聲音辨識。
3. 停止網站監測後，使用 `soundguard.audio` 診斷 CLI 比較 MME 與 WASAPI。裝置索引因電腦而異，請以實際清單為準。

```powershell
.\.venv\Scripts\python.exe -m soundguard.audio --list-devices
.\.venv\Scripts\python.exe -m soundguard.audio --diagnose --hostapi MME --duration 5
.\.venv\Scripts\python.exe -m soundguard.audio --diagnose --hostapi WASAPI --duration 5
```

如 MME 收音較適合目前裝置，可在正式啟動指令之前設定 `$env:SOUNDGUARD_AUDIO_HOSTAPI = 'MME'`，也可依裝置清單設定 `SOUNDGUARD_AUDIO_DEVICE`。切換裝置前請停止監測並重新啟動 Streamlit。若同時指定兩個設定，請確認裝置與 Host API 相符。

關閉音訊增強後，已有 Windows MME 實機測試成功辨識煙霧警報器並觸發高危險警示。不同裝置及環境仍需分別測試，分類分數也不能直接解讀為模型準確率。

#### 實體麥克風驗收

先確認播放裝置確實能出聲，或用另一台裝置在麥克風附近播放。監測使用麥克風，不會直接讀取 Windows 播放的音訊。若「監測診斷」的已處理視窗與空結果一起增加，請開啟「進階音訊分析」，比較播放前後的峰值和 RMS。若兩者都沒有明顯變化，請先檢查輸出靜音、耳機、輸入裝置及麥克風硬體開關。

同一程序中的分頁共用已載入的模型。切換模型路徑後請重新啟動 Streamlit。換分頁前先按「停止監測」並等候「已停止」，可避免等待舊分頁的心跳逾時。

如要隔離驗收事件，先設定 `$env:SOUNDGUARD_DB_PATH = Join-Path $env:TEMP ('soundguard-demo-' + [guid]::NewGuid() + '.sqlite3')`，再用上面的真實模式指令啟動。開始監測後播放已準備的短音檔，確認分類與警示、歷史及確認狀態，再停止並重新啟動一次。最後關閉正在監測的分頁，等待 20 秒心跳寬限及裝置清理，在新分頁確認能再次啟動。若 UI 回報裝置釋放不明，先停止並重啟整個 Python 程序。

### 6. YAMNet 模型設定

YAMNet 透過 TensorFlow Hub 載入，首次使用時需要取得模型。

整合模型時，可在啟動前設定：

```powershell
$env:TFHUB_CACHE_DIR = Join-Path (Get-Location) 'models'
```

讓下載的模型使用已被 Git 排除的本機目錄 `models/`。

模型以官方教學的 YAMNet v1 為基準。若已下載，請保留完整 SavedModel 目錄（含 `saved_model.pb`、`variables/` 和類別表資源），並將 `SOUNDGUARD_YAMNET_MODEL_DIR` 指向該目錄。B 會直接讀取本機模型。沿用此設定執行 `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`，會以合成音訊與暫存 SQLite 執行正式接線測試。未指定本機模型的環境會略過這項測試。

Windows 若出現 TensorFlow 的 `access violation` 診斷，請一併確認 Python 程序是否仍在執行、能否完成推論及測試退出碼。整合測試曾印出這類診斷，仍完成推論並以退出碼 `0` 結束。若程序實際中止，請保留當時的診斷與退出碼。

參考：[官方 YAMNet 教學](https://www.tensorflow.org/hub/tutorials/yamnet)

## 團隊分工（Team Members）

| 組員 | GitHub Username | 負責功能 | 開發分支 |
| --- | --- | --- | --- |
| A | [@leahcimm](https://github.com/leahcimm) | 音訊擷取與前處理 | `feature/audio` |
| B | [@paige666](https://github.com/paige666) | AI 聲音辨識 | `feature/classifier` |
| C | [@Yuki-AGI](https://github.com/Yuki-AGI) | 情境與智慧警示 | `feature/alert-engine` |
| D | [@tzuyu812](https://github.com/tzuyu812) | 網頁介面與系統整合 | `feature/ui` |
| E | [@hwaa815](https://github.com/hwaa815) | 事件紀錄、分析與整合驗證 | `feature/analytics` |

詳細工作項目、交付日期及驗收條件請參考：

- [GitHub Issues](https://github.com/tzuyu812/SoundGuard/issues)
- [小組開發計畫](docs/development-plan.md)

## 團隊開發流程（Development Workflow）

### 1. 開發前準備

開始開發前，請先閱讀：

- `README.md`：專案介紹及環境設定。
- `docs/interfaces.md`：模組介面及資料交換規格。
- `docs/development-plan.md`：小組分工與開發時程。
- `docs/CONTRIBUTING.md`：Git 協作規範。
- GitHub Issues：各組員負責的工作項目及驗收條件。

### 2. 建立個人開發分支

每位組員開始開發前，請先取得最新的 `main`：

```powershell
git switch main
git pull origin main
```

再依照自己的分工建立對應的 Feature Branch。

以下以 A 組員為例：

```powershell
git switch -c feature/audio
```

其他組員請替換為自己負責的分支名稱。

請勿直接在 `main` 分支進行功能開發。

### 3. 使用 Mock Data 平行開發

本專案採用模組化設計，各組員可以同時開發，不需要等待其他模組完成。

目前提供以下模擬資料：

| 函式 | 模擬資料 | 適用模組 |
| --- | --- | --- |
| `mock_audio_chunk()` | 合成靜音音訊 | 音訊處理、AI 辨識、UI |
| `mock_classification()` | 汽車喇叭分類結果 | 智慧警示 |
| `mock_alert_event()` | 高危險警示事件 | UI、事件紀錄與分析 |

使用範例：

```python
from tests.fixtures import mock_audio_chunk

chunk = mock_audio_chunk()

print(chunk["sample_rate_hz"])
print(chunk["samples"].shape)
```

預期輸出：

```text
16000
(15600,)
```

各組員可先透過 Mock Data 驗證自己的功能，待其他模組完成後，再進行正式系統整合。

目前提供的 Mock Data 為獨立測試資料，主要用於驗證資料格式及模組功能，不代表真實聲音辨識結果。

若需要修改共用介面或資料契約，請先與相關組員討論，避免影響其他模組。

### 4. 提交程式碼與 Pull Request

完成階段性功能並測試後，將修改提交至自己的分支。

以下以 A 組員為例：

```powershell
git status
git add .
git commit -m "feat: implement audio capture"
git push -u origin feature/audio
```

接著至 GitHub 建立 Pull Request（PR），目標分支為 `main`。

PR 請依照範本填寫：

- 修改內容。
- 使用的 Python 套件及用途。
- 測試方式與結果。
- 已知問題。
- 對應的 GitHub Issue。

PR 須經至少一位其他組員 Review，確認無問題後再合併。

若只是階段性開發，可使用 `Refs #Issue編號` 關聯 Issue；若已完成所有驗收條件，可使用 `Closes #Issue編號`，於 PR 合併後自動關閉 Issue。

## 隱私與資料管理（Privacy）

本專案為公開 Repository，請勿提交以下內容：

- 私人原始錄音。
- API Key、密碼及其他機密資訊。
- `.env` 等私人環境設定。
- Python 虛擬環境。
- 本機 AI 模型及快取。
- 本機 SQLite 資料庫。
- 診斷輸出 CSV（預設放在 `diag_out/`），以及可能含私人環境資訊的其他診斷資料。

相關檔案已透過 `.gitignore` 設定排除規則，但提交前仍應確認 Git 暫存區內容。

系統規劃僅儲存警示事件及相關資訊，不儲存使用者的原始錄音。

## 開發文件（Documentation）

| 文件 | 內容 |
| --- | --- |
| [CONTRIBUTING.md](docs/CONTRIBUTING.md) | 協作流程、Git 分支及 PR 規範 |
| [interfaces.md](docs/interfaces.md) | 模組介面、資料契約與 Mock Data |
| [development-plan.md](docs/development-plan.md) | 小組分工、開發時程及驗收標準 |
| [GitHub Issues](https://github.com/tzuyu812/SoundGuard/issues) | 功能開發任務與問題追蹤 |

## 目前進度（Project Status）

- [x] 建立 GitHub Repository
- [x] 確認專案主題與功能範圍
- [x] 確認小組分工
- [x] 建立專案基礎架構
- [x] 建立 Python 依賴清單
- [x] 驗證基礎開發環境
- [x] 定義模組介面與共用資料契約
- [x] 建立 Mock Data
- [x] 建立團隊協作規範
- [ ] 音訊擷取與前處理
- [ ] AI 聲音辨識
- [ ] 情境與智慧警示
- [ ] 網頁介面與系統控制器
- [ ] 事件紀錄與資料分析
- [ ] 系統整合與測試
- [ ] 期末簡報與 Demo

---

國立臺灣海洋大學｜115-1 Python 程式設計期末專案
