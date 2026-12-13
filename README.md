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

真實模式使用執行 Python 的電腦所連接的麥克風。請把 `.\models\yamnet` 換成已存在的 YAMNet SavedModel 目錄：

```powershell
$env:SOUNDGUARD_MODE = 'real'
$env:SOUNDGUARD_YAMNET_MODEL_DIR = (Resolve-Path '.\models\yamnet').Path
if (-not (Test-Path (Join-Path $env:SOUNDGUARD_YAMNET_MODEL_DIR 'saved_model.pb'))) {
    throw '找不到 saved_model.pb，請改用既有的 YAMNet SavedModel 目錄。'
}
.\.venv\Scripts\python.exe -m streamlit run app.py
```

開啟監測台後，按「開始監測」才會載入模型與開啟麥克風。歷史預設儲存在 `data/local/`，可在啟動前用 `SOUNDGUARD_DB_PATH` 指定另一個 SQLite 檔案路徑。要回到 Mock 模式，將 `SOUNDGUARD_MODE` 設為 `mock` 後重啟 Streamlit。

### 6. YAMNet 模型設定

YAMNet 透過 TensorFlow Hub 載入，首次使用時需要取得模型。

整合模型時，可在啟動前設定：

```powershell
$env:TFHUB_CACHE_DIR = Join-Path (Get-Location) 'models'
```

讓下載的模型使用已被 Git 排除的本機目錄 `models/`。

模型以官方教學的 YAMNet v1 為基準。設定 `SOUNDGUARD_YAMNET_MODEL_DIR` 後，B 直接讀取本機 SavedModel。沿用此設定執行 `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`，會以合成音訊與暫存 SQLite 執行正式接線測試。未指定本機模型的環境會略過這項測試。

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
