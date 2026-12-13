# 模組介面

共用資料契約定義於 `soundguard/contracts.py`，使用 Python 3.11 的 `TypedDict`。下列欄位皆須提供，帶 `None` 的欄位允許空值。各模組在接收外部輸入時檢查資料，型別提示本身不執行驗證。

## A 到 B 的音訊

`AudioChunk` 包含唯一的 `chunk_id`、第一個取樣的 `captured_at`、固定為 16000 的 `sample_rate_hz`，以及 `samples`。時間使用帶時區的 UTC `datetime`。樣本為一維 NumPy `ndarray`，dtype 為 `float32`，形狀為 `(15600,)`，單聲道、有限值且介於 −1 至 1。A 負責轉單聲道、重取樣與切段。發佈視窗後由接收端唯讀使用，A 應避免重用陣列導致舊資料被覆寫。

YAMNet 接收 16 kHz 單聲道波形。模型的 log-mel patch 為 0.96 秒，patch hop 為 0.48 秒。因為 STFT 最後一幀涵蓋額外的音訊，首個完整 patch 使用 0.975 秒的波形。MVP 每次送 15,600 樣本，每次前進 7,680 樣本，兩個輸入視窗重疊 7,920 樣本。開始監測時先累積一個完整視窗。[YAMNet 模型說明與參數](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)

## B 到 C 的分類

`ClassificationResult` 包含原始 `chunk_id` 和依分數遞減排列的 `predictions`。每筆 `Prediction` 包含 `label_id` 與 0 至 1 的有限 Python `float` 分數。每個專案類別最多回傳一筆。無對應結果時回傳空清單。分數是模型對聲音類別的輸出，尚未校準成危險發生機率。

B 透過 YAMNet 的 `class_map_path()` 讀取類別表，依原始類別索引及 MID 明確映射為 `car_horn`、`smoke_alarm`、`glass_break`。同一專案類別若有多個對應來源，MVP 取最大分數。C 負責依情境判斷門檻，B 保留映射後的分數供 C 使用。模型首次載入於背景完成，推論輸出使用 `scores`，模型已內建特徵轉換。[TensorFlow Hub YAMNet 教學](https://www.tensorflow.org/hub/tutorials/yamnet)

| 專案類別 | 上游類別表中的起始映射 |
| --- | --- |
| `car_horn` | 索引 302，`/m/0912c9`（Vehicle horn, car horn, honking） |
| `smoke_alarm` | 索引 393，`/m/01y3hg`（Smoke detector, smoke alarm） |
| `glass_break` | 索引 437，`/m/07rn7sz`（Shatter） |

B 以載入模型附帶的類別表核對 MID 與索引。Shatter 涵蓋可能由其他材質造成的破裂聲，E 應用玻璃破裂及其他材質的測試樣本量測誤報。[YAMNet 原始類別表](https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv)

## C 到 D、E 的警示

`AlertEvent` 具備唯一的 `event_id`、觸發的 `chunk_id`、`detected_at`、`label_id`、`score`、`level`、`mode`、`status` 和 `acknowledged_at`。危險等級為 `low`、`medium`、`high`。模式初定 `general`、`indoor`、`outdoor`。事件保留觸發當下的模式。

C 在命中規則後建立 `active` 事件，`acknowledged_at` 初始為 `None`。防誤報、冷卻時間與重複偵測由 C 處理，冷卻期間被抑制的分類不產生事件。使用者確認時，用原 `event_id` 改為 `acknowledged` 並寫入 UTC 時間。重複確認沿用第一次的確認時間。確認表示使用者已看見警示。後續獨立觸發的新事件使用新 ID。

## SQLite 儲存

E 負責 `events` 表。鍵值和欄名與 `AlertEvent` 對應。

| SQLite 型別 | 欄位 |
| --- | --- |
| TEXT PRIMARY KEY NOT NULL | `event_id` |
| TEXT NOT NULL | `chunk_id`、`detected_at`、`label_id`、`level`、`mode`、`status` |
| REAL NOT NULL | `score` |
| TEXT 或 NULL | `acknowledged_at` |

時間用固定長度的 ISO 8601 UTC 字串，包含六位小數和 `Z`，例如 `2026-12-10T12:00:01.000000Z`。讀回時轉成帶時區 UTC `datetime`，D 以本機台灣時間顯示，可用固定 UTC+08:00 避免 Windows 需要額外時區資料套件。資料庫放在 `data/local/`。事件重送依主鍵去重，確認在交易中更新同一列，已確認事件應保留原確認時間，較舊的 `active` 重送也不回退狀態。本機資料庫只存事件中繼資料。

## 建議呼叫介面

| 模組 | 呼叫方式 |
| --- | --- |
| A | D 使用 `AudioCapture(on_error=...)` 的 `start(on_chunk)`、`stop()`、`state`、`dropped_blocks`。視窗由 A 的背景前處理交付，頻譜使用 `compute_spectrum(chunk)`。 |
| B | D 在背景呼叫 `SoundClassifier.load_model()`、`classify(chunk)`。同一控制器停止再開始時沿用模型。指定 `SOUNDGUARD_YAMNET_MODEL_DIR` 可直接使用本機 SavedModel。 |
| C | `AlertEngine.evaluate(result, mode, detected_at)` 回傳零或多筆新事件。D 在斷點呼叫 `AlertEngine.break_continuity()` 清除連擊，保留冷卻及既有事件。正式模式以 E 回傳的已提交資料為確認依據。 |
| D | `render() -> None` 由 `app.py` 呼叫。畫面送出操作並讀取下文的監測快照，可先以提供同一組介面的 Mock 開發。 |
| E | D 的 `SQLiteEventStore` 將同一資料庫路徑傳給 `save_event`、`get_event`、`list_events`、`list_unacknowledged` 及 `acknowledge_event`。E 負責逐次開關連線與提交交易。歷史顯示最近 100 筆、待確認事件另外查詢，類別統計由 E 的 `summarize(events)` 整理。 |

A、B、C、E 透過契約交換資料，依序為 A → B → C → E。應用入口負責接線，各功能模組只匯入必要的共用型別，避免彼此循環匯入。

A 目前在原始音訊溢位時會重置重取樣與視窗緩衝。D 依區塊遺失量、視窗時間間距及推論佇列丟棄判斷斷點。A 的獨立斷點通知和明確的裝置釋放結果仍待接入，現階段沿用 D 的清理期限與所有權保護。

D 從快照的 `latest_audio` 取得最近的 `AudioChunk`，以樣本索引除以 `sample_rate_hz` 取得相對秒數。若需要減少 Plotly 資料量，時間和振幅使用同一組索引降採樣。頻譜在背景用同一個音訊視窗計算，結果依序為 `frequencies_hz` 和 `magnitudes`，兩者皆為等長且值有限的一維 `float32` 陣列。頻率由 0 至 Nyquist 頻率遞增，振幅為非負線性值。尚無頻譜或未啟用時，快照以 `None` 表示。

## Streamlit 與背景工作

本機 MVP 採單一監測流程。SoundDevice callback 只交付原始音訊區塊，具體的重取樣、切段及推論移到背景工作。使用有界緩衝與非阻塞交付，輸入塞滿時保留較新的資料並累計遺失量。若原始音訊區塊遺失，切段端清除不連續的重疊緩衝。工作執行緒序列化分類、警示決策和確認命令，SQLite 連線由其所屬執行緒開啟和關閉。

即時警示可先以「尚未儲存」顯示，與已儲存的待確認事件一起按危險等級排序。尚未確認儲存結果的警示無法確認，也不列入歷史。寫入或補寫成功後，D 按 `event_id` 讀取儲存端的最終紀錄，再更新歷史及待確認快照。確認操作同樣以已提交的結果更新畫面，並保留第一次確認時間。真實模式的「重新整理歷史紀錄」會在背景更新已儲存事件和待確認事件。

D 使用 `@st.fragment(run_every=0.5)` 定期讀取最新快照，更新監測狀態與警示。即時監測頁面開啟進階分析時，圖表每秒檢查一次，在有新視窗時重繪。進階分析開關保留在同一 Session。Streamlit 操作留在畫面執行緒，背景工作透過佇列和快照交換資料。啟動、停止控制可重複呼叫，畫面重跑沿用同一個控制器。停止由背景流程釋放音源並結束工作，畫面回報進度及異常。歷史查詢由背景工作處理，避免畫面等待資料庫。[Streamlit fragment](https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment) · [Streamlit 執行緒說明](https://docs.streamlit.io/develop/concepts/design/multithreading)

### UI 與背景工作的最小介面

以下是供整合與 Mock 使用的介面草案。畫面呼叫 `start() -> None`、`stop() -> None`、`set_mode(mode: Mode) -> None` 或 `acknowledge(event_id: str) -> None` 表達操作，背景端處理後以 `get_snapshot() -> MonitoringSnapshot` 回報。畫面呼叫立即返回。已經啟動或正在啟動時再次啟動，以及已停機或正在停止時再次停止，皆不重複建立或關閉資源。停止期間先完成清理，再接受新的啟動。

停止時捨棄尚未進入警示判斷的音訊。已進入警示判斷的事件可完成儲存，之後停止處理新音訊。情境切換從下一個出列的視窗生效，事件保留該次判斷採用的情境。若音訊裝置清理逾時或釋放結果無法確認，監測工作結束並回報異常，程序仍保留麥克風所有權。使用者須停止並重新啟動 SoundGuard 的 Python 程序才能再次收音。

| 快照欄位 | 格式 |
| --- | --- |
| `status` | `stopped`、`starting`、`running`、`stopping` 或 `error`。 |
| `mode` | 目前已套用的 `Mode`。 |
| `latest_audio`、`spectrum` | 分別為最近的 `AudioChunk` 與上述頻譜陣列組。缺少資料時，各自填 `None`。 |
| `recent_events` | `list[AlertEvent]`，依偵測時間由新到舊排序，無事件時為空清單。 |
| `pending_events` | 真實模式的所有已儲存待確認事件，不受歷史顯示筆數限制。Mock 使用 `None`，由畫面從模擬歷史取得待確認事件。 |
| `unsaved_events` | 仍待確認儲存結果的即時警示。 |
| `dropped_blocks` | `int`，本次監測中因佇列滿而捨棄的原始音訊區塊數。 |
| `dropped_windows` | `int`，D 的推論佇列滿時捨棄的完整音訊視窗數，與原始區塊數分開記錄。 |
| `error` | 供畫面顯示的簡短錯誤訊息 `str`，無錯誤時為 `None`。開發診斷資訊另寫本機日誌。 |

正式模式由跨功能區共用的監測 fragment 每 0.5 秒送出 `heartbeat()`。連續 20 秒未收到刷新時，背景工作呼叫既有停止流程。短暫斷線後若恢復原 Session，可接續監測。逾時後需手動開始。模型正在載入時會取消後續開啟麥克風，載入函式本身會正常返回後結束。

推論期間以 `inference_in_progress` 表示正在處理。新視窗的音訊、頻譜、分類、警示及完成診斷一併發布。新偵測的高危險事件另由 UI 依事件 ID 播報，SQLite 歷史刷新不會重新播報。

待 E 提供單一 SQLite 讀取交易的查詢後，D 會從 `SQLiteEventStore` 接入，並由 `RealController._reload_history()` 一次發布查詢結果。建議介面為 `read_history_snapshot(limit: int) -> tuple[list[AlertEvent], list[AlertEvent]]`，第一項是最近 `limit` 筆事件，第二項是完整待確認清單。目前兩項仍是分開讀取。

快照各欄對應同一時點，已發佈的資料由 UI 唯讀使用。發生模型、音訊裝置或資料庫的致命錯誤時，停止背景工作並釋放資源，保留錯誤狀態供 UI 顯示，直到使用者重新啟動。佇列容量以原始音訊區塊數設定。A 與整合者在確認 callback 區塊長度後決定上限，並於 12/13 整合時實測延遲及溢位。

## Mock Data

```python
from tests.fixtures import mock_alert_event, mock_audio_chunk, mock_classification

audio = mock_audio_chunk()
classification = mock_classification()
event = mock_alert_event()
```

每次呼叫都會取得全新的資料。音訊 fixture 是合成靜音，分類 fixture 是獨立的喇叭輸出，警示 fixture 對應這筆假分類。A、B 可使用音訊測試輸入；C 可直接使用假分類；D、E 可使用假事件測試呈現、查詢與更新。
