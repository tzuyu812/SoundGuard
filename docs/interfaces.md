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
| A | D 以 `AudioCapture(on_error=..., on_gap=...)` 接收背景前處理視窗及斷點。使用 `start(on_chunk)`、`stop() -> ReleaseResult`、`last_release_result`、`device_released`、`input_overflows` 及 `dropped_blocks`；頻譜使用 `compute_spectrum(chunk)`。裝置及模式採用 A 的環境變數設定。 |
| B | D 取得麥克風鎖後，在背景呼叫 `classifier.load_model()`、`classifier.classify(chunk)`。同一 Python 程序的控制器共用 B 的預設模型，音訊、警示引擎及畫面狀態仍分屬各工作階段。啟動程序前以 `SOUNDGUARD_YAMNET_MODEL_DIR` 指定本機 SavedModel。 |
| C | `AlertEngine.evaluate(result, mode, detected_at)` 回傳零或多筆新事件。D 在斷點呼叫 `AlertEngine.break_continuity()` 清除連擊，保留冷卻及既有事件。正式模式以 E 回傳的已提交資料為確認依據。 |
| D | `render() -> None` 由 `app.py` 呼叫。畫面送出操作並讀取下文的監測快照，可先以提供同一組介面的 Mock 開發。 |
| E | D 的 `SQLiteEventStore` 將同一資料庫路徑傳給 `save_event`、`get_event`、`load_event_snapshot` 及 `acknowledge_event`。E 負責連線與交易。歷史顯示最近 100 筆，待確認清單保留所有未確認事件，類別統計由 E 的 `summarize(events)` 整理。 |

A、B、C、E 透過契約交換資料，依序為 A → B → C → E。應用入口負責接線，各功能模組只匯入必要的共用型別，避免彼此循環匯入。

A 在重置重取樣與視窗緩衝後，依序呼叫 `on_gap` 及斷點後的 `on_chunk`。D 將旗標附在斷點後第一個入列視窗，消費端於警示判斷前呼叫 `break_continuity()`。D 的推論佇列只保留最新兩窗，丟棄最舊視窗時會標記下一個保留視窗。時間戳異常仍是斷點的防護條件。診斷計數可先於相應視窗出現，因此不拿全域計數決定斷點順序。

D 從快照的 `latest_audio` 取得最近的 `AudioChunk`，以樣本索引除以 `sample_rate_hz` 取得相對秒數。若需要減少 Plotly 資料量，時間和振幅使用同一組索引降採樣。頻譜在背景用同一個音訊視窗計算，結果依序為 `frequencies_hz` 和 `magnitudes`，兩者皆為等長且值有限的一維 `float32` 陣列。頻率由 0 至 Nyquist 頻率遞增，振幅為非負線性值。尚無頻譜或未啟用時，快照以 `None` 表示。

## Streamlit 與背景工作

本機採單一監測流程。A 依裝置及 `SOUNDGUARD_AUDIO_MODE` 選擇 blocking read 或 callback；兩種模式都先交付原始音訊區塊，再於背景完成重取樣及切段。輸入佇列滿時保留較新的資料並累計丟棄數。D 的工作執行緒序列化分類、警示決策和確認命令，SQLite 連線由其所屬執行緒開啟和關閉。

即時警示可先以「尚未儲存」顯示，與已儲存的待確認事件一起按危險等級排序。尚未確認儲存結果的警示無法確認，也不列入歷史。寫入或補寫成功後，D 按 `event_id` 讀取儲存端的最終紀錄，再更新歷史及待確認快照。確認操作同樣以已提交的結果更新畫面，並保留第一次確認時間。真實模式的「重新整理歷史紀錄」會在背景更新已儲存事件和待確認事件。

D 使用固定位置及固定函式身分的單一 `st.fragment(run_every=0.5)` 定期送出心跳並讀取最新快照。Real 的 `needs_polling` 與快照一起在鎖內取樣。監測、停止清理或背景讀寫事件期間持續刷新，背景工作結束後保留相同 fragment 身分並停用計時器。只有輪詢需求改變時才要求整頁重跑，完整重跑時同步功能區選取狀態。控制項、警示、功能區、分類、診斷及圖表皆由同一 fragment 建立與更新，避免跨版面的外部 placeholder。即時頁開啟進階分析時，波形及頻譜使用相同的音訊視窗，新圖表資料的更新間隔至少一秒。進階分析開關保留在同一 Session。Streamlit 操作留在畫面執行緒，背景工作透過佇列和快照交換資料。啟動、停止控制可重複呼叫，畫面重跑沿用同一個控制器。停止由背景流程釋放音源並結束工作，畫面回報進度與異常。歷史查詢由背景工作處理，避免畫面等待資料庫。[Streamlit fragment](https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment) · [Streamlit 執行緒說明](https://docs.streamlit.io/develop/concepts/design/multithreading)

### UI 與背景工作的最小介面

以下是供整合與 Mock 使用的介面草案。畫面呼叫 `start() -> None`、`stop() -> None`、`set_mode(mode: Mode) -> None` 或 `acknowledge(event_id: str) -> None` 表達操作，背景端處理後以 `get_snapshot() -> MonitoringSnapshot` 回報。畫面呼叫立即返回。已經啟動或正在啟動時再次啟動，以及已停機或正在停止時再次停止，皆不重複建立或關閉資源。停止期間先完成清理，再接受新的啟動。

停止時捨棄尚未進入警示判斷的音訊。已進入警示判斷的事件可完成儲存，之後停止處理新音訊。情境切換從下一個出列的視窗生效，事件保留該次判斷採用的情境。D 在既有 6 秒外層期限內等待 A 的釋放結果。只有 `ReleaseResult` 確認串流關閉、工作執行緒停止、裝置已釋放，且 `device_released` 為真時，才解除程序內的麥克風鎖。清理逾時、`release_failed` 或結果不明時，監測工作結束並回報異常，保留麥克風所有權直到重啟 SoundGuard 的 Python 程序。啟動失敗後若確認已釋放，則可重試。

| 快照欄位 | 格式 |
| --- | --- |
| `status` | `stopped`、`starting`、`running`、`stopping` 或 `error`。 |
| `mode` | 目前已套用的 `Mode`。 |
| `latest_audio`、`spectrum` | 分別為最近的 `AudioChunk` 與上述頻譜陣列組。缺少資料時，各自填 `None`。 |
| `recent_events` | `list[AlertEvent]`，依偵測時間由新到舊排序，無事件時為空清單。 |
| `pending_events` | 真實模式的所有已儲存待確認事件，不受歷史顯示筆數限制。Mock 使用 `None`，由畫面從模擬歷史取得待確認事件。 |
| `unsaved_events` | 仍待確認儲存結果的即時警示。 |
| `dropped_blocks` | `int`，本次監測中因佇列滿而捨棄的原始音訊區塊數。 |
| `input_overflows` | `int`，本次監測由 PortAudio 回報的輸入 overflow 次數。與 A 原始佇列及 D 推論視窗的丟棄數分開。 |
| `dropped_windows` | `int`，D 的推論佇列滿時捨棄的完整音訊視窗數，與原始區塊數分開記錄。 |
| `error` | 供畫面顯示的簡短錯誤訊息 `str`，無錯誤時為 `None`。開發診斷資訊另寫本機日誌。 |

正式模式由跨功能區共用的監測 fragment 每 0.5 秒送出 `heartbeat()`。連續 20 秒未收到刷新時，背景工作呼叫既有停止流程。短暫斷線後若恢復原 Session，可接續監測。逾時後需手動開始。模型正在載入時會取消後續開啟麥克風，載入函式本身會正常返回後結束。

推論期間以 `inference_in_progress` 表示正在處理。新視窗的音訊、頻譜、分類、警示及完成診斷一併發布。新偵測的高危險事件另由 UI 依事件 ID 播報，SQLite 歷史刷新不會重新播報。

背景刷新呼叫 `SQLiteEventStore.load_event_snapshot(limit)`，由 E 的 `events.load_event_snapshot(limit, db_path=...)` 在同一 SQLite 讀取交易取得 `history` 與 `unacknowledged`。D 一次發布兩份清單。其他 Session 若在讀取期間確認事件，本次兩份清單仍會反映同一時間點，下一次刷新可看到新的確認狀態。

快照各欄對應同一時點，已發佈的資料由 UI 唯讀使用。發生模型、音訊裝置或資料庫的致命錯誤時，停止背景工作並清理資源，保留錯誤狀態供 UI 顯示。音訊計數集中在預設收合的「監測診斷」。A 的佇列以原始音訊區塊計數，D 的佇列以完整推論視窗計數。

## Mock Data

```python
from tests.fixtures import mock_alert_event, mock_audio_chunk, mock_classification

audio = mock_audio_chunk()
classification = mock_classification()
event = mock_alert_event()
```

每次呼叫都會取得全新的資料。音訊 fixture 是合成靜音，分類 fixture 是獨立的喇叭輸出，警示 fixture 對應這筆假分類。A、B 可使用音訊測試輸入；C 可直接使用假分類；D、E 可使用假事件測試呈現、查詢與更新。
