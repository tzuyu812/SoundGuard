# 開發計畫

| 組員 | GitHub Username | 負責路徑 | 第一版交付與驗收 |
| --- | --- | --- | --- |
| A | [@leahcimm](https://github.com/leahcimm) | `soundguard/audio.py` | 本機麥克風啟停、切段、重取樣及波形與頻譜。提供符合契約的音訊，並測試重疊視窗及停止後釋放裝置。 |
| B | [@paige666](https://github.com/paige666) | `soundguard/classifier.py` | 載入 YAMNet、輸出分類分數與類別映射。提供 16 kHz 合成音訊推論步驟及映射測試。 |
| C | [@Yuki-AGI](https://github.com/Yuki-AGI) | `soundguard/alert_engine.py`、`config/sound_rules.json` | 情境、分級、防誤報、重複警示及確認。以合成分類序列測試狀態轉換。 |
| D | [@tzuyu812](https://github.com/tzuyu812) | `app.py`、`soundguard/ui.py`、`soundguard/controller.py`（整合） | Streamlit 入口、操作控制、波形和視覺警示。以 Mock Data 驗證畫面，警示同時使用文字和顏色，並檢查鍵盤操作。 |
| E | [@hwaa815](https://github.com/hwaa815) | `soundguard/events.py`、`soundguard/analytics.py` | SQLite 歷史事件、統計資料及模型評估。以暫存資料庫驗證寫入、確認、查詢，整理供 D 使用的統計資料。 |

`soundguard/__init__.py` 初始化套件，`soundguard/contracts.py` 定義共用介面，`tests/fixtures.py` 提供可獨立使用的合成資料。各組員在 `tests/` 維護各自的測試。上表的應用入口、規則設定和正式功能檔由負責組員加入。

第一版交付以台灣時間當日 **23:59 前提交可測試的 Pull Request** 為準。PR 需附測試步驟、結果及已知問題。

### 整合模組分工

`soundguard/controller.py` 暫定由 D 主責，負責啟停、佇列、背景工作、模組呼叫順序及狀態快照。`app.py` 建立並接上控制器，`ui.py` 負責 Streamlit 元件、操作與快照呈現。D 可先用 Mock 快照開發畫面。

A、B、C、E 各自負責所屬模組的介面相容性、資源管理及測試。E 另協助 12/13 的整合驗證。

| 日期（2026 年） | 里程碑 |
| --- | --- |
| 12/10 | A、B 第一版交付 |
| 12/11 | C 第一版交付 |
| 12/12 | D、E 第一版交付 |
| 12/13 | 整合收音、辨識、警示、UI 與 SQLite |
| 12/14～12/17 | 測試及修正，量測延遲、檢查誤報及歷史資料一致性 |
| 12/17 | 功能凍結 |
| 12/19 | 簡報及 Demo 準備完成 |
| 12/20 | 最終檢查 |

整合驗收在 Demo 電腦實測。連續監測時仍可操作、切換情境和確認警示，反覆啟停後麥克風可正常釋放，收到的警示與歷史資料一致。測試應記錄收音到畫面警示的延遲、佇列溢位情況，以及有標註的測試樣本上各類別的辨識結果。
