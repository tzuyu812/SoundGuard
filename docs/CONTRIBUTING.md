# 協作規範

以 `main` 為整合分支，各組員從最新的 `main` 建立自己的功能分支，透過 Pull Request 合併。

| 組員 | GitHub Username | 分支 |
| --- | --- | --- |
| A | [@leahcimm](https://github.com/leahcimm) | `feature/audio` |
| B | [@paige666](https://github.com/paige666) | `feature/classifier` |
| C | [@Yuki-AGI](https://github.com/Yuki-AGI) | `feature/alert-engine` |
| D | [@tzuyu812](https://github.com/tzuyu812) | `feature/ui` |
| E | [@hwaa815](https://github.com/hwaa815) | `feature/analytics` |

1. 從更新後的 `main` 切出功能分支，例如 `git switch -c feature/audio`。
2. 在自己的模組維護程式與測試。先使用共用 Mock Data 驗證邊界，遇到介面問題時邀請上下游組員一起確認。
3. 提交前檢查 `git status --short` 與 `git diff --cached`。私人錄音、密鑰、大型模型、虛擬環境及本機資料庫皆存於本機。
4. 開啟以 `main` 為目標的 PR，依範本提供測試方式、實際結果與已知問題。有新增依賴時附理由並請組員確認。
5. 請至少一位組員 review。若影響介面，請相依模組的組員一起 review，並在同一 PR 同步契約、文件及 Mock Data。

公開文件、程式碼、commit 及 Pull Request 中，組員識別使用 A～E 代號或 GitHub Username。請勿加入組員的真實姓名、學號或私人聯絡資訊。

第一版以台灣時間當日 23:59 前提交可測試的 Pull Request 為準。文件使用繁體中文，程式碼與檔名使用英文。期程與交付條件見[開發計畫](development-plan.md)。
