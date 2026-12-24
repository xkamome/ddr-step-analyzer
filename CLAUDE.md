# ddr-step-analyzer（DDR ステップ解析）— Claude Code 約定

用骨架（RTMPose Halpe26）分析 DDR 遊玩影片的踩點、重心、腳尖／腳跟，給出修正建議。本機 Python 後端＋瀏覽器介面，不用任何雲端 API。使用說明見 `README.md`（日文，GitHub 首頁）、`README.zh-TW.md`（中文）、`README.en.md`（英文，截圖在 `docs/images/en/`）、`はじめにお読みください.txt`（給日文使用者）與 `README_FIRST.txt`（給英文使用者）。

## 使用者與偏好
- 使用者是高階 DDR 玩家（15 級以上），也會把工具交給**不懂電腦的日文使用者**（Windows）。
- **只分析看得到踏板的影片**；貼地側拍（看不到踏板）不要分析（舊資料在 `data/_archive/`）。
- 介面日文／中文／英文：第一次依瀏覽器語言自動選（英→en、中→zh、其他→**日文**），之後記住使用者的選擇；修正建議也是三語。
- 英文用 **B1 程度＋DDR 術語**（panel、arrow、crossover、doublestep、stream、bar、chart）；重心一律譯作 **balance point**。
- 分析結果要標信心：單一斜角鏡頭只量得到重心在畫面水平方向的分量，畫面外的手是推估。

## 檔案與 source of truth
| 檔案 | 內容 |
|---|---|
| `ddrpose/pose.py` | 姿勢擷取（YOLOX＋RTMPose-x）、預覽轉檔、ffmpeg 定位、`--download-models` |
| `ddrpose/stabilize.py` | 鏡頭移動補償：**原則固定**，每 2.5 秒關鍵幀、位移 >3% 且下一關鍵幀確認才換段（分段常數，`motion.npz` 含 `ok`／`seg`／`ver`）；逐幀補償會讓九宮格抖 |
| `ddrpose/glow.py` | 踏板亮燈：累積圖→找四個箭頭板、逐幀亮燈、落地時亮起的板 |
| `ddrpose/analyze.py` | 主分析（三階段，見下）、重心分段模型、指標與**三語建議**（`_adv(..., (zh, ja, en))`；短標籤英文在 `EN`） |
| `ddrpose/contact.py` | 沒燈時的落地判定：特徵、numpy 版 GBDT 推論、取峰值；模型 `ddrpose/models/contact_gbdt.npz`（由 `experiments/learn_contact.py`＋`export_gbdt.py` 產生） |
| `ddrpose/events.py` | 重心大幅移動事件與三步配置統計 |
| `experiments/` | 精準度實驗（實驗 venv `%LOCALAPPDATA%\ddr-pose\venv-exp`，`experiments/py.sh`）；報告 `experiments/REPORT.md`；影片清單 `videos.local.json` 不進 git；腳部裁切擷取可搬到 Colab GPU：`experiments/foot/colab_pack.py pack` → `dist/colab_crop/`（notebook＋zip，使用者手動上傳到 Colab 暫存機，**影片不放 Google Drive**）→ 下載的結果用 `colab_pack.py unpack` 取回 |
| `server.py` | FastAPI、工作佇列、校正 API、心跳自動關閉；錯誤訊息 `_msg(ja, zh, en)`（介面用 `L()` 依語言顯示）；`analysis.json` 開頭的 `langs` 少了語言就自動重新分析 |
| `web/i18n.js` | **所有介面文字**（zh / ja / en）；後端短標籤的翻譯在 `VAL`；標點用 `paren`／`p.sep`／`p.colon`（中日全形、英文半形） |
| `web/app.js` | 介面（疊圖、俯視圖、時間軸、校正編輯、事件） |
| `tools/setup.ps1` | 給使用者的一鍵安裝（自動裝 Python 3.12、venv、模型） |
| `tools/make_package.py` | 打包 `dist/ddr-step-analyzer_*.zip`（發佈到 GitHub Releases） |

## 分析流程（analyze.py）
- 三階段，靠 calib dict 的內部欄位遞迴：stage 0 取得亮燈板位 → stage 1 分板腳跟基準、用亮燈擬合**腳部點離地高度 `_sole_h`**與腳長寬容 `_foot_ext`（自動校正時也微調九宮格）→ stage 2 最終。
- `calib.json` 只存使用者的 `points`（←↓↑→ 中心，參考幀座標）與 `foot_offset`（手動腳位置偏移，踏板座標），以及每支影片設定 `lights: false`（踏板不亮燈的機台，例：舊白框體的喇叭反光會被誤認成亮燈）、`hidden_arms`（不在畫面的手，`["R"]` 等）；設定由 `/api/videos/{id}/options` 寫入，重設校正時保留。底線開頭的欄位是內部用，不要寫進檔案。
- **非遊玩段不分析**（`_play_mask`）：沒抓到人、鏡頭對不上參考幀、雙腳離常站位置 >1.5 腿長的幀排除（例：拿手機拍結算畫面）；亮燈圖也只累積遊玩幀。
- 下一階段沿用上一階段的自動板位（`_source` 為 auto-glow／auto-feet 時用 `calib['points']`）。
- 以**踏板亮燈為標準答案**：步數與板位以亮燈為準，骨架判斷用哪個部位踩。
- **沒有亮燈可用**（`lights: false`，或亮燈起點每分鐘 < `LIGHTS_MIN_PER_MIN`）：箭頭板的步全部換成學習模型的步（`from_model`）；不要改回「骨架步＋模型補漏」（端到端留一支法 0.52 vs 0.59）。模型失敗時退回純骨架。
- 重心投影的垂直方向用身體軸線（`_body_vertical`），不用畫面垂直線。
- 想提升沒燈準確度：加更多「不同遊玩」的有燈影片重新訓練（學習曲線：遊玩次數還在進步，同一遊玩拉長不會）。
- 座標：踏板座標 x 往右、y 往後（↓），箭頭在 ±1；影像座標分「目前幀」與「參考幀」（`frames.M` 轉換），預覽檔解析度 ≠ 原始解析度。

## Windows 上的坑（都踩過）
- 主控台是 **cp932**：Python 輸出前 `sys.stdout.reconfigure(errors='replace')`。
- `tools/setup.ps1` 必須 **UTF-8 with BOM＋CRLF**（Windows PowerShell 5.1），`.bat` 用 CRLF；用 Python 寫檔時注意不要變成 `\r\r\n`。
- venv 放 `%LOCALAPPDATA%\ddr-pose\venv`（避開 260 字元路徑上限與 OneDrive）。
- OpenCV 只裝 `opencv-contrib-python`；`rtmlib` 要 `--no-deps` 安裝（它同時依賴兩套 OpenCV 會互相覆蓋）。
- 從 Bash 丟 heredoc 給 Python 時反斜線會被吃掉 → 含 Windows 路徑的修改腳本用檔案寫。

## 開發約定
- 改後端要**重啟伺服器**（模組不會重載）；改分析邏輯後重跑 `python -m ddrpose.analyze data/<id>`。
- 開發時用 `python server.py --no-auto-exit`（否則關掉分頁 10 秒後伺服器自動結束）。
- 介面文字一律加到 `web/i18n.js` 的 zh、ja、en；建議文字在 `analyze.py` 同時寫中日英（加新語言時同步改 `LANGS`，舊結果會自動重新分析）。
- 版本在 `ddrpose/__init__.py` 的 `__version__`；發佈：改版本 → `make_package.bat` → GitHub Release（帳號 xkamome）。
- 改完要給別人用：`make_package.bat`，並同步更新 `はじめにお読みください.txt` 與 `README_FIRST.txt`。
- `data/`（影片、分析結果）是個人資料，不進 git；也不要未經同意改使用者影片的 `calib.json`。

## 雲端 session（Claude Code on the web，Linux）
- 開工先跑 `bash tools/cloud_setup.sh`（約 1 分鐘；沒有 uv 時約 3 分鐘），Python 在 `~/.venvs/ddr/bin/python`。改完照 `.claude/skills/verify` 驗證（`tests/selfcheck.py`，不需要影片）。
- **做得到**：改程式、介面與三語文字、伺服器 API、文件、自我檢查。
- **做不到，留給本機**：準確度比較（真實影片是個人資料，不在 repo）、Windows 安裝與打包（`setup.ps1`、`.bat`）、`experiments/` 大部分的腳本。
- 骨架擷取要先下載模型（`tools/cloud_setup.sh models`），環境的允許網域要加 `download.openmmlab.com`；沒有 GPU，很慢，非必要不要在雲端做。
- 這是**公開 repo**：影片、分析結果、本機路徑、個人資料都不要 commit。
- 開 PR 就好，不要自己 merge。

## 待辦／想法
- 影片與俯視圖「對齊」：使用者提過，但還沒確認是版面並排、方向旋轉，還是放進黑邊。
- 網頁版（瀏覽器內推論、影片不上傳）：只做過可行性分析（onnxruntime-web＋Pyodide/JS），建議先做 12 秒片段的速度測試。
- 安裝包可選擇內附 Python 安裝檔（約 25 MB），免依賴 winget／python.org 下載。
