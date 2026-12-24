---
name: verify
description: 改完 ddr-step-analyzer 的程式後，確認它真的能用。改了 ddrpose/、server.py、web/、requirements.txt 就要跑；使用者說「驗證」「測試一下」「確認沒壞」時也用。分成雲端（沒有影片）和本機（有真實影片）兩種做法。
---

# 驗證 ddr-step-analyzer

## 1. 先跑自我檢查（雲端、本機都要）

雲端（`CLAUDE_CODE_REMOTE=true`，Linux）：

```bash
bash tools/cloud_setup.sh
~/.venvs/ddr/bin/python tests/selfcheck.py
```

本機（Windows，Git Bash）：

```bash
"$LOCALAPPDATA/ddr-pose/venv/Scripts/python.exe" tests/selfcheck.py
```

四行都要是 `PASS`。可以只跑一項：`selfcheck.py packages`、`i18n`、`analysis`、`server`。

| 檢查 | 抓得到 | 抓不到 |
|---|---|---|
| packages | 套件少裝或載入失敗、ffmpeg 跑不起來 | 真的擷取骨架（要模型和影片） |
| i18n | js 語法錯誤、三語文字鍵或 `{變數}` 不一致 | 執行時才會出現的 js 錯誤、翻譯好不好 |
| analysis | 分析當掉、步數／箭頭／左右腳大幅跑掉、建議或指標整個是空的 | 準確度小幅變差、重心和指標的數值對不對、有亮燈的影片、雙鏡頭 |
| server | `server.py` 啟動不了、主要 API 壞掉 | 畫面排版、上傳、校正操作 |

## 2. 改了分析邏輯（ddrpose/）

假骨架很乾淨，**全過不代表沒有變差**。真實影片是個人資料，只在使用者的電腦上：

- 本機：用 `experiments/v2/harness.py` 對改之前和改之後各跑一次，比較步數、箭頭、左右腳一致率，把數字寫進回報。
- 雲端：沒有影片，做不到。回報時要寫明「準確度還沒用真實影片驗證，需要在本機跑 harness」，不要說成已驗證。

## 3. 改了介面（web/）

- 三種語言都要看過一次（右上角切換）；英文最長，最容易撐破版面。
- 本機開瀏覽器要遵守使用者的全域瀏覽器規則（不開 Edge、不用全新設定檔）。

## 回報

寫出實際跑了哪些指令、每一項的結果，以及哪些沒有驗證到。
