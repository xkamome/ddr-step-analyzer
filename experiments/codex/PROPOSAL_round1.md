# DDR Step Analyzer 精度診斷與改版提案

**最優先處理亮燈辨識、左右腳追蹤，以及落地事件的資料結構。** 這三項會直接影響腳跟／腳尖判斷、交叉步、抬腳高度，甚至重心事件的解讀。

這次找到一個值得優先調查的新問題：**Sulk 有大量疑似把上板藍光照到腿上的反光，辨識成左板亮燈的情況。** 如果成立，部分被判成 crossover 的步，問題在亮燈訊號進入分析流程之前就已經發生。

以下分析以目前工作目錄包含 `swap_feet` 的版本為準。全程唯讀，沒有修改任何檔案，也沒有重新執行會寫入分析結果的程式。

---

# 1. 資料與量測範圍

## 1.1 先確認影片條件

我直接讀取 MP4 的影像及時間資訊，也抽查了實際畫面。

| 項目 | Sulk | DearDeer | Butterfly Twist |
|---|---:|---:|---:|
| 原始解析度 | 516×388 | 516×388 | 512×288 |
| FPS | 30 | 30 | 60 |
| 總幀數 | 5,100 | 4,350 | 9,125 |
| 片長 | 170 秒 | 145 秒 | 152.08 秒 |
| 預覽解析度 | 1280×962 | 1280×962 | 1280×720 |
| `pose.npz` | 有 | 無 | 無 |
| `analysis.json` | 有 | 無 | 無 |

有兩個重要差異。

1. **12/10 的兩支影片和 12/14 的目標影片，解析度、FPS、身體可見範圍都不同。** Sulk 還看得到髖部與部分軀幹，Butterfly Twist 在我抽查的畫面中主要只看得到腿。
2. DearDeer 的 `job.json` 停在 `progress: 0.931`，最後修改時間是 12/13，目錄裡只有 `job.json` 和 `preview.mp4`。因此不能把它當成已完成骨架分析的影片。

指定的 Python venv 在這次唯讀沙箱內無法存取，提權執行的要求也未能通過。我改用本機 Node.js、記憶體內的 NPZ 解壓及 FFmpeg 串流進行量測。

因此以下資料分成三類。

- **Sulk**：完整骨架、亮燈、分析結果、修改前後備份。
- **DearDeer**：實際影片、亮燈色彩及門檻敏感度，沒有骨架指標。
- **Butterfly Twist**：影片規格，以及 `../rhythm/` 已存在的同一次遊玩雙鏡頭骨架，可作為第二鏡頭的可行性證據。

我沒有假造 DearDeer 的骨架數字。

---

# 2. 診斷

## 2.1 步數與亮燈已經存在兩種不同的誤差

相關程式：

- `ddrpose/glow.py:17–71` — `glow_map()`、`panel_lights()`
- `ddrpose/glow.py:74–116` — `light_onsets()`、`lit_at_step()`
- `ddrpose/analyze.py:924–985` — 亮燈校正與補步
- `ddrpose/analyze.py:1584–1602` — 亮燈一致率統計

### 問題 A：紅光、藍光目前混在同一張圖

`glow_map()` 的核心條件是：

```python
m = (
    (Sa > 140) & (V > 140)
    & ((H < 8) | (H > 172) | ((H > 100) & (H < 130)))
)
```

紅色與藍色像素全部加在一起，再由 `panel_lights()` 依照幾何位置分配到四塊板。

這個角度的影片中，玩家的腿、鞋子及地板都會反射亮燈。被藍光照亮的腿只要投影在左板範圍，就可能形成一個左板訊號。

### Sulk 實測

我從 `glow.npz` 的原始 `Fr`，搭配現在的四個板位，重建 `panel_lights()` 和 `light_onsets()`。

| 箭頭 | 原始亮燈起點 | analysis.json 的亮燈步 |
|---|---:|---:|
| ← | 38 | 30 |
| ↓ | 80 | 77 |
| ↑ | 123 | 116 |
| → | 95 | 101 |
| **合計** | **336** | **324** |

其中左板值得特別注意。

- 38 次左板起點中，**34 次（89.5%）當下上板也亮著**。
- 29 次在上板起點前後兩幀之內。
- 以腳踝左右 10 px、往上 35 px 至往下 7 px 的區域做診斷，38 次中有 34 次，超過一半的左板亮光像素集中在該區域。
- 集中比例的中位數是 **92.0%**。

這是非常強的反光／遮擋嫌疑，但還無法直接認定這 34 次全部是假燈。DDR 本來就存在雙踩。

#### 可直接複查的例子

Sulk 第 1500 幀，50.000 秒。

| 訊號 | 數值 |
|---|---:|
| ← 亮度 | 0.537 |
| ↓ 亮度 | 0.389 |
| ↑ 亮度 | 1.063 |
| → 亮度 | 0 |
| 左板亮光落在腳踝附近的比例 | 78.7% |

抽查畫面可以看到上板的強烈藍光，以及腿上的藍色反射。

建議 Claude 優先檢查下列幀：

```text
808、890、1047、1487、1500、1624、1981、2110、2435
```

### Sulk、DearDeer 的色彩分離實驗

我另外從兩支 `preview.mp4` 解碼，使用相同四板區域、HSV 條件及亮燈遲滯門檻，在記憶體內比較混合紅藍和分開紅藍的結果。

這個實驗使用 Sulk 的固定幾何區域作為兩支同鏡位影片的量測座標，沒有修改任何 `calib.json`。

| 影片 | 左板混合紅藍 | 左板只計紅色 | 減少 |
|---|---:|---:|---:|
| Sulk | 39 | 10 | 74.4% |
| DearDeer | 54 | 13 | 75.9% |

其他板位在這組色彩分離實驗中沒有同等程度的變化。

注意這個 FFmpeg 重建版本和 OpenCV 的正式快取有解碼及色彩轉換差異。Sulk 正式快取的 336 個起點中，實驗版本有 291 個同板同幀對上。因此這組實驗適合判斷**色彩依賴性**，不能拿來替代正式步數。

**結論：目前將所有亮色視作同一種踏板訊號，很可能是這個攝影角度的系統性誤差來源。**

---

### 問題 B：亮燈起點和最終步數沒有一對一關係

Sulk 的完整統計：

| 項目 | 數量 |
|---|---:|
| `light_onsets()` 起點 | 336 |
| `analysis.json` 全部步 | 361 |
| 有 `lit` 的步 | 324 |
| 其中 `from_light` 補步 | 253 |
| 有骨架落地可比對的亮燈步 | 71 |
| 沒有亮燈的箭頭步 | 7 |
| 中央、角落、板外等步 | 30 |

以同板、時間差不超過 4 幀，約 133 ms，做一對一配對：

- 配對成功 312 筆。
- 24 個亮燈起點沒有對應的亮燈步。
- 12 筆亮燈步沒有配到獨立的亮燈起點。
- 對現有亮燈起點的 F1 約為 **0.945**。

原因包括：

```python
# analyze.py:961
if any(st.get('lit') == sym and abs(st['frame'] - fi) <= 6
       for st in steps):
    continue
```

同板附近已經存在一步，就直接跳過新起點。

另外：

```python
if best is None or best[0] > 1.0:
    continue
```

骨架離板太遠也會丟掉亮燈事件。

而另一邊，骨架落地透過 `lit_at_step()` 搜尋亮度變化，不一定需要對應到 `light_onsets()` 已建立的那一個起點。

在 Sulk 裡有 **18 個同板亮燈起點，與上一個同板起點只差 6 幀以內**。部分可能是快速連踩，部分可能是燈光閃爍。現行流程缺乏明確的一對一配對及辨別機制。

### 目前介面的 94.4% 一致率容易誤導

`analyze.py:1586–1588` 只統計具有 `pose_panel` 的亮燈步。

Sulk 是：

```text
67 / 71 = 94.4%
```

另外 253 筆 `from_light` 沒有算進去，占全部亮燈步的 **78.1%**。

所以這個數字只能解讀成「骨架自行抓到、且有亮燈的那些步，其板位一致率」。它無法證明整首歌有 94.4% 的腳別或踩法正確。

---

## 2.2 目標一：每一步判斷腳跟、腳尖、全腳，以及動作

### 原因 A：目前 `part` 主要描述鞋子覆蓋板位的幾何範圍

`ddrpose/analyze.py:488–525` 的 `classify_foot()`：

1. 將腳跟到腳尖延伸成線段。
2. 在線段取 9 個點。
3. 計算幾個點落在目標箭頭板上。
4. 依比例與位置分類。

```python
part = (
    '全腳' if cover >= 0.75 else
    '腳跟' if tt.mean() < 0.4 else
    '腳尖' if tt.mean() > 0.6 else
    '腳掌中段'
)
```

另外，如果先前判定 `heel_up=True`，就排除腳跟附近的採樣點。

這會混合兩件不同的事：

- 鞋子哪個區域在箭頭板上。
- 鞋子的哪個區域實際先接觸踏板。

即使整隻腳在板上方，也可能只有腳尖接觸；即使腳跟剛好位於板內，也可能沒有承重。

### Sulk 實測

| 現有分類 | 亮燈步數 | 比例 |
|---|---:|---:|
| 腳尖 | 254 | 78.4% |
| 腳跟 | 14 | 4.3% |
| 全腳 | 37 | 11.4% |
| 腳掌中段 | 1 | 0.3% |
| 未碰到 | 18 | 5.6% |

分箭頭後更明顯：

| 箭頭 | 腳尖 | 腳跟 | 全腳 | 中段 | 未碰到 |
|---|---:|---:|---:|---:|---:|
| ← | 1 | 13 | 0 | 0 | 16 |
| ↓ | 39 | 0 | 37 | 1 | 0 |
| ↑ | 115 | 1 | 0 | 0 | 0 |
| → | 99 | 0 | 0 | 0 | 2 |

↑ 有 116 次，其中 115 次被判為腳尖。這可以符合高手的部分踩法，但目前還有下述高度估計問題，不能僅由這個分布認定分類正確。

### 原因 B：腳跟離地高度對鏡頭角度太敏感

相關函式：

- `heel_lift_series()` — `analyze.py:595–616`
- `heel_info()` — `analyze.py:746–757`
- `heel_ground()`、`drop()` — `analyze.py:759–781`

現在用：

```python
pitch = atan2(toe_y - heel_y, abs(toe_x - heel_x))
lift = FOOT_CM * tan(pitch - baseline)
```

當鞋子朝向鏡頭，腳跟、腳尖的水平距離變短，pitch 就很容易被放大。

雖然有計算 `yaw_ok`，但 `heel_info()` 在 yaw 不可靠時仍然會產生高度，這個高度也可能繼續參與投影。

Sulk 的 `_heel_base` 只有四組：

```text
R↓、R←、L→、R→
```

缺少的分組包含整個 ↑。

因此：

- **122 / 324 筆亮燈步**沒有該腳、該板的專屬基準。
- 全部 116 筆 ↑ 都需要使用其他基準。
- ↑ 的腳跟高度中位數為 **10.4 cm**。
- ↑ 的 p90 是 **17.7 cm**。
- 全部亮燈步中有 6 筆推估超過 25 cm，已經高於程式假設的整隻腳長。

### 原因 C：高度誤差會直接改變腳跟的落點

我另外針對 253 筆 `from_light` 補步，使用 `frames.kpts` 重建未做腳跟高度補償的踏板位置。

Sulk 的 `_sole_h=0`、`foot_offset=[0,0]`，而且單一鏡頭分段沒有位移，因此這個比較可以相對乾淨地隔離高度補償的影響。

| 項目 | 結果 |
|---|---:|
| 推估腳跟高度 >2.5 cm 的補步 | 190 |
| 補償後腳跟位置改變 p50 | **0.569 格** |
| 補償後腳跟位置改變 p90 | **0.951 格** |
| 同一批補步的腳尖位置差 p50 | 約 0.001 格 |

0.569 格按照專案的 28 cm／格換算，約 15.9 cm。

這表示高度估計會大幅改變幾何判定，不代表這 15.9 cm 全部是錯誤，但它確實是需要優先驗證的誤差放大來源。

固定延伸參數與其它幾何條件、暫時不套用腳跟抬起遮罩時，253 筆中有 **46 筆**會因為有無這個投影補償而改變幾何部位分類。

### 原因 D：存在可直接修正的狀態矛盾

`classify_foot()` 在 `heel_up=True` 卻無法碰到目標板時，會遞迴重試：

```python
return {
    **classify_foot(..., heel_up=False),
    'heel_conflict': True
}
```

後續：

```python
# analyze.py:1025–1028
if st.pop('heel_conflict', False):
    st['heel_up'] = False
    st['_agree'] = False
```

但 `heel_lift` 以及先前已經被高度補償過的 `heel_pad` 沒有重新計算。

Sulk 有：

| 矛盾狀態 | 數量 |
|---|---:|
| `heel_lift > 2.5` 且 `heel_up=false` | 24 |
| 其中判定腳跟踩 | 8 |
| 其中判定未碰到 | 16 |
| 信心仍為 high | 2 |
| 信心仍為 medium | 17 |

**24 筆全部是 ←。**

這和前面的左板反光異常互相呼應。

另有 18 筆「未碰到」之中，13 筆依然得到 medium 或 high 信心。

這是可以先修好的邏輯問題。

---

### 原因 E：目前的抬腳高度只涵蓋少部分步

`analyze.py:1032–1045` 產生 `swings` 時，使用的是：

```python
R = runs[s]
for (a0, b0), (a1, b1) in zip(R[:-1], R[1:]):
```

`runs` 來自 `detect_contacts()` 的骨架速度判斷。後來補進來的亮燈步沒有重新產生對應的擺動期。

Sulk 實測：

| 項目 | 數量 |
|---|---:|
| 亮燈步 | 324 |
| 全部 swings | 106 |
| 同腳、擺動結束時間剛好對到亮燈步 | 71 |
| 容許 ±133 ms 後可以配到 | 73 |
| 補步中直接有對應 swing | **0 / 253** |

因此目前只有約 **22%** 的亮燈步能對應既有的抬腳動作。

左右腳統計也有嚴重的取樣差異。

| | 左腳 | 右腳 |
|---|---:|---:|
| 亮燈步 | 163 | 161 |
| swings 樣本 | 76 | 30 |
| 現有抬腳中位數 | 5.2 cm | 1.8 cm |

`swap_feet` 修改之前是左 1.8、右 5.2，修改後整體翻轉。

所以 `STATUS.md` 提到的 5.2／1.8 差距，目前不足以支持玩家真的有明顯的左右抬腳不對稱。骨架速度門檻、鏡位、選到的樣本組成都會影響這個結論。

另外，`swings` 的高度目前直接取影像的 y 座標相對直線基準。當腳沿踏板前後方向移動時，透視也會改變 y。

---

## 2.3 目標二：balance point 更精確

相關程式：

- `analyze.py:210–223` — `_body_vertical()`
- `analyze.py:359–433` — `compute_com()`
- `analyze.py:436–446` — `ground_at_feet_depth()`
- `analyze.py:1047–1119` — 重心投影
- `events.py:25–110` — `com_events()`

### 原因 A：上半身資訊不足時，仍然使用完整軀幹模式

`compute_com()` 的條件：

```python
mode = 'trunk' if np.isfinite(tv[:, 0]).mean() > 0.3 else 'pelvis'
```

只要整段超過 30% 能產生軀幹方向，就使用 `trunk`，其餘時間線性補齊。

軀幹和頭頸的假設質量合計：

```text
0.497 + 0.081 = 57.8%
```

偏偏這兩部分在腳部鏡頭最容易缺失。

### Sulk 實測

以 `glow.npz.play` 的 4,471 幀為範圍，並按照 `compute_com()` 的肩膀信心及上下邊界條件檢查：

| 肩膀狀態 | 幀數 | 比例 |
|---|---:|---:|
| 兩肩都可靠 | 207 | 4.6% |
| 只有一肩可靠 | 2,659 | 59.5% |
| 兩肩都不可靠 | 1,605 | 35.9% |

其他觀察：

- 鼻子信心 ≥0.5 只有 5 幀。
- 兩肩皆不可靠，最長連續 103 幀，約 3.43 秒。
- `analysis.json` 的 `com_mode` 仍然是 `trunk`。

另外 `_body_vertical()` 使用的是 `rel`，沒有套用和 `compute_com()` 相同的貼邊與 0.5 信心檢查。

因此畫面邊緣推估出來的肩膀，也可能參與全片的垂直方向估計。

### 原因 B：遊玩範圍沒有完全排除準備與結束動作

Sulk 現有 `_play_mask` 範圍：

```text
frame 72–4542
約 2.40–151.40 秒
```

實際亮燈起點範圍：

```text
frame 261–4210
約 8.70–140.33 秒
```

我用相同的 `frames.com_obs`，只改變統計範圍。

| 統計範圍 | 重心標準差 |
|---|---:|
| 目前輸出的全部有效重心 | 0.2398 格 |
| 第一個至最後一個亮燈起點 | 0.1331 格 |
| 第 20–140 秒 | 0.0674 格 |

後兩個範圍是診斷用的敏感度測試，不能直接指定為正式的遊玩起訖。

現有 17 筆重心事件中，有 4 筆落在第一個及最後一個亮燈起點之外。

部分極端值：

| 時間 | 重心偏移 |
|---|---:|
| 6.067 秒 | 1.060 格 |
| 9.133 秒 | −1.361 格 |
| 147.333 秒 | −1.725 格 |
| 149.633 秒 | −2.029 格 |

這類離群值很可能包含上機、準備、離開踏板或人物辨識位置改變。

目前 `events.py` 用 `steps` 的密度過濾，但 `steps` 包含沒有燈的板外等事件，仍然可能通過。

### 原因 C：兩腳著地判斷過於寬鬆

Sulk 的 4,471 個遊玩幀：

| planted 狀態 | 幀數 |
|---|---:|
| 雙腳都著地 | 3,859 |
| 單腳著地 | 543 |
| 雙腳都離地 | 69 |

雙腳著地比例是 **86.3%**。

DDR 高手確實會壓低抬腳，但這個比例也反映 `detect_contacts()` 很容易把多次小幅踩踏合併。

`com_rel` 直接依賴這個 `planted`，因此支撐腳判斷也可能失真。

### 原因 D：`com_pad` 的第二維是深度假設

`ground_at_feet_depth()` 把重心投影到雙腳平均深度。

目前已有 `com_axis` 與 `com_obs`，這個方向是合理的，應該保留。

Sulk 當前的軸為：

```text
[0.444, 0.896]
```

即斜向的可觀測分量。

現有資料中，雙腳著地且可計算 `com_rel` 的 3,792 幀，有 3,567 幀的重心在雙腳投影之間，約 **94.1%**。

這已經是相當高的合理性指標，但不等於真實重心誤差只有 5.9%。

此外，扶桿玩家的身體質量中心與腳底壓力中心也可能不同。單一影像無法量出雙腳各承受多少重量。

---

## 2.4 目標三：哪隻腳踩哪個箭頭，以及 crossover

### 原因 A：既有 Viterbi 缺少關節信心和身體結構限制

`analyze.py:112–138` 的 `fix_left_right()` 已經有 Viterbi，這是很好的起點。

目前使用：

```python
SWAP_PAIRS = [
    (13,14), (15,16),
    (20,21), (22,23), (24,25)
]
```

每幀兩個狀態：

```text
0 = 維持模型左右標記
1 = 交換左右腿
```

主要成本是相鄰幀的平均位移，外加：

```python
prior * s
```

其中 `prior=0.15`。

問題有五個。

1. `S` 雖然傳入函式，但沒有參與位移成本計算。
2. 腳跟、兩個腳趾、腳踝、膝蓋等權重。
3. 腳趾在鏡頭幾何上高度相關，相當於重複計票。
4. 沒有使用髖部至膝蓋的骨長一致性。
5. 每個交換狀態的幀都會持續付出 prior，長時間被模型標反時，演算法會傾向回到原始標籤。

而且 `idx = np.where(valid)[0]` 會直接串起有效幀，沒有依照遮擋長度重設追蹤。

### 原因 B：全域翻轉仍然只能處理整支影片

`analyze.py:802–806`：

```python
if (xs['L'] > xs['R']) != flip_feet and not _swap_all:
    return analyze(..., _swap_all=True)
```

目前的 `swap_feet` 成功提供使用者修正全片方向的能力，應保留。

我對照 Sulk 現在和備份的結果，全部 324 筆亮燈步都可以找到同時間、同板位、相反腳別的對應紀錄。

目前的步數分布：

| 腳別 | ← | ↓ | ↑ | → | 合計 |
|---|---:|---:|---:|---:|---:|
| L | 6 | 0 | 115 | 42 | 163 |
| R | 24 | 77 | 1 | 59 | 161 |

這表示全域交換確實生效。

不過，它沒辦法局部修正某段轉向、遮擋、腳靠近時發生的錯置。也無法解決疑似假亮燈造成的腳別誤配。

### 原因 C：78% 的亮燈步主要靠單幀最近的腳決定

`analyze.py:886–901`：

```python
def nearest_foot(fi, k, sym):
```

目前主要比較 `fi` 當下，左右腳線段到該板中心的最小 Chebyshev 距離。

沒有完整考慮：

- 哪隻腳正在靠近。
- 哪隻腳剛剛減速。
- 哪隻腳已經踩住另一塊板。
- 哪隻腳的腳跟被遮擋。
- 同時亮起的兩塊板應該如何聯合分配。
- 同一隻腳先前與下一次的落點是否合理。

CSP17 的密集段很容易發生兩腳都接近中央板或同一個箭頭邊緣。單幀最短距離會特別不穩定。

### 原因 D：crossover 的定義過於簡單

`events.py:89–90`：

```python
if any(
    (s['foot'] == 'L' and s.get('panel') == '→')
    or
    (s['foot'] == 'R' and s.get('panel') == '←')
    for s in win
):
    causes.append('crossover')
```

只要事件視窗裡有左腳踩右板，或右腳踩左板，就加上 crossover。

沒有驗證：

- 另一腳的實際位置。
- 腳別是否可信。
- 軀幹與髖部是否轉向。
- 是否真的形成雙腿交叉或交叉配置。
- 是否為雙踩、同腳換板、腳別誤判或假亮燈。

Sulk 目前有：

| 指標 | 結果 |
|---|---:|
| L→ | 42 |
| R← | 24 |
| 符合現行 crossover 條件 | 66 |
| 其中 high 信心 | 31 |
| 其中 medium 信心 | 35 |
| 其中 part 為未碰到 | 11 |

而 24 筆 R← 中，有 19 筆在當下也有 ↑ 的強亮度。

這 66 筆應視為交叉候選，需要上下文驗證。

---

## 2.5 目標四：骨架與腳點漂移

### 原因 A：固定長度平滑沒有利用著地狀態

`analyze.py:149–163` 的 `prep_keypoints()`：

```python
thr = 0.3
max_gap = 10
X[:, j, d] = _smooth(_interp_nan(y))
```

`_smooth()` 採用 5 幀、二階 Savitzky–Golay。

問題在於：

- 靜止時和高速移動時使用同一個濾波器。
- 低信心區域會先被線性補齊。
- `rel` 使用距離最近可信幀的距離，缺口兩端都可能被視為可信。
- 平滑窗口是幀數，30 fps 和 60 fps 的實際時間不同。
- 沒有利用「這隻腳正在穩定踩住板」的強限制。

### Sulk 實測

依照 `experiments/foot/footlib.py` 的取樣方式，從亮燈步找出至少 3 幀的踩住區間。

我使用目前 `analysis.json` 已經完成 `swap_feet` 與平滑的 `frames.kpts`，投影到踏板座標，做相同類型的殘差計算。

共有 283 個可用踩踏樣本，3,094 個逐幀位置樣本。

| 點位 | 抖動 p50 | 抖動 p90 | 抖動 p99 |
|---|---:|---:|---:|
| 腳跟 | 0.0301 格 | **0.1486 格** | 0.4185 格 |
| 腳尖 | 0.0191 格 | 0.0802 格 | 0.4106 格 |
| 腳前端 60% | 0.0170 格 | 0.0866 格 | 0.4175 格 |

其他指標：

| 指標 | 結果 |
|---|---:|
| 腳前端同板分散 p50 | 0.0573 格 |
| 腳前端同板分散 p90 | 0.1670 格 |
| 未延伸鞋長的亮板命中率 | 234 / 283 = 82.7% |

腳跟 p90 約是腳尖的 1.85 倍。

Sulk 的 `motion.npz` 在全部 4,471 個遊玩幀只有一個分段，`camera_drift_px=0`。

因此現在看得到的這種腳點漂移，不能歸因於九宮格逐幀移動。

### 我另外做了一個小型的記憶體內穩定實驗

選取：

- 亮燈長度至少 8 幀。
- 去掉頭尾各 2 幀。
- 中間全部是該腳 `planted`。
- 共 140 個樣本、1,755 個逐幀位置。

其中 123 個樣本的腳前端全部在該段中位數 0.10 格內，對這些區間施加 65% 的共同平移修正：

```python
delta = 0.65 * (median_front - front_t)

heel_t += delta
toe_t += delta
front_t += delta
```

結果：

| 指標 | 原本 | 修正後 | 改善 |
|---|---:|---:|---:|
| 靜止腳前端 p50 | 0.0117 | 0.0046 | 60.7% |
| 靜止腳前端 p90 | 0.0486 | 0.0221 | 54.5% |
| 靜止腳跟 p90 | 0.0863 | 0.0691 | 19.9% |
| 靜止腳尖 p90 | 0.0474 | 0.0328 | 30.8% |
| 全部樣本亮板命中率 | 82.7% | 82.7% | 持平 |
| 全部樣本腳前端 p90 | 0.0866 | 0.0855 | 1.3% |

這個實驗只證明：

**利用靜止區間可以明顯改善畫面穩定性，成本很低。**

由於修正本身就是往區間中位數靠攏，抖動降低是預期結果。全部樣本的 p90 幾乎沒有改善，再次說明大誤差需要靠腳別、遮擋、幾何與事件對齊處理。

---

### 原因 B：俯視圖目前呈現的是人工生成的移動路徑

`web/app.js:109–139` 的 `buildFootTracks()`：

```javascript
const MOVE_S = 0.35
```

在兩次踩踏之間：

1. 先讓鞋子停在原地。
2. 到下一次踩踏前 0.35 秒才開始移動。
3. 使用 smoothstep 插值。
4. 使用 `Math.sin(Math.PI * k2)` 產生抬腳效果。

這個方法適合概覽踩點。

如果要提供「每一步多餘動作分析」，必須另外使用實際量測軌跡。現有俯視動畫會把繞路、回拉、伸腳修正等動作直接消除。

---

# 3. 改法清單，按預期效益排序

以下排序同時考慮四個目標、已有資料證據、Windows CPU 成本和整合難度。

| 順位 | 改法 | 預期效益 | CPU 成本 | 實作量 |
|---|---|---|---|---|
| P0-1 | 亮燈色彩分離、排除腿部反光 | 很高 | 低 | 中 |
| P0-2 | 建立一對一亮燈事件，統一每步資料 | 很高 | 極低 | 中 |
| P0-3 | 改良左右腳 Viterbi、聯合分配亮板 | 很高 | 低 | 中高 |
| P0-4 | 腳跟高度可信度、接觸部位重新設計 | 很高 | 低 | 中高 |
| P1-1 | 每步建立實際擺動期與動作指標 | 高 | 低 | 中 |
| P1-2 | 重心可靠度、遊玩區間、局部軀幹估計 | 高 | 低 | 中 |
| P1-3 | 著地鎖定與自適應骨架平滑 | 高 | 低 | 中 |
| P1-4 | 同步背後鏡頭 | 對 CSP17 很高 | 中高 | 高 |
| P2 | 有代表性的人工標註與小型分類模型 | 長期高 | 推論低 | 標註成本高 |

---

## P0-1　亮燈紅藍分離＋反光抑制

**修改檔案**

- `ddrpose/glow.py`
- `ddrpose/analyze.py`
- `experiments/gt.py`

### 演算法

將 `glow_map()` 的亮燈資料分開：

```python
red = (
    (Sa > 140) & (V > 140)
    & ((H < 8) | (H > 172))
)

blue = (
    (Sa > 140) & (V > 140)
    & (H > 100) & (H < 130)
)
```

快取增加：

```python
Fr_red    # uint8, N × H/8 × W/8
Fr_blue
glow_ver
```

保留舊的 `Fr` 相容讀取能力，版本不足時才重新產生新的色彩快取。

### 板位顏色

對這兩支 12/10 影片，先測：

```text
← → 紅光
↑ ↓ 藍光
```

正式產品不建議硬編碼所有機台的顏色。

可以為每塊板統計亮度高峰時紅藍比例、時間相關性和空間位置，只有主色穩定時才採用分色辨識。辨識不確定時沿用現有混合方式。

### 反光抑制

將每個板的候選亮燈拆成：

- 固定板面上的發光區。
- 鞋子／小腿附近可能移動的反光區。
- 與相鄰板同色、同時出現的發光區。

```python
score = (
    direct_panel_energy
    + 0.25 * ambiguous_energy
    - reflection_penalty
)
```

用腳踝與膝蓋建立近似小腿遮罩，只降低可疑像素的權重。

**不要直接把腳附近的所有光刪掉。** 真正踩住時玩家的腳也會遮住踏板。

同樣不要禁止 ←↑ 同時亮起，真實雙踩必須保留。

### 驗收

人工抽查 Sulk 全部 38 個原始左板候選，以及 DearDeer 的左板候選。

建議目標：

- 假亮燈減少至少 60%。
- 人工確認的真實起點召回率 ≥95%。
- 真實雙踩召回率 ≥95%。
- 其他三板召回率下降不超過 1 個百分點。

**CPU 成本**：主要增加一份小型色彩統計，仍然只需要解碼一次。可先以原有 glow 階段耗時增加不超過 30% 為目標。

**風險**：不同機台顏色、白平衡、曝光和影片壓縮。

**沒燈模式**：`lights:false` 完全跳過。自動判斷沒燈時沿用 GBDT。

---

## P0-2　以亮燈事件為主體，重構步的產生方式

**修改檔案**

- `ddrpose/analyze.py`
- `ddrpose/glow.py`
- `ddrpose/events.py`

建議新增：

```python
build_light_events()
match_pose_contacts()
build_steps_from_events()
```

### 新流程

```text
每板亮燈訊號
    ↓
取得每次 on / off
    ↓
每次亮燈建立唯一 event_id
    ↓
與附近骨架落地候選一對一配對
    ↓
判斷左右腳
    ↓
判斷接觸部位與動作
```

每個亮燈事件至少包含：

```python
{
    "id": 152,
    "frame": 1500,
    "off_frame": 1506,
    "panel": "←",
    "peak": 0.56,
    "light_conf": 0.72,
}
```

### 關鍵規則

1. 通過亮燈驗證的事件，一定保留。
2. 兩腳都離得遠時，保留 `foot=None`，不要丟步。
3. 同一個起點只能產生一筆箭頭步。
4. 同一個骨架落地候選原則上只能配到一個事件。
5. 非亮燈的中央、板外等活動另外放到 `aux_contacts`。
6. 同板快速連踩依照實際亮度低谷、離板再接觸的證據處理。

原本固定 ±6 幀改為秒：

```python
match_s = 0.10
match_frames = round(match_s * fps)
```

實作配對時，建議使用依時間排序的動態規劃，或小時間窗內的 minimum-cost matching。

### 三階段如何保留

| 階段 | 新工作 |
|---|---|
| Stage 0 | 取得初始板位、亮燈訊號、初步腳別 |
| Stage 1 | 使用高可信事件估計腳跟基準、鞋底投影及鞋長容許 |
| Stage 2 | 重新建立最終亮燈事件，統一產生 steps、motion、events |

使用者設定的校正點繼續保持唯讀。自動擬合只作用於內部參數和分析結果。

### 新指標

```text
light_event_count
matched_pose_count
unassigned_foot_count
duplicate_event_count
pose_panel_agreement
foot_assignment_coverage
```

**驗收**：最終有效亮燈起點與正式箭頭步一對一，遺失 0、重複 0。另行評估亮燈偵測本身的正確率。

**CPU 成本**：非常低，數百筆事件的配對。

**沒燈模式**：保留 `detect_presses()` 輸出作為事件來源，現有 GBDT 特徵與門檻先完全不動。

---

## P0-3　改良左右腳追蹤與踩板腳別分配

**修改檔案**

- `ddrpose/analyze.py:fix_left_right()`
- 建議新增 `ddrpose/tracking.py`
- `ddrpose/events.py`

建議分成兩層。

### 第一層：修正每幀骨架的左右身份

維持原本的兩狀態 Viterbi，擴充成本函數。

```python
cost = (
    motion_cost
    + bone_length_cost
    + velocity_change_cost
    + identity_prior
)
```

#### A. 信心加權位移

```python
w = np.minimum(score_prev, score_curr)
w = np.clip((w - 0.25) / 0.5, 0, 1)

motion = np.minimum(
    displacement / local_shank,
    1.5
)

cost = np.sum(w * motion) / (np.sum(w) + 1e-6)
```

初始權重可先測：

| 關節 | 相對權重 |
|---|---:|
| 膝蓋 | 1.0 |
| 腳踝 | 1.0 |
| 腳尖中心 | 0.7 |
| 腳跟 | 0.4 |

腳尖先將大小腳趾合為一個觀測，避免重複計權。

#### B. 骨長成本

利用可信影格估計：

```text
髖 → 膝
膝 → 踝
踝 → 腳跟
腳跟 → 腳尖
```

使用中位數與 MAD，針對異常伸長或突然縮短加上有限成本。

2D 骨長會受到透視與轉向影響，應使用寬容的 robust loss，不能硬性固定所有骨長。

#### C. 速度預測

目前主要比較上一幀位置，可以增加短時間的速度預測：

```python
predicted = previous + velocity * dt
```

這對兩腳在交叉點接近、之後分開的情況特別重要。

若將速度直接納入 Viterbi，狀態需要保留前兩幀身份，或使用前一輪追蹤估計的速度。

#### D. 長遮擋與全域方向

- 長時間沒有可靠腳點時重新初始化追蹤區段。
- prior 改為低權重、受信心調節的觀測成本。
- 保留 `swap_feet` 作為最終全域身份修正。
- 不強迫左腳一直處於左側。

`SWAP_PAIRS` 目前不交換髖部。如果加入髖膝骨長限制，應明確檢查髖部身份和腿部身份是否一致，避免交換後畫出錯誤的大腿連線。

### 第二層：哪一隻腳觸發亮燈

將 `nearest_foot()` 改為短時間窗的候選成本。

建議先測：

```text
起點前 100 ms 至後 67 ms
```

```python
foot_cost = (
    2.0 * panel_gap
    + 1.0 * landing_residual
    + 0.8 * support_conflict
    + 0.6 * motion_discontinuity
    + 0.5 * occlusion_penalty
)
```

上述權重是實驗起點，需要用標註資料調整。

特徵包含：

- 腳跟或腳尖到目標板的距離。
- 發亮前是否朝目標板移動。
- 發亮附近是否減速。
- 另一隻腳是否仍支撐在其他板上。
- 腳別身份可信度。
- 腳點遮擋程度。

同時亮兩板時聯合評估：

```text
左腳 A、右腳 B
右腳 A、左腳 B
單腳同時覆蓋兩板
部分腳別無法判定
```

最後一種單腳跨兩板需要鞋子幾何和實際亮燈都支持，避免硬性規則誤殺 bracket。

### crossover 重新定義

建議將資料分為：

```text
opposite_panel     左腳踩右板或右腳踩左板
crossed_stance     雙足相對位置形成交叉
crossover          上下文支持交叉配置
```

`events.py` 的 `causes` 只在足夠信心下加入 `crossover`。

單純靠 L→、R← 可以保留為候選，供介面檢查。

**驗收**：

- 人工腳別正確率 ≥95%。
- 交叉段腳別正確率 ≥90%。
- crossover precision ≥90%、recall ≥85%。
- 同時報告未判定比例，避免大量標為 unknown 來提高表面準確率。

**CPU 成本**：兩狀態或四狀態 Viterbi，對 9,125 幀仍然很小。

**沒燈模式風險**：`contact.py:build_features()` 也會呼叫 `fix_left_right()`。正式 GBDT 是以既有追蹤結果訓練，應先保留 `fix_left_right_legacy()` 給模型使用，等重新驗證通過再切換。

---

## P0-4　重新設計腳跟高度和接觸部位

**修改檔案**

- `ddrpose/analyze.py`
- 建議新增 `ddrpose/foot_contact.py`

### 第一步：先修正已知矛盾

```python
if heel_conflict:
    heel_up = False
    heel_lift_effective = 0.0

    # 用未套用抬跟補償的座標重新投影
    heel_pad = project_heel(sole_h)
    part = classify_contact(...)
```

保留 `heel_lift_raw` 作為診斷資料。

無法判別時，輸出 unknown 與原因，不再把矛盾結果放到高信心統計。

### 第二步：控制高度補償

建議：

```python
if not yaw_ok or not baseline_reliable:
    lift_cm = None
    correction_weight = 0.0
else:
    correction_weight = quality_score
```

```python
effective_drop = (
    sole_h + correction_weight * estimated_heel_lift
)
```

另外測試以 `sin()` 近似固定腳長旋轉造成的高度，與現有 `tan()` 模型做消融比較。兩者都受透視影響，必須用人工資料判斷哪種較適合。

對超過合理鞋長範圍的推估，標記無效並保留原始訊號。

### 第三步：將板位覆蓋、初接觸、持續接觸分開

建議每一步至少計算：

```text
coverage_part     鞋子哪個區域覆蓋亮板
landing_part      最先接觸踏板的區域
support_part      隨後穩定支撐的區域
```

因為可能出現：

```text
腳跟先落 → 全腳踩平
腳尖先落 → 腳跟後來放下
腳尖點板 → 立即離開
腳跟點板 → 立即離開
```

這些對高階 DDR 玩家都有不同意義。

### 第四步：使用多幀接觸時序

對每次亮燈，擷取落地前後約 100–150 ms 的範圍，分別計算腳跟及腳尖：

- 對板面的幾何距離。
- 接近速度。
- 減速時間。
- 位置開始穩定的時間。
- 相對於同板基準的 pitch。
- 踝角變化。
- 關鍵點信心及遮擋。

```python
heel_contact_t = estimate_contact_time(heel_features)
toe_contact_t = estimate_contact_time(toe_features)

dt = toe_contact_t - heel_contact_t
```

初始規則可以是：

```python
if tracking_quality < threshold:
    part = "unknown"
elif heel_only_supported or dt > tolerance:
    part = "heel"
elif toe_only_supported or dt < -tolerance:
    part = "toe"
elif both_supported and abs(dt) <= tolerance:
    part = "flat"
else:
    part = "unknown"
```

`tolerance` 先測 33–50 ms，並根據實際 FPS 與時間戳調整。

30 fps 的影片很難判別間隔只有一幀內的接觸先後，這些應保留為不確定。

### 第五步：重新建立基準

目前分組不足 8 筆就退回整隻腳的全域基準。

建議改為階層式：

```text
左右腳 × 板位 × 朝向
    ↓ 樣本不足
板位 × 朝向
    ↓
同側腳 × 朝向
    ↓
全域基準，低可信
```

加入樣本數、MAD、朝向可觀測程度。

基準擬合時排除假燈嫌疑、腳別不確定、遮擋嚴重的步。

**驗收**：

- `heel_up` 與有效 `heel_lift` 矛盾數 24 → 0。
- 高信心的 `未碰到` 2 → 0。
- 部位分類人工 macro-F1 ≥0.80。
- 可判定覆蓋率 ≥85%，另列 unknown。
- 分板、分腳、分朝向統計，避免只靠 ↑ 的大量腳尖樣本取得高分。

**CPU 成本**：每步十幾幀特徵，低。

**沒燈模式**：可以使用相同部位估計器，但輸出來源為模型預測，沒有亮燈確認時降低可信度。

---

## P1-1　每一步都建立動作分析

**修改檔案**

- `ddrpose/analyze.py:1032–1045`
- 建議新增 `ddrpose/step_motion.py`

### 重新定義 swing

從每一次最終踩踏事件往前找同一隻腳的上一次支撐與離地。

```python
for step in final_steps:
    prev = previous_step_of_same_foot(step)
    landing = estimate_landing(step)
    takeoff = search_backward_for_takeoff(
        prev, landing, trajectory
    )

    step["motion"] = measure_motion(
        takeoff, landing
    )
```

離地搜尋同時使用：

- 上一步亮燈結束。
- 腳點離開前一個穩定區域。
- 腳踝、腳跟、腳尖移動速度。
- 短時間的高度代理訊號。
- 下一次落地前的位置穩定化。

不能直接把「燈熄滅」等同於「腳離地」，因為 DDR 的踏板判定壓力與鞋子是否仍接觸板面可能不同。

### 每一步建議計算的指標

| 指標 | 計算方式 | 玩家用途 |
|---|---|---|
| `swing_ms` | 離地至落地時間 | 腳有沒有太晚出發 |
| `lift_peak_cm_est` | 最大估計離地高度 | 腳是否抬得太高 |
| `lift_peak_t` | 最高點時間 | 抬腳節奏 |
| `path_length` | 平滑軌跡累積長度 | 移動量 |
| `direct_distance` | 起終點直線距離 | 最短移動參考 |
| `extra_distance` | 路徑長度減直線距離 | 繞路程度 |
| `max_lateral_dev` | 相對直線的最大側偏 | 是否先往旁邊繞 |
| `reversal_count` | 超過雜訊門檻的方向反轉 | 多餘回拉 |
| `peak_speed` | 最大移動速度 | 出腳速度 |
| `settle_ms` | 落地後穩定所需時間 | 踩下後是否滑動 |
| `post_slide` | 落地後平移量 | 落點穩定性 |

### 特別注意空中的座標

單應矩陣只對踏板平面上的點有直接幾何意義。

空中的腳如果直接投影到平面，會產生位置偏移。建議將：

```text
path_img           原始影像軌跡
path_pad_est       估計踏板軌跡
path_conf          軌跡可信度
```

分開保存。

抬腳高度也標 `est`。在未有雙鏡頭幾何驗證前，優先提供玩家自己的相對比較。

### 多餘動作的判斷

不應使用固定的全曲路徑長度門檻。

以玩家自己的相似動作比較：

```text
同腳
同起點板 → 終點板
相似時間間隔
相似交叉／非交叉狀態
```

例如比較所有 L↑→L→ 的步。

```python
excess = path_length - direct_distance

z = (
    excess - group_median
) / (1.4826 * group_mad + eps)
```

初始測試 `z > 2.5`，且動作幅度大於追蹤雜訊下限才提出建議。

同板連踩、轉身、bracket、交叉步另外分組，直線距離太短時不使用路徑比值。

**驗收**：324 筆亮燈步全部都有 `motion` 物件；扣除第一步、長遮擋等不可量測情況後，有效動作覆蓋率從約 22% 提高到至少 85%。

**CPU 成本**：線性時間，低。

**沒燈模式**：可沿用，使用模型事件作為落地參考，明確標示推估。

---

## P1-2　重心可信度與遊玩範圍

**修改檔案**

- `ddrpose/analyze.py:compute_com()`
- `_body_vertical()`
- `_play_mask()`
- `_metrics_and_advice()`
- `ddrpose/events.py:com_events()`

### A. 分開人物可見範圍與有效遊玩範圍

新增：

```python
person_mask
play_mask
active_mask
com_valid_mask
```

`play_mask` 繼續服務原本的三階段分析。

有燈時，`active_mask` 由最終有效亮燈事件建立，允許適當前後延伸，保留長押與合理休息段。

例如：

```text
第一次可信踩踏前 0.5 秒
至最後一次可信踩踏後 0.5 秒
```

再依長時間無事件、人物離開踏板等證據切段。

沒燈時使用模型事件、腳點位置及人物可見性。

### B. 逐幀決定軀幹是否可靠

```python
if reliable_both_shoulders:
    mode = "trunk"
elif reliable_one_shoulder:
    mode = "single_shoulder"
elif short_gap:
    mode = "interpolated"
elif reliable_hips:
    mode = "pelvis_proxy"
else:
    mode = "unavailable"
```

保留目前 Winter 分段模型。

長時間缺失時不再把補值當成已觀測的完整軀幹。

`_body_vertical()` 加入：

- `play_mask`。
- 非貼邊的肩膀。
- 較高信心門檻。
- 身體長度與角度離群排除。
- 分段穩健估計。

不可靠時回退既有相機方向估計，並降低可信度。

### C. 視覺化顯示可觀測方向

保留：

```text
com_obs
com_rel
com_axis
```

新增：

```text
com_conf
com_source
com_depth_estimated
```

俯視圖上使用一條可信方向線或帶狀範圍，區分實際能觀測的分量和推估深度。

### D. 改良重心事件

`com_events()`：

- 排除準備、結算、非遊玩。
- 長缺失時重新切段。
- 低信心位置不參與 peak ranking。
- 沒有足夠支撐資料時，不強制分成 `balance` 或 `travel`。
- 原因分析只讀正式踩踏事件。

**驗收**：

- Sulk 目前遊玩起訖之外的 4 個重心事件不再進入正式清單。
- 固定靜止樣本的相鄰幀重心變動 p90 降低至少 20%。
- 雙腳間合理性比例維持 ≥93%。
- 回報可信量測覆蓋率。
- 人工確認的真實大幅重心移動，峰值衰減不超過 10%。

不能把標準差越低直接視為越準，否則把重心固定在中央就會取得不合理的高分。

**CPU 成本**：低。

**沒燈模式**：同樣適用，差別只有 active mask 的來源。

---

## P1-3　著地約束＋自適應骨架平滑

**修改檔案**

- `ddrpose/analyze.py:prep_keypoints()`
- 建議新增 `ddrpose/kinematic_filter.py`
- `web/app.js:drawOverlay()`
- `web/app.js:buildFootTracks()`

### 建議採用雙軌資料

```text
X_measure    保留落地時序與動作分析
X_display    骨架與鞋子顯示
```

先避免視覺平滑干擾事件偵測和原本的 GBDT。

### A. 先處理離群點，再補缺值

對每個關節：

1. 使用關鍵點信心。
2. 檢查短時間內的異常加速度。
3. 檢查相鄰骨長。
4. 異常點改為 missing。
5. 只補短缺口，長缺口保留 unavailable。

時間窗改為秒。初始可測 80–120 ms 的短缺口。

### B. 著地區間軟鎖定

利用這次實驗結果：

```python
if stable_contact:
    correction = 0.65 * (anchor - front)
else:
    correction = 0
```

對腳跟、腳趾共同施加平移修正，避免直接改變腳長。

進階版本：

- 腳尖踩住時，固定腳尖，允許腳跟旋轉。
- 腳跟踩住時，固定腳跟，允許腳尖旋轉。
- 全腳踩住時，約束整隻鞋的位置及角度。
- 偵測到滑動、轉腳或下一步準備動作時，快速解除約束。
- 區間邊界使用 1–2 幀過渡或等效秒數。

錨點取該次踩踏的穩健位置，不能吸附到箭頭中心。高手刻意只踩內側邊緣是有效技巧。

### C. 移動期間使用速度自適應濾波

可先實作信心加權的 One Euro Filter，或離線 constant-velocity Kalman smoother。

原則：

```text
低速 → 強平滑
高速 → 弱平滑
低信心 → 降低對當幀的依賴
落地及離地附近 → 保護事件時間
```

現有 `stabilize.py` 的分段常數設計保留。

**驗收**：

- 靜止腳前端 p90 0.0486 → ≤0.030 格。
- 靜止腳跟 p90 0.0863 → ≤0.065 格。
- 全部亮板命中率不得下降超過 1 個百分點。
- 90% 落地時間變化不得超過 1 幀。
- 真實移動距離、轉腳角度不能因平滑被大量削減。

**CPU 成本**：低，純 NumPy／SciPy 足夠。

**沒燈模式**：顯示路徑可以直接使用。鎖定需要模型事件加穩定性證據，避免單靠 `planted`。

---

# 4. 是否值得支援同步第二鏡頭？

## 我的判斷：值得，而且對 Butterfly Twist CSP17 特別值得

原因是目標影片的腳部裁切比 Sulk 更低。只使用這個鏡頭，很難取得可信的髖部、軀幹及身體旋轉資訊。

這次我讀取了：

```text
../rhythm/DDR_Projects/pose_analysis/fuse_lr.py
../rhythm/DDR_Projects/pose_analysis/out_bt1214/P4_994770_FC.npz
../rhythm/DDR_Projects/pose_analysis/out_bt1214_lr/P4_994770_FC.npz
```

這些資料是另一個專案使用 YOLO 17 點骨架、15 fps 產生的結果，和 step/ 的 Halpe26 不同。

## 4.1 已有實測證據

同一次 Butterfly Twist CSP17 994770 FC，共 1,905 幀。

`fuse_lr.py` 的既有輸出：

| 指標 | 修正前 | 修正後 |
|---|---:|---:|
| 背後鏡頭腿部突跳事件 | 74 | 1 |
| 腳部鏡頭腳踝突跳事件 | 10 | 1 |
| 背後鏡頭手臂突跳事件 | 56 | 0 |

被重新標記的比例：

| 部位 | 比例 |
|---|---:|
| 背後鏡頭腿 | 11.02% |
| 腳部鏡頭腳踝 | 1.63% |
| 背後鏡頭手臂 | 4.78% |

我另外重算 `cam_agree()` 類型的雙鏡頭比較：

| | 修正前 | 修正後 |
|---|---:|---:|
| 雙鏡頭都能明確辨別左右順序的幀 | 1,010 | 1,011 |
| 左右順序不一致 | 74 | 0 |

這個結果非常有參考價值。不過相機一致性已經是 Viterbi 的成本之一，仍需人工確認是否兩邊同時標錯。

### 第二鏡頭對重心的限制

同一份已有骨架：

| 觀測 | 背後鏡頭 | 腳部鏡頭 |
|---|---:|---:|
| 左右髖部皆 ≥0.5 | 1,905 幀 | 0 幀 |
| 雙肩及雙髖皆 ≥0.5 | 55 幀 | 0 幀 |

我也抽查了 1920×1080 原始合成剪輯的指定背後 ROI。第 50 秒看得到軀幹、髖部和腿部，但上緣仍有裁切。

所以第二鏡頭對髖部和腳別有很明確的價值。要改善完整人體重心，還需要先驗證背後鏡頭的 Halpe26 肩膀可見率。

---

## 4.2 建議的整合方式

### 第一版只做身份融合

新增：

```text
ddrpose/multiview.py
```

輸入：

```python
foot_pose
back_pose
foot_timestamps
back_timestamps
```

來源可以是同一支 1920×1080 合成影片。

針對 12/14：

```python
back_roi = (16, 472, 528, 764)
foot_roi = (16, 780, 528, 1068)
```

12/10 的版面另行辨識，不能硬套這組 ROI。

採用 `fuse_lr.py` 的四狀態設計：

```text
00 背後正常，腳部正常
01 背後正常，腳部交換
10 背後交換，腳部正常
11 背後交換，腳部交換
```

成本：

```python
unary = (
    back_bone_error
    + camera_order_disagreement
    + weak_identity_prior
)

transition = (
    back_joint_motion
    + foot_joint_motion
)
```

需要調整的部分：

1. 腳部鏡頭使用現有板位取得玩家左右方向，不沿用另一個專案硬編碼的像素。
2. Halpe26 的腳踝、腳趾、腳跟一起交換。
3. 兩鏡頭腳踝分離度低時，降低跨鏡頭順序成本。
4. 真正交叉時允許左右順序翻轉。
5. 使用時間戳插值，不要求兩邊幀號相同。
6. 背後鏡頭失去人物時自動退回單鏡頭。

### 第二版加入髖部及重心資訊

建議：

```text
腳部鏡頭 → 燈、踩板、鞋子、腳跟腳尖
背後鏡頭 → 左右身份、髖部、身體旋轉、軀幹
```

兩鏡頭各自計算自己的可觀測 balance point 分量。

如果兩鏡頭都看得到踏板、有獨立可靠的幾何映射，且可觀測方向足夠不同，才考慮使用加權最小平方法估計平面位置。

```python
balance_xy = solve_weighted(
    camera_axes,
    observed_components,
    confidence
)
```

不應直接平均兩台攝影機的影像座標，也不應將兩套 2D 骨架直接當成已經完成相機校正的 3D 資料。

### CPU 成本

Sulk 現有 accurate 擷取：

```text
2106.7 秒 / 5100 幀
≈ 0.413 秒／幀
```

按相同速度粗估，Butterfly Twist 9,125 幀：

| 方案 | 額外推論時間估計 |
|---|---:|
| 原本腳部 accurate 60 fps | 約 63 分鐘 |
| 背後 accurate 60 fps | 再約 63 分鐘 |
| 背後 accurate 15 fps | 再約 16 分鐘 |
| 背後 fast 15 fps | 模型推論粗估約 46 秒，另加偵測及解碼 |

fast 使用 `pose.py` 註解的 0.02 秒／幀估算，實際速度與準確率尚未量測。

**推薦第一版採用腳部 accurate 原 FPS＋背後 fast 15 fps。**

如果 fast 的膝髖身份品質不足，再針對不確定區間使用 accurate。

所有擷取和融合都能在本機 CPU 執行，既有單鏡頭使用者不需要重新擷取。

---

# 5. 每一步分析的 `analysis.json` 提案

保留既有欄位以維持相容性，新增結構化欄位。

以下為格式範例，數值用於示意。

```json
{
  "langs": ["zh", "ja", "en"],
  "analysis_version": 2,
  "steps": [
    {
      "id": 152,
      "frame": 1500,
      "end": 1506,
      "t": 50.0,
      "foot": "L",
      "panel": "↑",
      "lit": "↑",
      "part": "腳尖",
      "conf": "high",

      "source": "light",

      "light": {
        "event_id": 152,
        "on_frame": 1500,
        "off_frame": 1506,
        "peak": 1.06,
        "color": "blue",
        "confidence": 0.97,
        "reflection_suspect": false
      },

      "identity": {
        "foot": "L",
        "confidence": 0.93,
        "source": "multiview",
        "cost_left": 0.18,
        "cost_right": 1.32,
        "ambiguous": false
      },

      "contact": {
        "landing_part": "toe",
        "support_part": "flat",
        "coverage_part": "toe",
        "heel_contact_frame": 1502,
        "toe_contact_frame": 1500,
        "heel_lift_raw_cm": 4.1,
        "heel_lift_effective_cm": 3.2,
        "heel_up": true,
        "part_confidence": 0.86,
        "height_confidence": 0.71,
        "baseline_source": "foot_panel_yaw",
        "flags": []
      },

      "motion": {
        "valid": true,
        "previous_step_id": 149,
        "takeoff_frame": 1489,
        "landing_frame": 1500,
        "swing_ms": 367,
        "lift_peak_frame": 1495,
        "lift_peak_cm_est": 4.8,
        "path_length_pad_est": 1.21,
        "direct_distance_pad": 1.05,
        "extra_distance_pad_est": 0.16,
        "max_lateral_dev_pad_est": 0.12,
        "reversal_count": 1,
        "settle_ms": 67,
        "post_slide_pad": 0.04,
        "confidence": 0.82,
        "flags": []
      },

      "balance": {
        "source": "back_trunk",
        "obs_at_landing": 0.09,
        "relative_to_feet": 0.04,
        "peak_deviation": 0.13,
        "confidence": 0.82
      },

      "pattern": {
        "opposite_panel": false,
        "crossed_stance": false,
        "crossover": false,
        "jump": false,
        "doublestep": false,
        "bracket": false
      },

      "review_flags": [
        "extra_path"
      ]
    }
  ]
}
```

### 建議每步必有的欄位

即使無法判別，也保留物件：

```json
{
  "contact": {
    "landing_part": "unknown",
    "part_confidence": 0.21,
    "flags": ["heel_occluded"]
  },
  "motion": {
    "valid": false,
    "flags": ["missing_takeoff"]
  }
}
```

這樣才能真正做到每一次踩踏都可被點開檢查。

### 逐幀資料

在 `frames` 裡增加：

```json
{
  "play": [],
  "active": [],
  "com_conf": [],
  "com_source": [],
  "lr_conf": [],
  "foot_state": {
    "L": [],
    "R": []
  },
  "foot_display": {
    "L": [],
    "R": []
  },
  "foot_motion": {
    "L": [],
    "R": []
  }
}
```

`foot_state` 可以使用：

```text
unknown
swing
heel
toe
flat
pivot
```

完整軌跡只需保存一份逐幀資料。每一步透過 `takeoff_frame` 和 `landing_frame` 引用，避免在 JSON 重複儲存相同位置。

可信度分數在完成校準前應視為品質分數，不能宣稱 0.93 等於 93% 正確率。

### 快取相容

`server.py:_stale()` 目前只檢查語言及骨架更新時間。

建議在 `langs` 後加入分析格式版本：

```python
ANALYSIS_VERSION = 2
```

`_stale()` 同時檢查版本，避免新版前端讀到舊版分析結果，誤以為沒有動作資料。

---

# 6. `web/app.js` 介面提案

## 6.1 增加「逐步分析」清單

擴充 `renderSteps()`。

| 時間 | 腳 | 板 | 初接觸 | 抬腳 | 多餘距離 | 穩定時間 | 信心 |
|---|---|---|---|---:|---:|---:|---|
| 50.000 | L | ↑ | 腳尖 | 約 4.8 cm | 0.16 格 | 67 ms | 高 |
| 50.167 | R | ↓ | 腳跟 | 約 2.1 cm | 0.04 格 | 33 ms | 高 |
| 50.333 | L | → | 不確定 | — | — | — | 低 |

點擊任一步：

- 跳到落地前約 0.3 秒。
- 自動循環該步前後片段。
- 允許 0.25×、0.5×、逐幀檢視。
- 同步定位時間軸、俯視圖與重心圖。

增加篩選：

```text
左腳／右腳
← ↓ ↑ →
腳跟／腳尖／全腳／不確定
交叉步
雙踩
多餘移動
抬腳過高
低信心
```

## 6.2 俯視圖增加「實測軌跡」

在 `drawPad()` 和 `buildFootTracks()` 增加兩種顯示：

- 原有踩點概覽。
- 實際量測軌跡。

選定一步時：

- 實線顯示可信軌跡。
- 虛線顯示推估區段。
- 起點和終點標示圓點。
- 顯示起終點直線距離。
- 標記最大離地點。
- 腳尖或腳跟接觸區用重點色呈現。

## 6.3 影片疊圖

修改 `drawOverlay()`：

- 低信心關節改成半透明或虛線。
- 顯示左右身份不確定標記。
- 選定一步時顯示前 100–300 ms 的足部殘影。
- 腳跟和腳尖分別標示是否接觸。
- 亮燈確認與腳別信心分開顯示。

## 6.4 重心與逐步動作時間軸

`drawCharts()` 新增：

```text
左腳估計離地高度
右腳估計離地高度
接觸部位狀態
腳別／重心低信心區段
```

`drawNow()` 顯示：

```text
左腳 ↑
腳尖先著地 → 全腳支撐
抬腳約 4.8 cm
落地前移動 367 ms
```

## 6.5 三語要求

`web/i18n.js` 增加 UI 字串：

| key | zh | ja | en |
|---|---|---|---|
| `step.landingPart` | 初接觸部位 | 最初の接地部位 | First contact |
| `step.supportPart` | 支撐部位 | 支持部位 | Support area |
| `step.extraPath` | 多餘移動 | 余分な移動 | Extra movement |
| `step.estimatedLift` | 估計抬腳高度 | 推定足上げ高さ | Estimated foot lift |
| `step.uncertain` | 無法確定 | 判定困難 | Uncertain |
| `step.actualPath` | 實測軌跡 | 計測軌跡 | Measured path |

新增建議維持 `_adv()` 格式，例如：

```python
_adv(
    A, '省力', 'warn',
    (
        '落地前繞路較多',
        '接地前の遠回りが多い',
        'Extra movement before landing'
    ),
    (
        f'有 {n} 步的移動路徑明顯長於相似配置。',
        f'同じような配置と比べて、{n} 歩で移動距離が長くなっています。',
        f'Your foot moved farther on {n} steps than on similar patterns.'
    ),
    (
        '放慢速度確認出腳方向，減少接近箭頭前的回拉。',
        '速度を落として足を出す方向を確認し、矢印の手前で足を引き戻す動きを減らしましょう。',
        'Slow down and check where your foot moves. Try to avoid pulling it back before landing.'
    )
)
```

僅當樣本數、腳別和動作可信度都足夠時產生建議。

---

# 7. 量測指令與重現方式

## 7.1 本次實際執行的唯讀檢查

以下是實際跑過的精簡統計命令，PowerShell：

```powershell
@'
const fs=require("fs")
const d="data/"+fs.readdirSync("data").find(x=>x.includes("_Sulk_"))
const a=JSON.parse(fs.readFileSync(d+"/analysis.json","utf8"))
const l=a.steps.filter(s=>s.lit)

console.log(
  a.fps,
  a.steps.length,
  l.length,
  l.filter(s=>s.from_light).length,
  l.filter(s=>s.heel_lift>2.5&&!s.heel_up).length,
  l.filter(s=>a.swings.some(
    w=>w.foot===s.foot&&w.t1===s.t
  )).length
)
'@ | node.exe -
```

實際輸出：

```text
30 361 324 253 24 71
```

其他量測使用 Node.js 讀取 NPZ 中的 `.npy` 陣列，以 `node:zlib.inflateRawSync()` 在記憶體內解壓。

亮燈色彩實驗透過以下 FFmpeg 參數將兩支預覽的踏板區域串流輸入 Node.js：

```powershell
$ff = "..\mv\remotion\tools\ffbin\ffmpeg.exe"
```

```text
-v error -threads 2
-i <影片目錄>/preview.mp4
-vf crop=456:288:448:552
-pix_fmt bgr24
-f rawvideo pipe:1
```

輸出直接由 Node.js 子程序逐幀消費，沒有中間影像檔。

使用 Sulk 四板幾何在 8×8 像素亮燈圖上的多邊形：

```javascript
const masks = [
  [[100,72],[94,80],[78,75],[86,69]],
  [[80,75],[70,84],[56,78],[67,71]],
  [[112,84],[107,97],[85,89],[93,79]],
  [[87,89],[76,104],[56,94],[70,82]]
];
```

正規化採每板 p99，起點採 `on=0.4`、`off=0.2`，並檢查前 4 幀的低谷。

這些座標僅用於此次同鏡位影片的對照實驗。

## 7.2 建議 Claude 使用的 Python 唯讀重現指令

以下提供 Python 版本，方便下一個 agent 使用正常 venv 重現正式快取的結果。這段是提供重現用的等效程式，本次沒有成功在指定 venv 執行。

```powershell
$py = "$env:LOCALAPPDATA\ddr-pose\venv\Scripts\python.exe"

@'
import sys
import json
import numpy as np
from pathlib import Path
from collections import Counter

sys.stdout.reconfigure(errors="replace")

from ddrpose.analyze import _h_from_points, ARROW_SYM
from ddrpose.glow import panel_lights, light_onsets

for d in sorted(Path("data").glob("2026-12-10_*footcam")):
    print("\n", d.name)

    if not (d / "analysis.json").exists():
        print("No analysis:", (d / "job.json").read_text())
        continue

    a = json.loads((d / "analysis.json").read_text(
        encoding="utf-8"
    ))

    f = a["frames"]
    steps = a["steps"]
    lit = [s for s in steps if s.get("lit")]

    print("fps", a["fps"])
    print("steps", len(steps))
    print("lit", len(lit))
    print("light_only", sum(
        bool(s.get("from_light")) for s in lit
    ))

    print("foot_panel", Counter(
        s["foot"] + s["panel"] for s in lit
    ))

    print("parts", Counter(
        s.get("part") for s in lit
    ))

    print("heel_conflicts", sum(
        (s.get("heel_lift") or 0) > 2.5
        and not s.get("heel_up")
        for s in lit
    ))

    print("matched_swings", sum(
        any(
            w["foot"] == s["foot"]
            and abs(w["t1"] - s["t"]) <= 0.133
            for w in a["swings"]
        )
        for s in lit
    ))

    g = np.load(d / "glow.npz")
    pts = {
        k: np.array(v, float)
        for k, v in a["calibration"]["points"].items()
        if k in "LDUR"
    }

    H = _h_from_points(pts)
    lights = panel_lights(
        g["Fr"], float(g["scale"]), np.linalg.inv(H)
    )
    onsets = light_onsets(lights)

    print("onsets", len(onsets))
    print("onsets_by_panel", Counter(
        ARROW_SYM[k] for i, k in onsets
    ))

    print("left_with_up", sum(
        k == "L" and lights["U"][i] > 0.4
        for i, k in onsets
    ))

    v = np.array([
        np.nan if x is None else x
        for x in f["com_obs"]
    ])

    print("com_std_all", np.nanstd(v))

    if onsets:
        lo, hi = onsets[0][0], onsets[-1][0]
        print("com_std_lit_range", np.nanstd(v[lo:hi+1]))
'@ | & $py -B -X utf8 -
```

---

# 8. 正式驗收方式

## 8.1 先修正實驗工具的一個問題

`experiments/foot/footlib.py:55–82` 的 `pad_feet()`：

```python
K, S, _ = fix_left_right(K, S, valid)
```

它沒有完整重現 `analyze.py` 的全域左右判斷、`swap_feet`、`_play_mask`、`sole_h` 等行為。

而 `press_samples()` 使用的是 `analysis.json` 已經決定的左右腳。

因此加入 Sulk 後，有可能實驗工具讀到的是另一隻腳的座標。

建議增加共用函式：

```python
prepare_analysis_tracks(...)
```

正式版分析與實驗版共同使用，或由實驗工具明確指定：

```text
raw
legacy
production
display
```

四種輸入，將指標分開呈現。

另外，現有 `cross_view()` 按時間與板位配對，沒有要求左右腳一致。應額外報告身份相符的子集合，以及腳別分歧率。

---

## 8.2 建議建立固定驗收集

| 影片 | 用途 |
|---|---|
| Sulk ESP14 | 正面斜角、swap、反光、重心缺肩 |
| DearDeer ESP14 | 同機位不同遊玩，檢查泛化 |
| Butterfly Twist CSP17 | 60 fps、密集串、交叉、雙鏡頭 |
| 1010DDR＋footcam | 既有雙鏡頭座標誤差 |
| 0326 | 防止新方法讓其他角度退步 |
| IMG1194 | 高解析度一般角度 |
| video586 | 遮擋及低準確度 |
| 現有沒燈影片 | GBDT 回歸測試 |

建議另外建立人工標註，放在 `experiments/` 的獨立資料中，不寫入使用者校正檔。

第一輪建議：

- Sulk 120 步。
- DearDeer 120 步。
- Butterfly Twist 200 步。
- 額外覆蓋全部疑似假燈、交叉、遮擋、同板快速連踩和雙踩案例。

每筆標註：

```text
light_valid
panel
foot
landing_part
support_part
takeoff_frame
landing_frame
crossover
occlusion
judgeable
```

無法由影片看清楚的案例保留 `judgeable=false`。

亮燈可以提供板位與踩踏時序的標準答案，但無法單獨提供左右腳、初接觸部位或真實重心的標準答案。這部分需要獨立標註。

---

## 8.3 改完後執行的指令

以下是給實作 agent 的驗收流程，會產生實驗快取與結果。本次沒有執行寫入操作。

現有測試：

```powershell
$py = "$env:LOCALAPPDATA\ddr-pose\venv\Scripts\python.exe"
$exp = "$env:LOCALAPPDATA\ddr-pose\venv-exp\Scripts\python.exe"

& $py -X utf8 experiments/test_integration.py

& $exp -X utf8 experiments/gt.py

& $exp -X utf8 experiments/foot/baseline.py halpe

& $exp -X utf8 experiments/eval_nolight.py B
```

注意現有 `experiments/videos.local.json` 尚未包含這三支新影片，需要在實驗清單納入它們，並確認 venv-exp 的 NumPy 相容性。

建議新增以下驗收腳本，名稱為提案：

```powershell
& $py -X utf8 experiments/eval_glow_reflection.py
& $py -X utf8 experiments/eval_lr.py
& $py -X utf8 experiments/eval_step_motion.py
& $py -X utf8 experiments/eval_contact_part.py
& $py -X utf8 experiments/eval_balance.py
& $py -X utf8 experiments/eval_multiview.py
```

所有正式重分析使用影片工作複本，保留 baseline，並固定評分樣本。不要用修改後重新挑選的樣本和舊版比較。

---

## 8.4 建議驗收門檻

以下是我建議的工程驗收目標，尚未實現的數字是目標值。

| 指標 | 目前基準 | 第一階段成功條件 |
|---|---:|---:|
| 有效亮燈事件遺失 | Sulk 24 筆，±133 ms | 0 |
| 亮燈事件重複或額外配對 | 12 筆 | 0 |
| 假亮燈 | 待人工確認 | 減少 ≥60% |
| 人工亮燈召回率 | 待標註 | ≥95% |
| 腳別正確率 | 待標註 | ≥95% |
| 交叉段腳別正確率 | 待標註 | ≥90% |
| crossover precision | 待標註 | ≥90% |
| 部位分類 macro-F1 | 待標註 | ≥0.80 |
| 有效逐步動作覆蓋率 | 22.5% | ≥85% |
| 腳跟高度矛盾 | 24 | 0 |
| 靜止腳前端抖動 p90 | 0.0486 格 | ≤0.030 格 |
| 靜止腳跟抖動 p90 | 0.0863 格 | ≤0.065 格 |
| 全部亮板命中率 | 82.7% | ≥85%，最低不得退步超過 1 pp |
| 同板分散 p50 | 0.0573 格 | ≤0.055 格 |
| 靜止重心相鄰幀變動 p90 | 0.028 格 | ≤0.022 格 |
| 重心在雙腳間比例 | 94.1% | ≥93% |
| 既有雙鏡頭腳前端差 p50 | 0.153 格 | ≤0.130 格 |
| 既有雙鏡頭差 >0.5 格 | 22% | ≤15% |
| 沒燈留一遊玩 F1 | 約 0.59 | ≥0.58 |
| 單鏡頭新增分析耗時 | 待量測 | 原分析階段增加 ≤20% |

其中重心相鄰幀變動基準使用雙腳 planted、雙腳每幀位移均小於 0.04 格，且重心有效的固定樣本。

新增雙鏡頭擷取時間獨立計算，不和純分析階段混在一起。

---

# 9. 給 Claude 的建議實作順序

建議拆成五個可以獨立回歸測試的階段。

### 第一階段：修正事件與可信度

1. 保存亮燈紅藍兩通道。
2. 建立固定亮燈事件 ID。
3. 移除亮燈事件因骨架距離而消失的情況。
4. 修正 `heel_conflict` 後沒有重新投影的問題。
5. 分開亮燈、腳別、接觸部位信心。

### 第二階段：左右腳

1. 保留現有 `swap_feet`。
2. 加入信心及骨長成本。
3. 以多幀動作判斷觸發亮燈的腳。
4. 聯合處理雙踩。
5. 重寫 crossover 條件。

### 第三階段：每步動作

1. 建立每步 `contact` 和 `motion`。
2. 腳跟／腳尖分別估計接觸時間。
3. 重建離地與落地區間。
4. 新增實際移動路徑、抬腳與多餘動作分析。
5. 加入逐步分析介面及三語字串。

### 第四階段：骨架與重心

1. 著地軟鎖定。
2. 動態平滑。
3. 分開量測與顯示軌跡。
4. 遊玩區間與肩膀可信度修正。
5. 重心事件重新評估。

### 第五階段：同步第二鏡頭

1. 支援原始合成影片與兩個 ROI。
2. 背後 15 fps 擷取。
3. 四狀態 Viterbi。
4. 髖部與軀幹可靠度驗證。
5. 視幾何條件加入重心分量融合。

---

**最重要的判斷是，現有 RTMPose 已經提供不少可利用的資訊，但這些資訊在後續事件匹配、身份判斷、高度補償及可信度處理中被放大或遺失。**

Sulk 最有價值的四個發現是：

- **78.1% 的亮燈步靠補步加入，現有逐步擺動分析涵蓋不足。**
- **左板亮燈有高度集中的藍光反射嫌疑，DearDeer 也呈現類似現象。**
- **腳跟高度補償能造成中位數 0.569 格的位置變化。**
- **只看得到部分軀幹的影片仍使用完整重心模型，且遊玩起訖會大幅影響重心統計。**

這四項都可以先用現有模型、本機 CPU、既有影片改善。對 Butterfly Twist CSP17，則建議將同步背後鏡頭列為正式支援方向，尤其用於腳別、髖部位置及交叉步判斷。