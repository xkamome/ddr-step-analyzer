## 結論：要小改，方案 A 可以定案

後端通過，不用換方法。**前端有兩個顯示問題，建議修完再定案。**

我獨立比對七支影片共 4,028 步，除了 `id`、`schema`、`show_vec`，其餘欄位完全相同。分析確實回到 p7b0。

## 四個特別檢查項目

| 項目 | 判斷 |
|---|---|
| 不限 `heel_up` 就套 `_limit_heel` | 正確。沒有補償時 `u=0`，直接回傳。也能涵蓋最後清理 `heel_conflict` 的情況。 |
| `Lf=None` | 可接受。保留長度篩選即可。未記錄原因不影響這次定案。注意 `lift > 25` 仍會優先採用未補償位置。 |
| 1010 備援 | 接受目前方法，不建議再猜方向。 |
| 借方向、舊 JSON、鞋長 | 借方向不再轉借，舊方向邏輯與鞋長備援正確。定位和事件圖有問題，詳見下方。 |

1010 實際執行 `buildFootTracks` 的結果如下。

| 方向來源 | 步數 |
|---|---:|
| 自己的 `show_vec` | 240 |
| 借同腳方向 | 424 |
| 畫圓 | 107 |

所以只有 **13.9% 的步畫圓**。按左右腳逐幀合計，無方向佔 21.1%。可以接受。

## 必改 1：借到方向後沒有重新定位鞋子

`web/app.js:143` 只更新 `ang`，沒有重新依照 `part` 計算鞋子中心。腳尖或腳跟踩的步，白圈會落在鞋中央。

七支影片共影響 **312 步，其中 1010 有 277 步**。994 也有一筆，第 7709 幀。

另外，`:541` 的事件圖直接呼叫 `footPose`，完全跳過借方向。1010 第 2703 幀可以同時重現這兩個問題。

建議共用計算完成的姿勢。

```diff
--- a/web/app.js
+++ b/web/app.js
@@
   A.track = {};
+  A.stepPose = new Map();
@@
-      if (best) { p.ang = best.ang; p.borrowed = 1; }
+      if (best) {
+        p.ang = best.ang;
+        p.borrowed = 1;
+        if (p.s.pad?.[0] != null &&
+            ['腳尖', '腳跟'].includes(p.s.part))
+          Object.assign(p, footPose({
+            ...p.s, show_vec: best.s.show_vec
+          }, Lf));
+      }
@@
     P.forEach((p, k) => {
+      A.stepPose.set(p.s, p);
       for (let i = p.s.frame; i <= Math.min(n - 1, p.s.end); i++) tr[i] = { ...p, air: 0 };
@@
-      const pose = footPose(s, A.shoeLen);
+      const pose = A.stepPose.get(s) ?? footPose(s, A.shoeLen);
```

## 必改 2：踏板旋轉 90°／270° 時圓點縮小

`drawShoe` 只取投影後的 x 差算半徑。旋轉 90° 後 x 差為零，半徑固定退到 4 px。

```diff
-    const [x, y] = P(pose.cx, pose.cy), [x2] = P(pose.cx + SHOE_W * Lf / 2, pose.cy);
-    g.beginPath(); g.arc(x, y, Math.max(4, Math.abs(x2 - x)), 0, 7);
+    const [x, y] = P(pose.cx, pose.cy), [x2, y2] = P(pose.cx + SHOE_W * Lf / 2, pose.cy);
+    g.beginPath(); g.arc(x, y, Math.max(4, Math.hypot(x2 - x, y2 - y)), 0, 7);
```

## 驗收

上述 diff 我已在記憶體試套，未修改 repo。七支新舊 JSON 都跑過，312 步定位檢查通過，借方向來源與無方向覆蓋率不變，四種旋轉角度的圓點半徑一致。

Claude 套用後只需要重驗前端：

- 1010 第 2703 幀，確認腳尖定位、事件圖與播放圖一致。
- 994 第 7709 幀，確認腳尖定位。
- 找一個無方向的步，旋轉四個角度確認圓點大小。
- 回看 994 的 38.45 s、53.98 s。

`same_as.py` 和 `eval_heel.py` 本輪驗收結果可信。`same_as.py` 遇到缺檔會靜默略過，這次已確認七支齊全。

**不用重跑分析或 harness。前端修完並通過上述回看，就可以定案。**