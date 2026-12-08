"""診斷：兩台鏡頭差很大的那些踩踏，是點不準，還是左右腳標籤不同、或踩踏配錯？"""
from __future__ import annotations

import sys

import numpy as np

from footlib import CROSS_PAIR, load_pose, pad_feet, press_medians, press_samples, sync_offset

sys.stdout.reconfigure(errors='replace')
m = sys.argv[1] if len(sys.argv) > 1 else 'halpe'
va, vb = CROSS_PAIR
delta = sync_offset(va, vb)[0]
fa = pad_feet(va, *load_pose(va, m)[1:], smooth=False)
fb = pad_feet(vb, *load_pose(vb, m)[1:], smooth=False)
sa, sb = press_samples(va), press_samples(vb)
pa, pb = press_medians(fa, sa), press_medians(fb, sb)
tb = np.array([x[2] for x in pb])
rows = []
for (foot, p, t, med, _), (_, _, fr, _) in zip(pa, sa):
    if med is None:
        continue
    cand = [j for j in np.where(np.abs(tb - (t + delta)) <= 0.07)[0] if pb[j][1] == p and pb[j][3] is not None]
    if not cand:
        continue
    j = min(cand, key=lambda j: abs(tb[j] - t - delta))
    footb = pb[j][0]
    # 另一台的「另一隻腳」在同一段時間的位置
    other = 'R' if footb == 'L' else 'L'
    q = fb[other]['front'][sb[j][2]]
    q = q[np.isfinite(q).all(1)]
    alt = np.median(q, 0) if len(q) else np.full(2, np.nan)
    rows.append((foot, footb, med, pb[j][3], alt, p))
D = np.array([r[2] - r[3] for r in rows])
bias = np.median(D, 0)
e = np.linalg.norm(D - bias, axis=1)
ealt = np.array([np.linalg.norm(r[2] - r[4] - bias) for r in rows])
same = np.array([r[0] == r[1] for r in rows])
print(f'{m}: n={len(rows)} 兩邊腳標籤相同 {same.mean():.2f}')
print(f'  全部 p50 {np.median(e):.3f} 離群(>0.5) {np.mean(e > 0.5):.2f}')
print(f'  標籤相同 p50 {np.median(e[same]):.3f} 離群 {np.mean(e[same] > 0.5):.2f}；標籤不同 p50 {np.median(e[~same]):.3f} 離群 {np.mean(e[~same] > 0.5):.2f}')
best = np.minimum(e, np.nan_to_num(ealt, nan=9))
print(f'  允許另一台換腳後 p50 {np.median(best):.3f} 離群 {np.mean(best > 0.5):.2f}')
# 離群的那些：哪一台離亮的板比較遠？
C = np.array([(-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 0.0)])
oa = np.array([np.abs(r[2] - C[r[5]]).max() for r in rows])
ob = np.array([np.abs(r[3] - C[r[5]]).max() for r in rows])
o = e > 0.5
print(f'  離群時 1010DDR 離亮板 p50 {np.median(oa[o]):.2f}、footcam {np.median(ob[o]):.2f}（正常時 {np.median(oa[~o]):.2f} / {np.median(ob[~o]):.2f}）')
