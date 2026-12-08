"""多個骨架的下半身點融合 → experiments/cache/<vid>/pose_<name>.npz。

- 每個方法先各自做左右腳時間連續（fix_left_right），再逐幀對齊到第一個方法的左右（比腳踝＋腳部點距離）。
- 權重：不用模型自報的信心（MediaPipe 和 RTMPose 尺度不同），改用**每支影片、每個點**的高頻雜訊
  （原始點減 Savitzky–Golay 平滑後的殘差，以小腿長為單位）的倒數平方。不看標準答案。
- 離群：某方法的點離其他方法的加權中心 > OUT 小腿長 → 該幀該點不採用。
- 上半身沿用第一個方法。

用法：python -X utf8 experiments/foot/fuse.py <name> <method1> <method2> [...]
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.signal import savgol_filter

from footlib import CACHE, LIT, load_pose
from ddrpose.analyze import SWAP_PAIRS, _swap_legs, fix_left_right

LB = list(range(11, 17)) + list(range(20, 26))
FEET_CHECK = [15, 16, 20, 21, 24, 25]
THR = 0.3
OUT = 0.35


def align_lr(K, S, Kref, Sref):
    """逐幀：若左右對調後和參考更接近，就對調。"""
    L = [a for a, _ in SWAP_PAIRS if a in FEET_CHECK]
    R = [b for _, b in SWAP_PAIRS if b in FEET_CHECK]
    d_same = np.nanmean(np.linalg.norm(K[:, L] - Kref[:, L], axis=2) + np.linalg.norm(K[:, R] - Kref[:, R], axis=2), 1)
    d_swap = np.nanmean(np.linalg.norm(K[:, L] - Kref[:, R], axis=2) + np.linalg.norm(K[:, R] - Kref[:, L], axis=2), 1)
    sw = d_swap < 0.7 * d_same
    return _swap_legs(K, S, sw)


def hf_noise(K, S, valid, shank):
    """(26,) 每個點的高頻雜訊標準差（小腿長單位）。"""
    out = np.full(26, np.nan)
    for j in LB:
        m = valid & (S[:, j] >= THR)
        if m.sum() < 50:
            continue
        r = []
        for d in (0, 1):
            y = K[:, j, d].copy()
            idx = np.arange(len(y))
            yi = np.interp(idx, idx[m], y[m])
            r.append((y - savgol_filter(yi, 9, 2))[m])
        out[j] = np.sqrt(np.mean(np.square(r))) / shank
    return out


def fuse(vid, methods):
    loaded = []
    for meth in methods:
        t, K, S, V = load_pose(vid, meth)
        K, S, _ = fix_left_right(K, S, V)
        loaded.append([K, S, V])
    Kref, Sref, Vref = loaded[0]
    for i in range(1, len(loaded)):
        K, S, V = loaded[i]
        loaded[i][0], loaded[i][1] = align_lr(K, S, Kref, Sref)
    sh = np.nanmedian(np.linalg.norm(Kref[Vref, 13] - Kref[Vref, 15], axis=1))
    noise = np.array([hf_noise(K, S, V, sh) for K, S, V in loaded])          # (M,26)
    W0 = 1.0 / np.square(np.maximum(noise, 1e-3))
    n = len(Kref)
    Kf, Sf = Kref.copy(), Sref.copy()
    Vf = np.any([V for _, _, V in loaded], axis=0)
    Kall = np.stack([K for K, _, _ in loaded])                               # (M,N,26,2)
    Sall = np.stack([S for _, S, _ in loaded])
    Vall = np.stack([V for _, _, V in loaded])
    for j in LB:
        ok = Vall & (Sall[:, :, j] >= THR) & np.isfinite(W0[:, j])[:, None]   # (M,N)
        w = np.where(ok, np.nan_to_num(W0[:, j])[:, None], 0.0)
        P = Kall[:, :, j]                                                    # (M,N,2)
        for _ in range(2):
            ws = w.sum(0)
            c = np.where(ws[:, None] > 0, (w[..., None] * P).sum(0) / np.maximum(ws, 1e-9)[:, None], np.nan)
            d = np.linalg.norm(P - c[None], axis=2) / sh
            # 只有兩個方法時，離群判定改用「離平均很遠」→ 取雜訊小的那個
            w = np.where(d > OUT, 0.0, w) if len(methods) > 2 else w
        ws = w.sum(0)
        good = ws > 0
        c = (w[..., None] * P).sum(0) / np.maximum(ws, 1e-9)[:, None]
        if len(methods) == 2:
            # 兩個方法差太多：信雜訊比較小的那個
            d = np.linalg.norm(P[0] - P[1], axis=1) / sh
            far = (d > OUT) & ok.all(0)
            pick = int(np.nanargmax(W0[:, j]))
            c[far] = P[pick, far]
        Kf[good, j] = c[good]
        Sf[good, j] = np.max(np.where(ok, Sall[:, :, j], 0), 0)[good]
        Sf[~good, j] = 0.0
    return t, Kf, Sf, Vf, noise


if __name__ == '__main__':
    sys.stdout.reconfigure(errors='replace')
    name, methods = sys.argv[1], sys.argv[2:]
    for v in LIT:
        t, K, S, V, noise = fuse(v, methods)
        np.savez_compressed(CACHE / v / f'pose_{name}.npz', t=t, kpts=K.astype(np.float32),
                            scores=S.astype(np.float32), valid=V)
        feet = [20, 24]
        print(v, 'noise(L toe, L heel) per method:',
              {m: [round(float(noise[i, f]), 4) for f in feet] for i, m in enumerate(methods)})
