"""骨架穩定：去跳點（量測與顯示都用）＋顯示用的著地軟鎖定與速度自適應平滑。

量測軌（analyze 用來找落地、算位置）只做去跳點，避免平滑改變落地時間；
顯示軌（網頁上畫的骨架）另外：
  1. 速度自適應平滑：慢的時候強平滑（站著不動時抖動消掉），快的時候幾乎不平滑（不拖慢擺腳）。
  2. 著地軟鎖定：一步著地到同一隻腳下次離地之間，腳踝、腳跟、腳尖往這段的穩健位置拉（整隻腳一起平移，
     不改腳長），進出各用幾幀漸變；錨點是這一步實際的位置，不吸到箭頭中心（踩邊緣是有效技巧）。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

FOOT_J = {'L': [15, 20, 22, 24], 'R': [16, 21, 23, 25]}   # 腳踝、大趾、小趾、腳跟


def _interp(y):
    y = y.copy()
    m = np.isfinite(y)
    if m.sum() < 2:
        return y
    i = np.arange(len(y))
    y[~m] = np.interp(i[~m], i[m], y[m])
    return y


def despike(K, S, valid, fps, thr=0.3, k=0.3):
    """單幀（或兩三幀）突然跳開又回來的點 → 信心設為 0（之後當缺值內插）。
    跳開的判斷：離「前後約 0.1 秒中位數」超過 k 倍小腿長。回傳新的 S 與被拿掉的點數。"""
    S = S.copy()
    ok = valid[:, None] & (S >= thr)
    sh = []
    for kn, an in ((13, 15), (14, 16)):
        m = ok[:, kn] & ok[:, an]
        sh.append(np.linalg.norm(K[m, kn] - K[m, an], axis=1))
    sh = np.concatenate(sh)
    if len(sh) < 10:
        return S, 0
    shank = float(np.median(sh))
    win = max(3, int(round(0.1 * fps)) | 1)
    removed = 0
    for j in range(K.shape[1]):
        m = ok[:, j]
        if m.sum() < win * 2:
            continue
        P = np.where(m[:, None], K[:, j], np.nan)
        Q = np.c_[_interp(P[:, 0]), _interp(P[:, 1])]
        med = np.c_[median_filter(Q[:, 0], size=win, mode='nearest'), median_filter(Q[:, 1], size=win, mode='nearest')]
        r = np.linalg.norm(Q - med, axis=1)
        bad = m & (r > k * shank)
        removed += int(bad.sum())
        S[bad, j] = 0.0
    return S, removed


def adaptive_smooth(X, fps, slow=0.6, fast=3.0, win_s=0.2):
    """每個點：強平滑版（約 win_s 秒的移動平均）與原值，依速度（小腿長／秒）混合。
    速度 < slow → 全用強平滑；> fast → 全用原值；中間線性。"""
    Y = X.copy()
    n = len(X)
    if n < 5:
        return Y
    w = max(3, int(round(win_s * fps)) | 1)
    sh = np.nanmedian(np.r_[np.linalg.norm(X[:, 13] - X[:, 15], axis=1), np.linalg.norm(X[:, 14] - X[:, 16], axis=1)])
    if not np.isfinite(sh) or sh <= 0:
        return Y
    for j in range(X.shape[1]):
        P = X[:, j]
        m = np.isfinite(P).all(1)
        if m.sum() < w:
            continue
        Q = np.c_[_interp(P[:, 0]), _interp(P[:, 1])]
        Sm = uniform_filter1d(Q, w, axis=0, mode='nearest')
        v = np.linalg.norm(np.gradient(Sm, axis=0), axis=1) * fps / sh
        a = np.clip((v - slow) / (fast - slow), 0, 1)[:, None]       # 0＝強平滑、1＝原值
        Z = a * Q + (1 - a) * Sm
        Z[~m] = np.nan
        Y[:, j] = Z
    return Y


def contact_lock(X, steps, fps, strength=0.8, ramp_s=0.05, max_s=3.0):
    """著地區間：把同一隻腳的腳踝、腳跟、腳尖整體往該段穩健位置（腳尖、腳跟中點的中位數）平移。
    區間＝motion.landing_frame → 同腳下一步的 takeoff_frame（沒有就到這一步的 end），最長 max_s 秒。"""
    Y = X.copy()
    n = len(X)
    ramp = max(1, int(round(ramp_s * fps)))
    for s, idx in FOOT_J.items():
        ss = sorted([x for x in steps if x.get('foot') == s and (x.get('motion') or {}).get('valid')], key=lambda x: x['frame'])
        for i, st in enumerate(ss):
            lo = int(st['motion']['landing_frame'])
            nxt = ss[i + 1]['motion']['takeoff_frame'] if i + 1 < len(ss) else None
            hi = int(nxt) - 1 if nxt is not None else int(round(st['frame'] + (st.get('dur') or 0) * fps))
            hi = min(hi, lo + int(max_s * fps), n - 1)
            if hi - lo < 2:
                continue
            seg = np.arange(lo, hi + 1)
            C = np.nanmean(X[np.ix_(seg, idx[1:])], axis=1)          # 腳尖、腳跟的中點
            if np.isnan(C).all():
                continue
            anchor = np.nanmedian(C, 0)
            d = anchor - C                                             # 每幀要補的平移
            # 這段裡腳明顯移動（滑步、轉身、下一步準備）的幀不鎖
            far = np.linalg.norm(d, axis=1)
            sh = np.nanmedian(np.linalg.norm(X[seg, idx[0]] - X[seg, 13 if s == 'L' else 14], axis=1))
            keep = np.isfinite(far) & (far < 0.25 * (sh if np.isfinite(sh) else 1e9))
            wgt = np.ones(len(seg))
            r = np.arange(len(seg))
            wgt = np.minimum(wgt, (r + 1) / (ramp + 1))
            wgt = np.minimum(wgt, (len(seg) - r) / (ramp + 1))
            wgt = strength * wgt * keep
            for j in idx:
                Y[seg, j] = X[seg, j] + wgt[:, None] * np.nan_to_num(d)
    return Y
