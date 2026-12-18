"""腳部座標精度實驗（exp/foot-precision）共用：讀骨架、換到踏板座標、三種誤差指標。

所有方法都用**同一組樣本**評分：腳與時間取自基準 analysis.json 的亮燈步（from_light），
踩住區間取自 cache/<vid>/gt.npz 的 pressed（亮燈中）。這樣不會因為某個骨架挑了不同的腳而佔便宜。

指標（單位：格；一格約 28 cm）
- cross_view：1010DDR 與 footcam（同一次遊玩、兩台鏡頭）同一下踩踏的腳位置差，扣掉兩邊校正的固定偏差後的 RMS。
  兩邊誤差獨立時，單一鏡頭誤差 ≈ RMS / √2。這是唯一量得到「真實誤差」的指標。
- jitter：亮燈（腳踩住不動）期間，逐幀位置相對該次踩踏中位數的 RMS（骨架點的重複性雜訊）。
- dispersion：同一腳、同一板，每次踩踏的中位位置相對全部中位數的 RMS（含玩家落腳本身的差異，有下限）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from common import CACHE, DATA, LIT, ROOT, SHORT  # noqa: E402

from ddrpose import stabilize  # noqa: E402
from ddrpose.analyze import LEG, _apply_h, _h_from_points, _warp, fix_left_right, prep_keypoints  # noqa: E402

PANELS = 'LDUR'
SYM2IDX = {'←': 0, '↓': 1, '↑': 2, '→': 3}
CROSS_PAIR = ('2026-10-10_DDR_41m26-43m36', '2026-10-10_SpanishSnowyDance_footcam')


def pose_path(vid, method):
    if method == 'halpe':
        return DATA / vid / 'pose.npz'
    return CACHE / vid / f'pose_{method}.npz'


def load_pose(vid, method):
    z = np.load(pose_path(vid, method))
    return z['t'], z['kpts'].astype(float), z['scores'].astype(float), z['valid'].astype(bool)


def load_motion(vid, n):
    """唯讀：不像 analyze._load_motion 會在版本不符時重算（那會刪掉 glow.npz）。"""
    z = np.load(DATA / vid / 'motion.npz')
    if len(z['M']) != n or int(z.get('ver', 1)) != stabilize.VERSION:
        raise RuntimeError(f'{vid}: motion.npz 版本或長度不符，請先用正式流程重新分析')
    return z['M']


def analysis(vid):
    return json.loads((DATA / vid / 'analysis.json').read_text(encoding='utf-8'))


def pad_feet(vid, K, S, valid, smooth=True, thr=0.3):
    """回傳 {'L'/'R': {'heel','toe','front'}: (N,2) 踏板座標}；信心不足的幀是 NaN。
    smooth=True：和 analyze 一樣用 prep_keypoints（內插＋Savitzky–Golay）；False：原始點。"""
    a = analysis(vid)
    H = _h_from_points({k: np.asarray(v, float) for k, v in a['calibration']['points'].items() if k in PANELS})
    Mot = load_motion(vid, len(K))
    K, S, _ = fix_left_right(K, S, valid)
    if smooth:
        X, rel = prep_keypoints(K, S, valid, thr=thr)
        ok = rel
    else:
        X = K.copy()
        ok = valid[:, None] & (S >= thr)
    out = {}
    for s, j in LEG.items():
        good = ok[:, j['heel']] & ok[:, j['bt']] & ok[:, j['st']]
        heel = X[:, j['heel']]
        toe = (X[:, j['bt']] + X[:, j['st']]) / 2
        pts = {'heel': heel, 'toe': toe, 'front': heel + 0.6 * (toe - heel)}
        d = {}
        for k, p in pts.items():
            q = np.full((len(K), 2), np.nan)
            m = good & np.isfinite(p).all(1)
            if m.any():
                q[m] = _apply_h(H, _warp(Mot[m], p[m]))
            d[k] = q
        out[s] = d
    return out


def press_samples(vid):
    """固定樣本：基準 analysis.json 的亮燈步 → [(foot, panel_idx, frames(array))]，frames = 該板亮燈且在步內的幀。"""
    a = analysis(vid)
    g = np.load(CACHE / vid / 'gt.npz')
    pressed = g['pressed']
    n = len(pressed)
    out = []
    for st in a['steps']:
        if not st.get('lit') or st['lit'] not in SYM2IDX:
            continue
        p = SYM2IDX[st['lit']]
        f0 = int(st['frame'])
        # 找含 f0（或其後 3 幀內）的亮燈區間
        start = next((f for f in range(f0, min(f0 + 4, n)) if pressed[f, p]), None)
        if start is None:
            continue
        a_, b_ = start, start
        while a_ > 0 and pressed[a_ - 1, p]:
            a_ -= 1
        while b_ + 1 < n and pressed[b_ + 1, p]:
            b_ += 1
        if b_ - a_ + 1 < 3:
            continue
        out.append((st['foot'], p, np.arange(a_, b_ + 1), float(st['t'])))
    return out


def _rms(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v).all(1)] if v.ndim == 2 else v[np.isfinite(v)]
    return float(np.sqrt((v ** 2).sum(-1).mean())) if len(v) else float('nan')


def _robust(v, out_thr=0.5):
    """誤差向量 → 中位數、P90、離群比例（>out_thr 格）、去掉離群後的 RMS。"""
    v = np.asarray(v, float).reshape(-1, 2)
    v = v[np.isfinite(v).all(1)]
    if not len(v):
        return dict(p50=float('nan'), p90=float('nan'), out=float('nan'), rms_in=float('nan'), n=0)
    d = np.linalg.norm(v, axis=1)
    inl = d <= out_thr
    return dict(p50=round(float(np.median(d)), 4), p90=round(float(np.percentile(d, 90)), 4),
                out=round(float(1 - inl.mean()), 4),
                rms_in=round(float(np.sqrt((d[inl] ** 2).mean())), 4) if inl.any() else float('nan'), n=len(d))


def press_medians(feet, samples, point='front', min_frames=2):
    """每次踩踏：(foot, panel, t, 中位位置, 逐幀殘差)。"""
    res = []
    for foot, p, fr, t in samples:
        q = feet[foot][point][fr]
        q = q[np.isfinite(q).all(1)]
        if len(q) < min_frames:
            res.append((foot, p, t, None, None))
            continue
        med = np.median(q, 0)
        res.append((foot, p, t, med, q - med))
    return res


def jitter_dispersion(feet, samples, point='front'):
    pm = press_medians(feet, samples, point)
    resid = [r for *_, m, r in pm if r is not None]
    jit = _robust(np.concatenate(resid), 0.25) if resid else _robust([])
    groups = {}
    for foot, p, _, m, _ in pm:
        if m is not None:
            groups.setdefault((foot, p), []).append(m)
    dev = [np.asarray(v) - np.median(v, 0) for v in groups.values() if len(v) >= 3]
    disp = _robust(np.concatenate(dev)) if dev else _robust([])
    cover = sum(m is not None for *_, m, _ in pm) / max(len(pm), 1)
    return dict(jitter=jit, dispersion=disp, coverage=round(cover, 4), n_press=len(pm))


CENTERS = np.array([(-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 0.0)])   # LDUR（踏板座標）


def panel_hit(feet, samples):
    """亮燈的那一下：腳跟→腳尖線段（踩住期間的中位位置）有沒有碰到亮的板（距板中心 ≤ 0.5 格）。
    也回傳「線段離那塊板多遠」的中位數（碰到＝0）。"""
    ph = press_medians(feet, samples, 'heel')
    pt = press_medians(feet, samples, 'toe')
    hits, gaps = [], []
    for (foot, p, _, mh, _), (_, _, _, mt, _) in zip(ph, pt):
        if mh is None or mt is None:
            continue
        seg = mh + np.linspace(0, 1, 9)[:, None] * (mt - mh)
        d = np.maximum(np.abs(seg[:, 0] - CENTERS[p, 0]), np.abs(seg[:, 1] - CENTERS[p, 1])).min() - 0.5
        hits.append(d <= 0)
        gaps.append(max(d, 0.0))
    return dict(hit=round(float(np.mean(hits)), 4) if hits else float('nan'),
                gap_p50=round(float(np.median(gaps)), 4) if gaps else float('nan'), n=len(hits))


def _onset_times(vid):
    a = analysis(vid)
    g = np.load(CACHE / vid / 'gt.npz')
    t = load_pose(vid, 'halpe')[0]
    return np.array([[t[f], p] for f, p in g['onsets']]), float(a['fps'])


def sync_offset(va, vb):
    """找 tb ≈ ta + δ：兩支影片亮燈起點（同板）配對數最多的 δ（先 10 ms 粗搜再細搜）。"""
    A, _ = _onset_times(va)
    B, _ = _onset_times(vb)

    def score(d, tol=0.05):
        c = 0
        for p in range(4):
            ta, tb = A[A[:, 1] == p, 0] + d, np.sort(B[B[:, 1] == p, 0])
            if not len(tb):
                continue
            i = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
            c += int((np.minimum(np.abs(tb[i] - ta), np.abs(tb[i - 1] - ta)) <= tol).sum())
        return c

    span = max(A[:, 0].max(), B[:, 0].max())
    coarse = np.arange(-span, span, 0.02)
    best = max(coarse, key=score)
    fine = np.arange(best - 0.03, best + 0.03, 0.002)
    best = max(fine, key=score)
    return float(best), score(best), len(A), len(B)


def cross_view(feet_a, feet_b, point='front', tol=0.07, delta=None):
    """同一下踩踏（同板、時間差 ≤ tol）兩台鏡頭的腳位置差，扣掉中位偏差後的 RMS。"""
    va, vb = CROSS_PAIR
    if delta is None:
        delta = sync_offset(va, vb)[0]
    pa = press_medians(feet_a, press_samples(va), point)
    pb = press_medians(feet_b, press_samples(vb), point)
    tb = np.array([x[2] for x in pb])
    diffs = []
    for foot, p, t, m, _ in pa:
        if m is None:
            continue
        cand = [j for j in np.where(np.abs(tb - (t + delta)) <= tol)[0] if pb[j][1] == p and pb[j][3] is not None]
        if not cand:
            continue
        j = min(cand, key=lambda j: abs(tb[j] - t - delta))
        diffs.append(m - pb[j][3])
    D = np.asarray(diffs)
    if len(D) < 5:
        return dict(_robust([]), bias=None)
    bias = np.median(D, 0)
    return dict(_robust(D - bias), bias=bias.round(3).tolist(), delta=round(delta, 3))


def foot_pixels(vid, method='halpe'):
    """骨架解析度診斷：人框高度、腳長（像素），以及模型輸入 384 高時的縮放比。"""
    t, K, S, valid = load_pose(vid, method)
    v = valid & (S[:, [15, 16, 24, 25]].min(1) > 0.3)
    m = valid & (S > 0.3).all(1)
    hgt = np.nanmedian(K[m, :, 1].max(1) - K[m, :, 1].min(1)) if m.any() else np.nan
    foot = np.nanmedian(np.r_[np.linalg.norm(K[v, 24] - (K[v, 20] + K[v, 22]) / 2, axis=1),
                              np.linalg.norm(K[v, 25] - (K[v, 21] + K[v, 23]) / 2, axis=1)])
    box_h = hgt * 1.25 + 40
    return dict(person_h_px=round(float(hgt), 1), foot_len_px=round(float(foot), 1),
                model_scale=round(384 / box_h, 2), foot_len_in_model_px=round(float(foot) * 384 / box_h, 1))
