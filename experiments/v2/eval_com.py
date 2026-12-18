"""重心（第四階段 b）評估：比較不同版本 analysis.json 的重心品質。

  python experiments/v2/eval_com.py <tag> [tag ...]

每支影片：
  active     第一個到最後一個亮燈步 ±0.5 秒（沒有亮燈步就用全部步）
  out_ev     落在 active 之外的重心事件數（應為 0）
  dup_ev     時間重疊的重心事件數（應為 0）
  inside     雙腳著地＋靜止時重心在兩腳之間的比例（%，沿用 test_integration 定義；要 ≥93 或不下降）
  dstat90    雙腳著地、腳不動時，相鄰幀 com_obs 變動 p90（格；越低越穩，目標降 ≥20%）
  cover      active 內 com_obs 有值的比例（%）
  sway       active 內 com_obs 標準差（格）
  peaks      事件偏移量（格）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))
from common import CACHE  # noqa: E402
from ddrpose.analyze import _interp_nan  # noqa: E402
from harness import vids  # noqa: E402


STILL_PTP = float(__import__("os").environ.get("STILL_PTP", "0.15"))


def nan2(x):
    return np.array([[np.nan, np.nan] if p is None else p for p in x], float)


def active_range(a):
    st = a['steps']
    lit = [s['t'] for s in st if s.get('lit')]
    ts = lit or [s['t'] for s in st]
    return (min(ts) - 0.5, max(ts) + 0.5) if ts else (-1e9, 1e9)


def evaluate(a):
    fr = a['frames']; fps = a['fps']
    t = np.asarray(fr['t'], float)
    lo, hi = active_range(a)
    act = (t >= lo) & (t <= hi)
    c, fL, fR = nan2(fr['com_pad']), nan2(fr['foot_pad']['L']), nan2(fr['foot_pad']['R'])
    obs = np.array([np.nan if v is None else v for v in fr['com_obs']], float)
    both = np.asarray(fr['planted']['L'], bool) & np.asarray(fr['planted']['R'], bool)
    ok = np.isfinite(c).all(1) & np.isfinite(fL).all(1) & np.isfinite(fR).all(1)
    r = {}
    ev = a['events']
    r['n_ev'] = len(ev)
    r['out_ev'] = sum(1 for e in ev if e['t1'] < lo or e['t0'] > hi)
    iv = sorted((e['t0'], e['t1']) for e in ev)
    r['dup_ev'] = sum(1 for x, y in zip(iv[:-1], iv[1:]) if y[0] <= x[1])
    if ok.sum() >= 50:
        cc = np.c_[_interp_nan(c[:, 0].copy()), _interp_nan(c[:, 1].copy())]
        win = int(0.3 * fps) | 1
        sm = savgol_filter(cc, win, 2, axis=0)
        vel = savgol_filter(cc, win, 2, deriv=1, axis=0) * fps
        st = both & ok & (np.linalg.norm(vel, axis=1) < 0.5)
        seg = fR - fL
        tp = np.clip(((sm - fL) * seg).sum(1) / ((seg ** 2).sum(1) + 1e-9), 0, 1)
        dist = np.linalg.norm(sm - (fL + tp[:, None] * seg), axis=1)
        r['inside'] = round(float((dist[st] <= 0.35).mean() * 100), 1) if st.any() else None
        r['inside_act'] = round(float((dist[st & act] <= 0.35).mean() * 100), 1) if (st & act).any() else None
    # 腳不動（兩腳 foot_pad 在 ±0.25 秒內移動都很小）時的相鄰幀變動
    h = max(1, int(0.25 * fps))
    still = np.zeros(len(t), bool)
    fm = np.c_[fL, fR]
    good = np.isfinite(fm).all(1)
    for i in range(h, len(t) - h):
        w = fm[i - h:i + h + 1]
        if both[i] and good[i - h:i + h + 1].all() and (np.ptp(w, 0) < STILL_PTP).all():
            still[i] = True
    d = np.abs(np.diff(obs))
    sel = still[:-1] & still[1:] & np.isfinite(d) & act[:-1]
    r['n_still'] = int(sel.sum())
    r['dstat90'] = round(float(np.percentile(d[sel], 90)), 4) if sel.sum() > 20 else None
    r['dstat50'] = round(float(np.percentile(d[sel], 50)), 4) if sel.sum() > 20 else None
    r['cover'] = round(float(np.isfinite(obs[act]).mean() * 100), 1)
    r['sway'] = round(float(np.nanstd(obs[act])), 3)
    r['sway_all'] = round(float(np.nanstd(obs)), 3)
    r['peaks'] = sorted(round(abs(e['dev']), 2) for e in ev)[::-1][:6]
    r['mode'] = a['view'].get('com_mode')
    src = fr.get('com_source')
    if src:
        u, k = np.unique(np.asarray(src)[act], return_counts=True)
        r['src'] = {str(a_): round(int(b) / act.sum() * 100) for a_, b in zip(u, k)}
    return r


def main():
    tags = sys.argv[1:]
    for vid in vids():
        print(vid[:34])
        ref = None
        for tag in tags:
            f = CACHE / vid / f'v2_{tag}' / 'analysis.json'
            if not f.exists():
                print(f'  {tag:6s} (none)'); continue
            a = json.loads(f.read_text(encoding='utf-8'))
            r = evaluate(a)
            if ref is None:
                ref = ref_peaks(a)
            r['keep'] = peak_keep(a, ref)
            print(f'  {tag:6s} ' + ' '.join(f'{k}={v}' for k, v in r.items()))


def _dev(a):
    fr = a['frames']; fps = a['fps']
    t = np.asarray(fr['t'], float)
    lo, hi = active_range(a)
    act = (t >= lo + 1.0) & (t <= hi - 1.0)
    obs = np.array([np.nan if v is None else v for v in fr['com_obs']], float)
    d = obs - np.nanmedian(obs[act])
    from scipy.ndimage import uniform_filter1d
    ok = np.isfinite(d)
    ds = uniform_filter1d(np.where(ok, d, 0.0), max(1, int(0.1 * fps)))
    ds[~ok | ~act] = 0.0
    return ds, fps


def ref_peaks(a, k=6):
    """基準版 active 內最大的 k 個 |重心偏移|（0.1 秒平滑、間隔 ≥0.6 秒）的幀。"""
    ds, fps = _dev(a)
    gap = int(0.6 * fps); taken = np.zeros(len(ds), bool); out = []
    for i in np.argsort(-np.abs(ds)):
        if taken[i]:
            continue
        out.append((int(i), float(ds[i])))
        taken[max(0, i - gap):i + gap + 1] = True
        if len(out) >= k:
            break
    return out


def peak_keep(a, ref):
    """同一批幀（±2）新版偏移量 / 基準偏移量 的最小值與中位數。"""
    ds, _ = _dev(a)
    rr = []
    for i, v in ref:
        w = ds[max(0, i - 2):i + 3]
        rr.append(float(np.max(w * np.sign(v)) / abs(v)) if abs(v) > 1e-6 else 1.0)
    return f'{min(rr):.2f}/{np.median(rr):.2f}' if rr else None


if __name__ == '__main__':
    main()
