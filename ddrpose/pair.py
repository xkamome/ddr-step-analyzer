"""兩台鏡頭拍同一場：主影片（腳部特寫）＋第二台（側面，看得到上半身）。

data/<主>/pair.json  {"side": "<第二台的影片 id>", "mode": "composite" | "separate"}
data/<側>/pair.json  {"main": "<主影片 id>", "role": "side"}

composite：兩格是從同一個直播合成畫面裁出來的，逐幀同步（偏移 0）。
separate ：兩支分開拍的影片，用踏板燈對齊時間（兩台各自的亮燈曲線做互相關）。

主影片分析時呼叫 load_side()：讀第二台的 analysis.json、對齊、換算到主影片的時間軸，
交給 paired_com.fuse 修正重心；同時把狀態寫進 view['pair']，網頁顯示用。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# 板位檢查：主影片每次亮燈，第二台在 ±MATCH_TOL 秒內同一板也亮燈的比例（match）。
# 要比「故意把時間錯開 0.5–5 秒」時的比例（巧合的程度）高 MATCH_RATIO 倍以上，而且至少 MATCH_MIN，才算板位對好。
# 994 全片：0.52 對 0.12；12 秒片段：0.33 對 0.11；第二台自動校正失敗：0.09 對 0.11。
MATCH_TOL = 0.07
MATCH_MIN = 0.2
MATCH_RATIO = 2.0
SNAP_FRAMES = 3         # 兩支影片幀數相同、估出的偏移在 3 幀內 → 視為同一來源裁出來的，偏移當 0


def read_pair(vid_dir: Path) -> dict | None:
    f = Path(vid_dir) / 'pair.json'
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _onsets(t, lights, grid):
    """每塊板的亮燈曲線 → 共同時間格上的「變亮」訊號（正的變化量）。"""
    out = {}
    for k, v in lights.items():
        v = np.nan_to_num(np.asarray(v, float))
        if len(v) != len(t):
            continue
        g = np.interp(grid, t, v, left=0, right=0)
        out[k] = np.clip(np.diff(g, prepend=g[:1]), 0, None)
    return out


def light_offset(t_main, L_main, t_side, L_side, fps, min_overlap_s=20.0):
    """回傳 (off, score)：主影片時間 = 第二台時間 + off（秒）。score 是正規化互相關（0–1）。"""
    from scipy.signal import correlate, correlation_lags
    dt = 1.0 / fps
    gm = np.arange(0, t_main[-1] + dt / 2, dt)
    gs = np.arange(0, t_side[-1] + dt / 2, dt)
    M, S = _onsets(t_main, L_main, gm), _onsets(t_side, L_side, gs)
    keys = [k for k in M if k in S and M[k].any() and S[k].any()]
    if not keys:
        return None, 0.0
    c = sum(correlate(M[k], S[k], mode='full', method='fft') for k in keys)
    lags = correlation_lags(len(gm), len(gs), mode='full')
    # 重疊太短的位移不算（尾巴對尾巴的巧合）
    ov = np.minimum(len(gm), lags + len(gs)) - np.maximum(0, lags)
    c = np.where(ov * dt >= min(min_overlap_s, 0.5 * min(len(gm), len(gs)) * dt), c, -np.inf)
    i = int(np.argmax(c))
    norm = np.sqrt(sum((M[k] ** 2).sum() for k in keys) * sum((S[k] ** 2).sum() for k in keys))
    return float(lags[i] * dt), float(c[i] / norm) if norm > 0 else 0.0


def _light_onsets(t, lights):
    from .glow import light_onsets
    L = {k: np.nan_to_num(np.asarray(v, float)) for k, v in lights.items()}
    t = np.asarray(t, float)
    return [(float(t[i]), k) for i, k in light_onsets(L) if i < len(t)]


def light_match(t_main, L_main, t_side, L_side, off):
    """回傳 (match, chance, n)：主影片的亮燈裡，第二台（平移 off 後）同一板也亮燈的比例；chance＝時間錯開時的比例。"""
    a, b = _light_onsets(t_main, L_main), _light_onsets(t_side, L_side)
    if not a or not b:
        return 0.0, 0.0, len(a)
    bt = np.array([x[0] for x in b])

    def frac(o):
        hit = 0
        for t, p in a:
            lo, hi = np.searchsorted(bt + o, [t - MATCH_TOL, t + MATCH_TOL + 1e-9])
            hit += any(b[j][1] == p for j in range(lo, hi))
        return hit / len(a)
    shifts = np.r_[-5:-0.4:0.5, 0.5:5.1:0.5]
    return frac(off), float(np.median([frac(off + d) for d in shifts])), len(a)


def resample(side, t_main, off):
    """把第二台的分析換算到主影片的每一幀（取最近的一幀；範圍外 kpts=-1、重心 None）。只留 fuse 用得到的欄位。"""
    fr = side['frames']
    ts = np.asarray(fr['t'], float)
    fps_s = float(side['fps'])
    target = np.asarray(t_main, float) - off
    j = np.clip(np.searchsorted(ts, target), 1, len(ts) - 1)
    j = np.where(np.abs(ts[j - 1] - target) <= np.abs(ts[j] - target), j - 1, j)
    ok = np.abs(ts[j] - target) <= 0.6 / fps_s
    nk = len(fr['kpts'][0])
    miss_k, miss_m = [[-1.0, -1.0]] * nk, [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
    out = dict(side)
    out['frames'] = {
        't': list(map(float, t_main)),
        'kpts': [fr['kpts'][k] if o else miss_k for k, o in zip(j, ok)],
        'M': [fr['M'][k] if o else miss_m for k, o in zip(j, ok)],
        'com_obs': [fr['com_obs'][k] if o else None for k, o in zip(j, ok)],
    }
    t0, t1 = float(t_main[0]), float(t_main[-1])
    out['steps'] = [{**s, 't': s['t'] + off} for s in side['steps'] if t0 <= s['t'] + off <= t1]
    return out


def load_side(vid_dir: Path, t, fps, lights_main):
    """回傳 (對齊後的第二台分析 or None, 狀態 dict)。lights_main：{箭頭符號: (N,) 亮燈曲線} 或 None。

    狀態 status：
      side_missing   第二台還沒有分析結果（骨架擷取中、等 Colab 結果）
      side_calib     亮燈對不起來：第二台的板位多半沒對好，請到第二台的影片點四個板位
      ready          可以融合（之後 fuse 成功 → fused，失敗 → fuse_failed）
    """
    vid_dir = Path(vid_dir)
    pair = read_pair(vid_dir)
    if pair and pair.get('role') == 'side':
        return None, dict(role='side', main=pair.get('main'))
    legacy = vid_dir / 'com_side.json'           # 實驗用：已對齊好的第二台分析
    if not pair or not pair.get('side'):
        if legacy.is_file():
            side = json.loads(legacy.read_text(encoding='utf-8'))
            return side, dict(mode='file', status='ready', offset_s=0.0)
        return None, None
    info = dict(side=pair['side'], mode=pair.get('mode', 'separate'))
    f = vid_dir.parent / pair['side'] / 'analysis.json'
    if not f.is_file():
        return None, {**info, 'status': 'side_missing'}
    side = json.loads(f.read_text(encoding='utf-8'))
    L_side = (side['frames'].get('lights') or {})
    t_side = np.asarray(side['frames']['t'], float)
    if info['mode'] == 'composite':
        off, score = 0.0, None
    else:
        if not lights_main or not L_side:
            return None, {**info, 'status': 'side_calib', 'reason': 'no_lights'}
        off, score = light_offset(np.asarray(t, float), lights_main, t_side, L_side, fps)
        if off is None:
            return None, {**info, 'status': 'side_calib', 'reason': 'no_lights'}
        if abs(off) <= SNAP_FRAMES / fps and abs(len(t_side) - len(t)) <= 1:
            off = 0.0
    if lights_main and L_side:
        match, chance, n_on = light_match(t, lights_main, t_side, L_side, off)
    else:
        match, chance, n_on = None, None, 0
    info.update(offset_s=round(off, 3), sync_score=None if score is None else round(score, 3),
                light_match=None if match is None else round(match, 3),
                light_chance=None if chance is None else round(chance, 3), main_lights=n_on)
    if n_on and (match < MATCH_MIN or match < MATCH_RATIO * chance):
        return None, {**info, 'status': 'side_calib', 'reason': 'low_match'}
    return resample(side, t, off), {**info, 'status': 'ready'}
