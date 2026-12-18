"""請 Astra 推估 994 的重心：程式說「重心大幅移動」的每個時間點，配一張附近平穩的畫面，兩張並排比較；
另外加幾組兩張都平穩的對照組（看 Astra 會不會亂判）。

  python com_pairs.py <tag>     # 讀 experiments/cache/<994>/v2_<tag>/analysis.json
輸出 com/pair_XX.jpg（順序打亂）、com_key.json（答案，放在圖片資料夾外）。
每張圖：左 A（參考）、右 B（目標）；上面是直播版面的側面鏡頭（看得到上半身），下面是腳部鏡頭。
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VID = '2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam'
CLIP = Path(os.environ.get('DDR_994_CLIP', 'ButterflyTwist_CSP17_994770_FC.mp4'))   # 994 直播原檔（環境變數 DDR_994_CLIP）
SIDE = (16, 472, 512, 292)      # x, y, w, h
FOOT = (16, 780, 512, 288)
N_CTRL = 6


def dev_series(a):
    fr = a['frames']; fps = a['fps']
    t = np.asarray(fr['t'], float)
    st = [s['t'] for s in a['steps'] if s.get('lit')]
    act = (t >= min(st) + 0.5) & (t <= max(st) - 0.5)
    obs = np.array([np.nan if v is None else v for v in fr['com_obs']], float)
    d = obs - np.nanmedian(obs[act])
    ok = np.isfinite(d)
    ds = uniform_filter1d(np.where(ok, d, 0.0), max(1, int(0.1 * fps)))
    ds[~ok] = np.nan
    both = np.asarray(fr['planted']['L'], bool) & np.asarray(fr['planted']['R'], bool)
    return t, ds, act, both


def main(tag):
    a = json.loads((ROOT / 'experiments' / 'cache' / VID / f'v2_{tag}' / 'analysis.json').read_text(encoding='utf-8'))
    fps = a['fps']
    t, ds, act, both = dev_series(a)
    n = len(t)
    in_ev = np.zeros(n, bool)
    for e in a['events']:
        in_ev[max(0, e['f0'] - int(0.3 * fps)):e['f1'] + int(0.3 * fps) + 1] = True
    calm = act & both & ~in_ev & (np.abs(ds) < 0.04)
    pairs = []
    for e in a['events']:
        i = e['frame']
        lo, hi = max(0, i - int(3 * fps)), min(n, i + int(3 * fps))
        cand = [j for j in range(lo, hi) if calm[j] and abs(j - i) >= int(0.8 * fps)]
        if not cand:
            continue
        j = min(cand, key=lambda j_: (abs(ds[j_]), abs(j_ - i)))
        pairs.append(dict(kind='event', ref=int(j), tgt=int(i), dev=float(ds[i]), dev_ref=float(ds[j]),
                          ev_type=e['type'], conf=e.get('conf')))
    rng = random.Random(0)
    cidx = np.where(calm)[0]
    tries = 0
    while sum(p['kind'] == 'control' for p in pairs) < N_CTRL and tries < 5000:
        tries += 1
        j = int(rng.choice(cidx))
        cand = [k for k in cidx if int(1.0 * fps) <= abs(k - j) <= int(3 * fps)]
        if not cand:
            continue
        i = int(rng.choice(cand))
        if any(abs(i - p['tgt']) < 2 * fps for p in pairs):
            continue
        pairs.append(dict(kind='control', ref=j, tgt=i, dev=float(ds[i]), dev_ref=float(ds[j])))
    rng.shuffle(pairs)
    out = HERE / 'com'
    out.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(CLIP))

    def grab(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        assert ok, f
        x, y, w, h = SIDE; side = img[y:y + h, x:x + w]
        x, y, w, h = FOOT; foot = img[y:y + h, x:x + w]
        return np.vstack([side, foot])

    key = []
    for k, p in enumerate(pairs):
        A, B = grab(p['ref']), grab(p['tgt'])
        bar = np.full((A.shape[0], 12, 3), 255, np.uint8)
        im = np.hstack([A, bar, B])
        im = cv2.resize(im, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        hdr = np.full((60, im.shape[1], 3), 255, np.uint8)
        cv2.putText(hdr, f'A  (t={p["ref"] / fps:.2f}s)', (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
        cv2.putText(hdr, f'B  (t={p["tgt"] / fps:.2f}s)', (im.shape[1] // 2 + 20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                    (0, 0, 0), 3)
        name = f'pair_{k:02d}.jpg'
        cv2.imwrite(str(out / name), np.vstack([hdr, im]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        key.append(dict(image=name, **p, t_ref=round(p['ref'] / fps, 3), t_tgt=round(p['tgt'] / fps, 3)))
    (HERE / 'com_key.json').write_text(json.dumps(dict(tag=tag, com_axis=a['view']['com_axis'], pairs=key), indent=1),
                                  encoding='utf-8')
    print(len(key), 'pairs', sum(p['kind'] == 'event' for p in key), 'events')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'p5e')
