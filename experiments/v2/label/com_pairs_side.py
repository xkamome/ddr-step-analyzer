"""第五階段驗收題：側面鏡頭量得到的方向（↖↘）上，重心偏移最大的時間點，各配一張兩台鏡頭都平穩的畫面；
另加兩台都平穩的對照組。圖片格式同 com_pairs.py（上：側面鏡頭，下：腳部鏡頭）。

  python com_pairs_side.py <side analysis.json> [k]
輸出 com_side2/pair_XX.jpg、com_side2_key.json（答案在圖片資料夾外）。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from com_pairs import CLIP, FOOT, ROOT, SIDE, VID, dev_series

HERE = Path(__file__).resolve().parent
N_CTRL = 6


def main(side_json, k=14):
    S = json.loads(Path(side_json).read_text(encoding='utf-8'))
    F = json.loads((ROOT / 'experiments' / 'cache' / VID / 'v2_p5e' / 'analysis.json').read_text(encoding='utf-8'))
    fps = S['fps']
    t, ds, act, _ = dev_series(S)
    _, df, _, both = dev_series(F)
    n = min(len(ds), len(df))
    ds, df, act, both = ds[:n], df[:n], act[:n], both[:n]
    calm = act & both & (np.abs(ds) < 0.03) & (np.abs(df) < 0.05)
    gap = int(0.6 * fps)
    taken = np.zeros(n, bool)
    pairs = []
    sc = np.where(act & np.isfinite(ds), np.abs(ds), 0)
    for i in np.argsort(-sc):
        if len(pairs) >= k or sc[i] < 0.08:
            break
        if taken[i]:
            continue
        taken[max(0, i - gap):i + gap + 1] = True
        lo, hi = max(0, i - int(3 * fps)), min(n, i + int(3 * fps))
        cand = [j for j in range(lo, hi) if calm[j] and abs(j - i) >= int(0.8 * fps)]
        if not cand:
            continue
        j = min(cand, key=lambda j_: abs(j_ - i))
        pairs.append(dict(kind='peak', ref=int(j), tgt=int(i), side=float(ds[i] - ds[j]), foot=float(df[i] - df[j])))
    rng = random.Random(1)
    cidx = np.where(calm)[0]
    for _ in range(5000):
        if sum(p['kind'] == 'control' for p in pairs) >= N_CTRL:
            break
        j = int(rng.choice(cidx))
        c2 = [x for x in cidx if int(1.0 * fps) <= abs(x - j) <= int(3 * fps)]
        if c2:
            i = int(rng.choice(c2))
            if all(abs(i - p['tgt']) > 2 * fps for p in pairs):
                pairs.append(dict(kind='control', ref=j, tgt=i, side=float(ds[i] - ds[j]), foot=float(df[i] - df[j])))
    rng.shuffle(pairs)
    out = HERE / 'com_side2'
    out.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(CLIP))

    def grab(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        x, y, w, h = SIDE; a = img[y:y + h, x:x + w]
        x, y, w, h = FOOT; b = img[y:y + h, x:x + w]
        return np.vstack([a, b])

    key = []
    for q, p in enumerate(pairs):
        A, B = grab(p['ref']), grab(p['tgt'])
        im = np.hstack([A, np.full((A.shape[0], 12, 3), 255, np.uint8), B])
        im = cv2.resize(im, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        hdr = np.full((60, im.shape[1], 3), 255, np.uint8)
        cv2.putText(hdr, f'A  (t={p["ref"] / fps:.2f}s)', (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
        cv2.putText(hdr, f'B  (t={p["tgt"] / fps:.2f}s)', (im.shape[1] // 2 + 20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                    (0, 0, 0), 3)
        name = f'pair_{q:02d}.jpg'
        cv2.imwrite(str(out / name), np.vstack([hdr, im]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        key.append(dict(image=name, **p, t_ref=round(p['ref'] / fps, 3), t_tgt=round(p['tgt'] / fps, 3)))
    (HERE / 'com_side2_key.json').write_text(json.dumps(dict(side_axis=S['view']['com_axis'], foot_axis=F['view']['com_axis'],
                                                            pairs=key), indent=1), encoding='utf-8')
    print(len(key), 'pairs', sum(p['kind'] == 'peak' for p in key), 'peaks')
    for p in key:
        print(p['image'], p['kind'], p['t_tgt'], round(p['side'], 2), round(p['foot'], 2))


if __name__ == '__main__':
    main(sys.argv[1], *(int(x) for x in sys.argv[2:3]))
