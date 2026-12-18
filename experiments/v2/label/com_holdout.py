"""994 重心的最終驗收題（不給寫程式的 Astra 看）：避開開發題的時間點（±1 秒），
一半挑腳部鏡頭偏移較大的時刻、一半隨機（兩腳著地），各配 1–3 秒內兩台鏡頭都較平穩的參考畫面；另加對照組。

  python com_holdout.py
輸出 com_hold/pair_XX.jpg、com_hold_key.json（只有時間，不含任何版本的程式數值；評分時再從各版 analysis.json 算）。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

from com_pairs import CLIP, FOOT, ROOT, SIDE, VID, dev_series

HERE = Path(__file__).resolve().parent
SIDE_JSON = ROOT / 'experiments' / 'cache' / '2026-12-14_ButterflyTwist_CSP17_994770_FC_side' / 'v2_p5u' / 'analysis.json'


def main(n_big=10, n_rand=8, n_ctrl=4):
    F = json.loads((ROOT / 'experiments' / 'cache' / VID / 'v2_p5e' / 'analysis.json').read_text(encoding='utf-8'))
    S = json.loads(SIDE_JSON.read_text(encoding='utf-8'))
    fps = F['fps']
    t, df, act, both = dev_series(F)
    _, ds, _, _ = dev_series(S)
    n = min(len(df), len(ds))
    df, ds, act, both, t = df[:n], ds[:n], act[:n], both[:n], t[:n]
    used = []
    for kf in ('com_key.json', 'com_side2_key.json'):
        for p in json.loads((HERE / kf).read_text(encoding='utf-8'))['pairs']:
            used += [p['ref'], p['tgt']]
    used = np.array(used)
    free = np.array([np.all(np.abs(used - i) > 1.0 * fps) for i in range(n)])
    calm = act & both & free & (np.abs(df) < 0.08) & (np.abs(ds) < 0.08)
    rng = random.Random(7)
    pairs = []

    def add(i, kind):
        lo, hi = max(0, i - int(4 * fps)), min(n, i + int(4 * fps))
        cand = [j for j in range(lo, hi) if calm[j] and abs(j - i) >= int(1.0 * fps)]
        if not cand or any(abs(i - p["tgt"]) < 1.5 * fps for p in pairs):
            return False
        pairs.append(dict(kind=kind, ref=int(rng.choice(cand)), tgt=int(i)))
        return True

    big = np.where(act & free & (np.abs(np.nan_to_num(df)) >= 0.25))[0]
    rng.shuffle(big := list(big))
    for i in big:
        if sum(p['kind'] == 'big' for p in pairs) >= n_big:
            break
        add(i, 'big')
    pool = list(np.where(act & free & both)[0]); rng.shuffle(pool)
    for i in pool:
        if sum(p['kind'] == 'random' for p in pairs) >= n_rand:
            break
        add(i, 'random')
    cpool = list(np.where(calm)[0]); rng.shuffle(cpool)
    for i in cpool:
        if sum(p['kind'] == 'control' for p in pairs) >= n_ctrl:
            break
        add(i, 'control')
    rng.shuffle(pairs)
    out = HERE / 'com_hold'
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
        key.append(dict(image=name, **p))
    (HERE / 'com_hold_key.json').write_text(json.dumps(dict(fps=fps, pairs=key), indent=1), encoding='utf-8')
    print(len(key), {k: sum(p['kind'] == k for p in key) for k in ('big', 'random', 'control')})


if __name__ == '__main__':
    main()
