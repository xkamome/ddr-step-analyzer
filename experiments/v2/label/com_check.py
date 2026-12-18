"""請 Astra 驗收重心修正：舊版（old tag）挑出的重心峰值，在新版（new tag）有的變小、有的沒變。
每個峰值配一張附近平穩（兩版都平穩）的畫面，A＝平穩、B＝峰值，問 Astra 重心移動多少，看哪一版比較接近。

  python com_check.py <vid> <old_tag> <new_tag> [k]
輸出 com_<短名>/pair_XX.jpg、com_<短名>_key.json（答案在圖片資料夾外）。
畫面用 data/<vid>/preview.mp4（整個畫面，單一鏡頭）。
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'experiments')); sys.path.insert(0, str(ROOT / 'experiments' / 'v2')); sys.path.insert(0, str(ROOT))
import eval_com as E  # noqa: E402
from common import CACHE, DATA  # noqa: E402


def main(vid, old, new, k=12):
    A = json.loads((CACHE / vid / f'v2_{old}' / 'analysis.json').read_text(encoding='utf-8'))
    B = json.loads((CACHE / vid / f'v2_{new}' / 'analysis.json').read_text(encoding='utf-8'))
    fps = A['fps']
    da, _ = E._dev(A); db, _ = E._dev(B)
    n = len(da)
    both = np.asarray(B['frames']['planted']['L'], bool) & np.asarray(B['frames']['planted']['R'], bool)
    calm = both & (np.abs(da) < 0.05) & (np.abs(db) < 0.05) & (da != 0)
    peaks = E.ref_peaks(A, k=k)
    pairs = []
    for i, v in peaks:
        lo, hi = max(0, i - int(3 * fps)), min(n, i + int(3 * fps))
        cand = [j for j in range(lo, hi) if calm[j] and abs(j - i) >= int(0.8 * fps)]
        if not cand:
            continue
        j = min(cand, key=lambda j_: abs(j_ - i))
        pairs.append(dict(kind='peak', ref=int(j), tgt=int(i), old=float(da[i] - da[j]), new=float(db[i] - db[j])))
    rng = random.Random(0)
    cidx = np.where(calm)[0]
    for _ in range(4000):
        if sum(p['kind'] == 'control' for p in pairs) >= 4:
            break
        j = int(rng.choice(cidx))
        c2 = [x for x in cidx if int(1.0 * fps) <= abs(x - j) <= int(3 * fps)]
        if c2:
            i = int(rng.choice(c2))
            if all(abs(i - p['tgt']) > 2 * fps for p in pairs):
                pairs.append(dict(kind='control', ref=j, tgt=i, old=float(da[i] - da[j]), new=float(db[i] - db[j])))
    rng.shuffle(pairs)
    short = vid.split('_')[2] if vid.count('_') >= 2 else vid[:10]
    out = HERE / f'com_{short}'
    out.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(DATA / vid / 'preview.mp4'))

    def grab(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        assert ok, f
        return img

    key = []
    for q, p in enumerate(pairs):
        a_, b_ = grab(p['ref']), grab(p['tgt'])
        im = np.hstack([a_, np.full((a_.shape[0], 12, 3), 255, np.uint8), b_])
        s = 1600 / im.shape[1]
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        hdr = np.full((56, im.shape[1], 3), 255, np.uint8)
        cv2.putText(hdr, f'A  (t={p["ref"] / fps:.2f}s)', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        cv2.putText(hdr, f'B  (t={p["tgt"] / fps:.2f}s)', (im.shape[1] // 2 + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 0, 0), 3)
        name = f'pair_{q:02d}.jpg'
        cv2.imwrite(str(out / name), np.vstack([hdr, im]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        key.append(dict(image=name, **p, t_ref=round(p['ref'] / fps, 3), t_tgt=round(p['tgt'] / fps, 3)))
    (HERE / f'com_{short}_key.json').write_text(json.dumps(dict(vid=vid, old=old, new=new, com_axis=A['view']['com_axis'],
                                                               pairs=key), indent=1), encoding='utf-8')
    print(out, len(key), 'pairs')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:5]))
