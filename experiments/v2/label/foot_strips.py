"""腳跟／腳尖標註用的特寫：原始影片、落地前 3 格到後 2 格逐格、以這一步的腳為中心裁切。

  python experiments/v2/label/foot_strips.py <vid> [起 迄] [任務檔名]   → label/foot/<vid>/<frame>.jpg
裁切中心＝原始骨架（pose.npz）裡「落地前這幾格移動最多」的那隻腳，不用分析座標（手持鏡頭會晃）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OFFS = (-6, -5, -4, -3, -2, -1, 0, 1)


FOOT = {'L': [20, 22, 24], 'R': [21, 23, 25]}


def _center(K, f, step):
    """落地前 -6..0 格裡移動量最大的那隻腳，在 0 格的腳掌中心。"""
    best, c = -1, None
    for idx in FOOT.values():
        P = K[max(0, f - 6 * step):f + 1, idx].mean(1)
        mv = np.nansum(np.linalg.norm(np.diff(P, axis=0), axis=1))
        if mv > best:
            best, c = mv, K[f, idx].mean(0)
    return c


def main(vid, a=0, b=None, tasks=None):
    T = json.loads((HERE / 'tasks' / f'{tasks or vid}.json').read_text(encoding='utf-8'))
    K = np.load(ROOT / 'data' / vid / 'pose.npz')['kpts']
    meta = json.loads((ROOT / 'data' / vid / 'meta.json').read_text(encoding='utf-8'))
    src = Path(meta['source'])
    cap = cv2.VideoCapture(str(src))
    W, H = int(cap.get(3)), int(cap.get(4))
    if W == 0:
        sys.exit(f'讀不到 {src}')
    s = W / meta['width']                       # 原始影片 vs 分析座標（通常 1）
    half = int(0.11 * max(W, H))
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 30))     # 60fps 影片隔一幀取                # 裁切半徑（手機直拍約 210 px）
    out = HERE / 'foot' / (tasks or vid)
    out.mkdir(parents=True, exist_ok=True)
    for t in T['tasks'][a:b]:
        c = _center(K, min(t['frame'], len(K) - 1), step)
        if c is None or not np.isfinite(c).all():
            continue
        cx, cy = c[0] * s, c[1] * s - 0.3 * half    # 往上一點：看得到腳踝
        tiles = []
        for o in OFFS:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, t['frame'] + o * step))
            ok, im = cap.read()
            if not ok:
                im = np.zeros((H, W, 3), np.uint8)
            x0, y0 = int(cx - half), int(cy - half)
            pad = cv2.copyMakeBorder(im, half, half, half, half, cv2.BORDER_CONSTANT)
            crop = pad[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half]
            crop = cv2.resize(crop, (240, 240))
            cv2.putText(crop, f'{o:+d}', (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
            cv2.putText(crop, f'{o:+d}', (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(crop)
        img = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
        cv2.imwrite(str(out / f"{t['frame']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('->', out)


if __name__ == '__main__':
    ar = sys.argv[1:]
    main(ar[0], *(int(x) for x in ar[1:3]), *(ar[3:4]))
