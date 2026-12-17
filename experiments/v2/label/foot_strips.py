"""腳跟／腳尖標註用的特寫：原始影片、落地前 3 格到後 2 格逐格、以這一步的腳為中心裁切。

  python experiments/v2/label/foot_strips.py <vid> [起 迄]   → label/foot/<vid>/<frame>.jpg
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


def main(vid, a=0, b=None):
    T = json.loads((HERE / 'tasks' / f'{vid}.json').read_text(encoding='utf-8'))
    meta = json.loads((ROOT / 'data' / vid / 'meta.json').read_text(encoding='utf-8'))
    src = Path(meta['source'])
    cap = cv2.VideoCapture(str(src))
    W, H = int(cap.get(3)), int(cap.get(4))
    if W == 0:
        sys.exit(f'讀不到 {src}')
    s = W / meta['width']                       # 原始影片 vs 分析座標（通常 1）
    half = int(0.11 * max(W, H))
    step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 30))     # 60fps 影片隔一幀取                # 裁切半徑（手機直拍約 210 px）
    out = HERE / 'foot' / vid
    out.mkdir(parents=True, exist_ok=True)
    for t in T['tasks'][a:b]:
        if not t.get('img'):
            continue
        cx, cy = t['img'][0] * s, t['img'][1] * s - 0.3 * half    # 往上一點：看得到腳踝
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
    main(sys.argv[1], *(int(x) for x in sys.argv[2:4]))
