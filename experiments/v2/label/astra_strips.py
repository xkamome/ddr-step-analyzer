"""給 Astra（Codex）標註用的圖：每題一張，落地前後 6 格腳部特寫＋九宮格方向。

  python experiments/v2/label/astra_strips.py <vid> [起 迄]   → label/astra/<vid>/<frame>.jpg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from ddrpose.analyze import ARROWS, ARROW_SYM, _h_from_points  # noqa: E402

OFFS = (-0.20, -0.13, -0.07, -0.03, 0.0, 0.07)       # 相對亮燈起點（秒）
NAME = {'L': '<-', 'D': 'v', 'U': '^', 'R': '->'}


def main(vid, a=0, b=None):
    T = json.loads((HERE / 'tasks' / f'{vid}.json').read_text(encoding='utf-8'))
    an = json.loads((ROOT / 'data' / vid / 'analysis.json').read_text(encoding='utf-8'))
    pts = {k: np.asarray(v, float) for k, v in an['calibration']['points'].items() if k in 'LDUR'}
    Hi = np.linalg.inv(_h_from_points(pts))
    out = HERE / 'astra' / vid
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / 'data' / vid / 'preview.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS)
    pw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    s = pw / T['width']
    # 九宮格（四個箭頭板）在預覽座標的位置；裁切中心＝四板中心
    quads = {}
    for k in 'LDUR':
        c = np.array(ARROWS[k], float)
        sq = c + np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
        quads[k] = cv2.perspectiveTransform(sq[None].astype(np.float32), Hi)[0] * s
    allp = np.concatenate(list(quads.values()))
    lo, hi = allp.min(0), allp.max(0)
    sz = hi - lo
    x0, y0 = (lo - [0.5 * sz[0], 1.2 * sz[1]]).astype(int)       # 上方多留：看得到小腿
    x1, y1 = (hi + 0.5 * sz).astype(int)
    sym2k = {v: k for k, v in ARROW_SYM.items()}
    files = []
    for t in T['tasks'][a:b]:
        tiles = []
        k_lit = sym2k[t['panel']]
        for o in OFFS:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t['frame'] + o * fps))))
            ok, im = cap.read()
            if not ok:
                im = np.zeros((int(cap.get(4)), int(pw), 3), np.uint8)
            if o == 0.0:
                for k, q in quads.items():
                    cv2.polylines(im, [q.astype(int)], True, (0, 255, 255) if k == k_lit else (0, 200, 0),
                                  5 if k == k_lit else 3)
                    cxy = q.mean(0).astype(int) - [30, -15]
                    cv2.putText(im, NAME[k], tuple(int(v) for v in cxy), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 10)
                    cv2.putText(im, NAME[k], tuple(int(v) for v in cxy), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                                (0, 255, 255) if k == k_lit else (255, 255, 255), 4)
            H, W = im.shape[:2]
            crop = im[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
            crop = cv2.resize(crop, (360, int(360 * crop.shape[0] / crop.shape[1])))
            cv2.putText(crop, f'{o:+.2f}s', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(crop)
        img = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        f = out / f"{t['frame']}.jpg"
        cv2.imwrite(str(f), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        files.append(f)
    print(len(files), 'images ->', out)


if __name__ == '__main__':
    main(sys.argv[1], *(int(x) for x in sys.argv[2:4]))
