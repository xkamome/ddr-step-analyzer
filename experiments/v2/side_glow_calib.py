"""第五階段：側面鏡頭的箭頭板位置，用「已知時間的亮燈」找。
腳部鏡頭已經知道每次亮燈的時間與箭頭；側面鏡頭在亮燈後（+4 幀）減掉亮燈前（-8 幀），
↑↓ 看紅色、←→ 看藍色增加最多的區塊，取重心；每個箭頭取中位數＝板中心（燈在板子中央的箭頭圖案）。

  python experiments/v2/side_glow_calib.py <foot analysis.json> <side.mp4> <out calib.json> [check.jpg]
"""
import json
import sys

import cv2
import numpy as np

COL = {'←': 'b', '→': 'b', '↑': 'r', '↓': 'r'}
KEY = {'←': 'L', '↓': 'D', '↑': 'U', '→': 'R'}


def chroma(img, c):
    f = img.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return (r - np.maximum(g, b)) if c == 'r' else (b - np.maximum(g, r))


def main(foot_json, side_mp4, out, check=None):
    a = json.load(open(foot_json, encoding='utf-8'))
    cap = cv2.VideoCapture(side_mp4)

    def grab(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read(); return im if ok else None

    res = {}
    for ar in '←↓↑→':
        ss = [s for s in a['steps'] if s.get('lit') and s.get('panel') == ar]
        cs = []
        for s in ss[::2][:60]:
            A, B = grab(max(0, s['frame'] - 8)), grab(s['frame'] + 4)
            if A is None or B is None:
                continue
            d = chroma(B, COL[ar]) - chroma(A, COL[ar])
            d = cv2.GaussianBlur(d, (0, 0), 2)
            d[:150] = 0                                   # 只看踏板區（畫面下半）
            if d.max() < 25:
                continue
            m = d > 0.5 * d.max()
            ys, xs = np.nonzero(m)
            w = d[m]
            cs.append((float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())))
        if cs:
            c = np.median(np.array(cs), 0)
            res[KEY[ar]] = dict(center=[round(float(c[0]), 1), round(float(c[1]), 1)], n=len(cs),
                                spread=np.round(np.percentile(np.array(cs), [25, 75], 0), 1).tolist())
    print(json.dumps(res, ensure_ascii=False))
    pts = {k: v['center'] for k, v in res.items()}
    json.dump({'points': pts, 'foot_offset': [0.0, 0.0], 'swap_feet': False, '_glow_calib': res},
              open(out, 'w', encoding='utf-8'))
    if check:
        im = cv2.resize(grab(3000), None, fx=2, fy=2)
        for k, (x, y) in pts.items():
            cv2.circle(im, (int(x * 2), int(y * 2)), 6, (0, 255, 255), -1)
            cv2.putText(im, k, (int(x * 2) + 8, int(y * 2)), 0, 0.8, (0, 0, 255), 2)
        cv2.imwrite(check, im)


if __name__ == '__main__':
    main(*sys.argv[1:5])
