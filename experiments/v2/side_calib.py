"""第五階段：側面鏡頭的踏板對應（單應矩陣），用腳部鏡頭已知的腳位置交叉校正。
兩個鏡頭來自同一個直播畫面（同步）。遊玩中、腳著地的幀：腳部鏡頭的 foot_pad（踏板座標）↔ 側面鏡頭的腳點（影像座標），
RANSAC 求 H，輸出四個箭頭板中心的影像座標（calib.json 的 points 格式）。

  python experiments/v2/side_calib.py <foot analysis.json> <side pose.npz> <out calib.json> [grid.jpg side.mp4]
"""
import json
import sys

import cv2
import numpy as np


def main(foot_json, side_pose, out, grid_jpg=None, side_mp4=None):
    a = json.load(open(foot_json, encoding='utf-8'))
    z = np.load(side_pose); K, S = z['kpts'], z['scores']
    fr = a['frames']; t = np.asarray(fr['t'])
    lit = [s['t'] for s in a['steps'] if s.get('lit')]
    act = (t >= min(lit)) & (t <= max(lit))
    FT = {'L': [20, 22, 24], 'R': [21, 23, 25]}
    src, dst = [], []
    for s_ in 'LR':
        fp = np.array([[np.nan, np.nan] if p is None else p for p in fr['foot_pad'][s_]], float)
        pl = np.asarray(fr['planted'][s_], bool)
        for i in np.where(pl & act & np.isfinite(fp).all(1))[0][::2]:
            if i < len(K) and S[i, FT[s_]].min() > 0.6:
                src.append(fp[i]); dst.append(K[i, FT[s_]].mean(0))
    src = np.array(src, np.float32); dst = np.array(dst, np.float32)
    H, m = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    err = np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1)
    pts = {k: [round(float(v), 1) for v in cv2.perspectiveTransform(np.array([[p]], np.float32), H)[0, 0]]
           for k, p in {'L': (-1, 0), 'D': (0, 1), 'U': (0, -1), 'R': (1, 0)}.items()}
    info = dict(pairs=len(src), inliers=int(m.sum()), median_px=round(float(np.median(err[m.ravel() > 0])), 1),
                pad_range=np.percentile(src, [5, 95], 0).round(2).tolist())
    json.dump({'points': pts, 'foot_offset': [0.0, 0.0], 'swap_feet': False, '_cross_calib': info},
              open(out, 'w', encoding='utf-8'))
    print(info, pts)
    if grid_jpg:
        cap = cv2.VideoCapture(side_mp4); cap.set(cv2.CAP_PROP_POS_FRAMES, 3000); ok, im = cap.read()
        im = cv2.resize(im, None, fx=2, fy=2)
        for g in np.arange(-1.5, 1.51, 1.0):
            for line in ([(g, y) for y in np.linspace(-1.5, 1.5, 20)], [(x, g) for x in np.linspace(-1.5, 1.5, 20)]):
                l = cv2.perspectiveTransform(np.array([line], np.float32), H)[0] * 2
                cv2.polylines(im, [l.astype(int)], False, (0, 255, 255), 1)
        for k, p in pts.items():
            cv2.putText(im, k, (int(p[0] * 2) - 6, int(p[1] * 2) + 6), 0, 0.6, (0, 0, 255), 2)
        cv2.imwrite(grid_jpg, im)


if __name__ == '__main__':
    main(*sys.argv[1:6])
