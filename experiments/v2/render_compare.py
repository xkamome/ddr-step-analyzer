"""改前／改後骨架並排影片：python experiments/v2/render_compare.py <vid> <tagA> <tagB> <起秒> <秒數> [輸出]"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'experiments' / 'cache'
FF = os.environ.get('FFMPEG', 'ffmpeg')   # ffmpeg 執行檔（環境變數 FFMPEG，預設用 PATH 上的 ffmpeg）
BONES = [(5, 7, 'L'), (7, 9, 'L'), (6, 8, 'R'), (8, 10, 'R'), (5, 6, 'C'), (11, 12, 'C'), (5, 11, 'L'), (6, 12, 'R'),
         (11, 13, 'L'), (13, 15, 'L'), (12, 14, 'R'), (14, 16, 'R'),
         (15, 24, 'L'), (15, 20, 'L'), (20, 22, 'L'), (24, 20, 'L'), (16, 25, 'R'), (16, 21, 'R'), (21, 23, 'R'), (25, 21, 'R')]
COL = {'L': (255, 160, 60), 'R': (60, 120, 255), 'C': (230, 230, 230)}


def draw(im, K, sc):
    for a, b, s in BONES:
        if K[a][0] < 0 or K[b][0] < 0 or sc[a] < 0.3 or sc[b] < 0.3:
            continue
        cv2.line(im, tuple(int(v) for v in K[a]), tuple(int(v) for v in K[b]), COL[s], 2, cv2.LINE_AA)
    for j in range(26):
        if K[j][0] >= 0 and sc[j] >= 0.3:
            cv2.circle(im, tuple(int(v) for v in K[j]), 2, (255, 255, 255), -1, cv2.LINE_AA)


def main(vid, ta, tb, t0, dur, out=None):
    meta = json.loads((ROOT / 'data' / vid / 'meta.json').read_text(encoding='utf-8'))
    src = meta['source'] if Path(meta['source']).is_absolute() else str(ROOT / meta['source'])
    A = [json.loads((CACHE / vid / f'v2_{t}' / 'analysis.json').read_text(encoding='utf-8'))['frames'] for t in (ta, tb)]
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    sc_ = meta['width'] / W
    f0, f1 = int(t0 * fps), int((t0 + dur) * fps)
    out = Path(out or ROOT / 'experiments' / 'v2' / f'compare_{vid[:24]}_{ta}_{tb}.mp4')
    z = 2 if max(W, H) < 800 else 1
    p = subprocess.Popen([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{2 * W * z}x{H * z + 40}',
                          '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', str(out)], stdin=subprocess.PIPE)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for i in range(f0, f1):
        ok, im = cap.read()
        if not ok:
            break
        tiles = []
        for F, lab in zip(A, ('改前 ' + ta, '改後 ' + tb)):
            t = im.copy()
            if i < len(F['kpts']):
                K = (np.array(F['kpts'][i]) / sc_).tolist()
                draw(t, K, F['score'][i])
            t = cv2.resize(t, (W * z, H * z))
            tiles.append(t)
        row = np.hstack(tiles)
        bar = np.zeros((40, row.shape[1], 3), np.uint8)
        for k, lab in enumerate(('BEFORE ' + ta, 'AFTER ' + tb)):
            cv2.putText(bar, lab, (10 + k * W * z, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(bar, f'{i / fps:6.2f}s', (row.shape[1] - 130, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        p.stdin.write(np.vstack([bar, row]).tobytes())
    p.stdin.close(); p.wait()
    print('->', out)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], a[2], float(a[3]), float(a[4]), *(a[5:6]))
