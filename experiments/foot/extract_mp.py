"""MediaPipe Pose Landmarker Heavy（33 點）→ Halpe26 排列，存 experiments/cache/<vid>/pose_mp.npz。

- 輸入：用基準骨架（data/<vid>/pose.npz）的人框放大 1.25 倍、補成正方形後裁切（整個人，不只腳），
  IMAGE 模式（框每幀會動，VIDEO 模式的內部追蹤會假設畫面連續）。
- 腳：MediaPipe 只有 heel 與 foot_index（腳尖一點）→ Halpe 的大趾、小趾都放 foot_index。
- 信心：visibility × presence（和 RTMPose 的分數尺度不同，融合時不要直接比）。

用法（venv-mp）：python -X utf8 experiments/foot/extract_mp.py [vid ...]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(errors='replace')
ROOT = Path(__file__).resolve().parents[2]
DATA, CACHE = ROOT / 'data', ROOT / 'experiments' / 'cache'
MODEL = Path(os.environ['LOCALAPPDATA']) / 'ddr-pose' / 'models' / 'pose_landmarker_heavy.task'
LIT = json.loads((ROOT / 'experiments' / 'videos.local.json').read_text(encoding='utf-8'))['LIT']

# Halpe26 索引 ← MediaPipe 33 索引
MP2HALPE = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16,
            11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28,
            20: 31, 21: 32, 22: 31, 23: 32, 24: 29, 25: 30}


def person_box(k, s, w, h, thr=0.3, expand=1.25):
    m = s > thr
    if m.sum() < 4:
        return None
    p = k[m]
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 * expand + 20
    return int(cx - half), int(cy - half), int(2 * half)


def crop_square(frame, x, y, size):
    """可超出畫面（補黑邊）的正方形裁切。"""
    h, w = frame.shape[:2]
    out = np.zeros((size, size, 3), frame.dtype)
    sx0, sy0, sx1, sy1 = max(0, x), max(0, y), min(w, x + size), min(h, y + size)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y:sy1 - y, sx0 - x:sx1 - x] = frame[sy0:sy1, sx0:sx1]
    return out


def to_halpe(lms):
    K = np.zeros((26, 2), np.float32)
    S = np.zeros(26, np.float32)
    P = np.array([[l.x, l.y] for l in lms], np.float32)
    C = np.array([(l.visibility or 0) * (l.presence or 1) for l in lms], np.float32)
    for hh, mm in MP2HALPE.items():
        K[hh], S[hh] = P[mm], C[mm]
    K[18], S[18] = (P[11] + P[12]) / 2, min(C[11], C[12])
    K[19], S[19] = (P[23] + P[24]) / 2, min(C[23], C[24])
    K[17], S[17] = P[0] + (P[0] - K[18]) * 0.5, C[0]
    return K, S


def extract(vid, landmarker):
    z = np.load(DATA / vid / 'pose.npz')
    t, K0, S0, V0 = z['t'], z['kpts'], z['scores'], z['valid']
    meta = json.loads((DATA / vid / 'meta.json').read_text(encoding='utf-8'))
    src = Path(meta['source']) if Path(meta['source']).is_absolute() else ROOT / meta['source']
    n = len(t)
    K = np.zeros((n, 26, 2), np.float32)
    S = np.zeros((n, 26), np.float32)
    V = np.zeros(n, bool)
    cap = cv2.VideoCapture(str(src))
    i, t0 = 0, time.time()
    import mediapipe as mp
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        if V0[i]:
            b = person_box(K0[i], S0[i], frame.shape[1], frame.shape[0])
            if b is not None:
                x, y, size = b
                img = cv2.cvtColor(crop_square(frame, x, y, size), cv2.COLOR_BGR2RGB)
                r = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
                if r.pose_landmarks:
                    k, s = to_halpe(r.pose_landmarks[0])
                    K[i] = k * size + np.array([x, y], np.float32)
                    S[i] = s
                    V[i] = True
        i += 1
        if i % 300 == 0:
            print(f'{vid}: {i}/{n} {(time.time() - t0) / i:.3f}s/frame', flush=True)
    cap.release()
    np.savez_compressed(CACHE / vid / 'pose_mp.npz', t=t, kpts=K, scores=S, valid=V)
    print(f'{vid}: done {i} frames, detected {V.sum()} / valid {V0.sum()}, {(time.time() - t0) / max(i, 1):.3f}s/frame')


if __name__ == '__main__':
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),
                                        running_mode=vision.RunningMode.IMAGE, num_poses=1,
                                        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3)
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        for v in (sys.argv[1:] or LIT):
            if (CACHE / v / 'pose_mp.npz').exists():
                print(f'{v}: already done'); continue
            extract(v, lm)
    print('ALL DONE')
