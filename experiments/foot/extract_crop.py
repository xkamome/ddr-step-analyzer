"""下半身高解析：用基準骨架（data/<vid>/pose.npz）定出下半身框，再跑一次 RTMPose-x Halpe26（OpenVINO 內顯）。

兩種框：
- crophip：臀部以下（約放大 2 倍）
- cropknee：膝蓋以下（約放大 3–4 倍）
下半身點（臀膝踝、腳趾腳跟）換成裁切結果，其他點沿用基準。輸出 experiments/cache/<vid>/pose_<name>.npz（同 pose.npz 格式）。

用法（實驗 venv 的套件）：python -X utf8 experiments/foot/extract_crop.py [vid ...]
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from footlib import CACHE, DATA, LIT, load_pose
from common import source_path

sys.stdout.reconfigure(errors='replace')
POSE_URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
            'rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip')
LB = list(range(11, 17)) + list(range(20, 26))
BOXES = {'crophip': [11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 24, 25],
         'cropknee': [13, 14, 15, 16, 20, 21, 22, 23, 24, 25]}


def box_from(k, s, idx, w, h, thr=0.3, margin=0.25):
    m = s[idx] > thr
    if m.sum() < 4:
        return None
    p = k[idx][m]
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    size = max(x1 - x0, y1 - y0)
    pad = margin * size + 8
    return np.array([max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)])


def extract(vid, pose, names):
    t, K0, S0, V0 = load_pose(vid, 'halpe')
    out = {n: (K0.copy(), S0.copy()) for n in names}
    cap = cv2.VideoCapture(str(source_path(vid)))
    i, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok or i >= len(K0):
            break
        h, w = frame.shape[:2]
        if V0[i]:
            for n in names:
                b = box_from(K0[i], S0[i], BOXES[n], w, h)
                if b is None:
                    continue
                k, s = pose(frame, bboxes=[b])
                K, S = out[n]
                K[i, LB], S[i, LB] = k[0][LB], s[0][LB]
        i += 1
        if i % 300 == 0:
            print(f'{vid}: {i}/{len(K0)} {(time.time() - t0) / i:.3f}s/frame', flush=True)
    cap.release()
    if i != len(K0):
        print(f'{vid}: WARNING 讀到 {i} 幀，骨架 {len(K0)} 幀')
    for n in names:
        K, S = out[n]
        np.savez_compressed(CACHE / vid / f'pose_{n}.npz', t=t, kpts=K.astype(np.float32),
                            scores=S.astype(np.float32), valid=V0)
    print(f'{vid}: done {i} frames in {time.time() - t0:.0f}s ({(time.time() - t0) / max(i, 1):.3f}s/frame)')


if __name__ == '__main__':
    from rtmlib import RTMPose
    args = sys.argv[1:]
    device = 'gpu'
    pose = RTMPose(POSE_URL, model_input_size=(288, 384), backend='openvino', device=device)
    names = list(BOXES)
    for v in (args or LIT):
        if all((CACHE / v / f'pose_{n}.npz').exists() for n in names):
            print(f'{v}: already done'); continue
        extract(v, pose, names)
    print('ALL DONE')
