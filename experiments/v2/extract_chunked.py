"""分段擷取骨架（可中斷續跑）：每 CHUNK 幀存一個 part_XXXX.npz，已存在的段落跳過；全部完成後合併成 pose.npz＋meta.json，
格式和 ddrpose.pose.extract 相同。記憶體不足被系統停掉時，重跑同一行指令即可接著做。

  python experiments/v2/extract_chunked.py <video> <out_dir> [quality]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ddrpose import pose as P  # noqa: E402

CHUNK = 1000


def run_chunk(video, a, b, det, pose_model):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    ts, K, S, V = [], [], [], []
    prev_box = None
    w = h = 0
    for i in range(a, b):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        cands = []
        if prev_box is None or (i - a) % P.DET_EVERY == 0:
            boxes = det(frame)
            cands = [bx[:4] for bx in boxes if (bx[2] - bx[0]) * (bx[3] - bx[1]) > 5000]
        if prev_box is not None:
            if cands:
                best = max(cands, key=lambda bx: P._iou(bx, prev_box))
                cands = [best] if P._iou(best, prev_box) > 0.3 else [prev_box]
            else:
                cands = [prev_box]
        best = None
        for bx in cands:
            k, s = pose_model(frame, bboxes=[bx])
            score = float(s[0][P.LOWER_BODY].mean())
            if best is None or score > best[2]:
                best = (k[0], s[0], score)
        if best is not None and best[2] > 0.25:
            K.append(best[0]); S.append(best[1]); V.append(True)
            prev_box = P._bbox_from_kpts(best[0], best[1], w, h)
        else:
            K.append(np.zeros((26, 2))); S.append(np.zeros(26)); V.append(False)
            prev_box = None
    cap.release()
    return np.asarray(ts), np.asarray(K, np.float32), np.asarray(S, np.float32), np.asarray(V), w, h


def main(video, out_dir, quality='accurate'):
    from rtmlib import YOLOX, RTMPose
    out = Path(out_dir); parts = out / 'parts'
    parts.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    url, size = P.POSE_MODELS[quality]
    det = YOLOX(P.DET_URL, model_input_size=(640, 640), backend='onnxruntime', device='cpu')
    pm = RTMPose(url, model_input_size=size, backend='onnxruntime', device='cpu')
    t0 = time.time()
    for a in range(0, n, CHUNK):
        f = parts / f'part_{a:06d}.npz'
        if f.exists():
            continue
        t, K, S, V, w, h = run_chunk(video, a, min(n, a + CHUNK), det, pm)
        np.savez_compressed(f, t=t, kpts=K, scores=S, valid=V, w=w, h=h)
        print(f'{a + len(t)}/{n}  {time.time() - t0:.0f}s', flush=True)
    fs = sorted(parts.glob('part_*.npz'))
    zs = [np.load(x) for x in fs]
    t = np.concatenate([z['t'] for z in zs]); t = t - t[0]
    np.savez_compressed(out / 'pose.npz', t=t, kpts=np.concatenate([z['kpts'] for z in zs]),
                        scores=np.concatenate([z['scores'] for z in zs]), valid=np.concatenate([z['valid'] for z in zs]))
    meta = {'source': str(video), 'width': int(zs[0]['w']), 'height': int(zs[0]['h']), 'frames': len(t),
            'duration': float(t[-1]), 'quality': quality, 'seconds': round(time.time() - t0, 1), 'chunked': CHUNK}
    (out / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print('done', meta)


if __name__ == '__main__':
    main(*sys.argv[1:4])
