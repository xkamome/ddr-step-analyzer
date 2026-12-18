"""下半身高解析：用基準骨架（data/<vid>/pose.npz）定出下半身框，再跑一次 RTMPose-x Halpe26。

兩種框：
- crophip：臀部以下（約放大 2 倍）
- cropknee：膝蓋以下（約放大 3–4 倍）
下半身點（臀膝踝、腳趾腳跟）換成裁切結果，其他點沿用基準。輸出 pose_<name>.npz（同 pose.npz 格式）。

本機（實驗 venv 的套件，OpenVINO 內顯）：
    python -X utf8 experiments/foot/extract_crop.py [vid ...]
    → experiments/cache/<vid>/pose_<name>.npz
Colab（colab_pack.py 打包的資料夾：<data>/<vid>/pose.npz＋source.<副檔名>；只需要 numpy、opencv、rtmlib、onnxruntime-gpu）：
    python extract_crop.py --backend onnxruntime --device cuda --data <data> --out <out>

每 --ckpt 幀存一次暫存檔（pose_crop.partial.npz），中斷後重跑同一個指令會接續。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(errors='replace')
POSE_URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
            'rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip')
LB = list(range(11, 17)) + list(range(20, 26))
BOXES = {'crophip': [11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 24, 25],
         'cropknee': [13, 14, 15, 16, 20, 21, 22, 23, 24, 25]}
VIDEO_EXT = ('.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v')
PARTIAL = 'pose_crop.partial.npz'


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


def paths(vid, data=None, out=None):
    """回傳（基準骨架、原始影片、輸出資料夾）。data=None：專案內的配置；否則是 colab_pack.py 打包的資料夾。"""
    if data is None:
        from footlib import CACHE, pose_path
        from common import source_path
        return pose_path(vid, 'halpe'), source_path(vid), CACHE / vid
    d = Path(data) / vid
    src = next((p for p in sorted(d.iterdir()) if p.stem == 'source' and p.suffix.lower() in VIDEO_EXT), None)
    if src is None:
        raise FileNotFoundError(f'{d} 裡沒有 source.<副檔名> 影片')
    return d / 'pose.npz', src, Path(out or data) / vid


def _save_partial(odir, i, names, res):
    tmp = odir / ('tmp_' + PARTIAL)
    np.savez(tmp, i=i, names=np.array(names),
             kpts=np.stack([res[n][0] for n in names]).astype(np.float32),
             scores=np.stack([res[n][1] for n in names]).astype(np.float32))
    tmp.replace(odir / PARTIAL)


def _load_partial(odir, names, shape):
    """回傳（已完成幀數, 結果）；沒有暫存檔或對不上就 (0, None)。"""
    p = odir / PARTIAL
    if not p.exists():
        return 0, None
    try:
        with np.load(p) as z:   # 要關檔：Windows 上開著的檔案不能被下一次存檔覆寫
            i, got, K, S = int(z['i']), [str(n) for n in z['names']], z['kpts'], z['scores']
        if got != list(names) or K.shape != (len(names),) + tuple(shape):
            raise ValueError('內容和這次的設定對不上')
        return i, {n: (K[j].astype(float), S[j].astype(float)) for j, n in enumerate(names)}
    except Exception as e:  # 壞掉的暫存檔不該擋住整個工作
        print(f'暫存檔不能用，從頭跑（{e}）')
        return 0, None


def extract(vid, pose, names, data=None, out=None, ckpt=600, limit=0):
    pose_file, src, odir = paths(vid, data, out)
    z = np.load(pose_file)
    t, K0, S0, V0 = z['t'], z['kpts'].astype(float), z['scores'].astype(float), z['valid'].astype(bool)
    n = min(limit, len(K0)) if limit else len(K0)
    odir.mkdir(parents=True, exist_ok=True)
    start, res = _load_partial(odir, names, K0.shape)
    if res is None:
        res = {m: (K0.copy(), S0.copy()) for m in names}
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f'{vid}: 打不開影片 {src}')
    i = 0
    while i < min(start, n) and cap.grab():   # 逐幀跳過（seek 在部分影片格式會對不準幀）
        i += 1
    if i:
        print(f'{vid}: 從第 {i} 幀接續', flush=True)
    i0, t0 = i, time.time()
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if V0[i]:
            for m in names:
                b = box_from(K0[i], S0[i], BOXES[m], w, h)
                if b is None:
                    continue
                k, s = pose(frame, bboxes=[b])
                K, S = res[m]
                K[i, LB], S[i, LB] = k[0][LB], s[0][LB]
        i += 1
        if i % 300 == 0:
            print(f'{vid}: {i}/{n} {(time.time() - t0) / (i - i0):.3f}s/frame', flush=True)
        if ckpt and i % ckpt == 0 and i < n:
            _save_partial(odir, i, names, res)
    cap.release()
    if i != n:
        print(f'{vid}: WARNING 讀到 {i} 幀，骨架 {n} 幀')
    for m in names:
        K, S = res[m]
        np.savez_compressed(odir / f'pose_{m}.npz', t=t, kpts=K.astype(np.float32),
                            scores=S.astype(np.float32), valid=V0)
    (odir / PARTIAL).unlink(missing_ok=True)
    dt = time.time() - t0
    print(f'{vid}: done {i} frames in {dt:.0f}s ({dt / max(i - i0, 1):.3f}s/frame)', flush=True)


def make_pose(backend, device):
    from rtmlib import RTMPose
    if backend == 'onnxruntime':
        import onnxruntime as ort
        try:   # 讓 onnxruntime-gpu 找得到 pip 裝的 CUDA／cuDNN（有這個函式的版本才呼叫）
            getattr(ort, 'preload_dlls', lambda: None)()
        except Exception as e:
            print(f'preload_dlls 失敗（{e}）')
    pose = RTMPose(POSE_URL, model_input_size=(288, 384), backend=backend, device=device)
    if backend == 'onnxruntime':
        prov = pose.session.get_providers()
        print('onnxruntime providers:', prov, flush=True)
        if device.startswith('cuda') and 'CUDAExecutionProvider' not in prov:
            print('WARNING: GPU 沒有啟用，現在是用 CPU 跑（會很慢）。請確認執行階段是 GPU、裝的是 onnxruntime-gpu。', flush=True)
    return pose


def main():
    ap = argparse.ArgumentParser(description='下半身裁切後再跑一次 RTMPose')
    ap.add_argument('vids', nargs='*', help='影片 id；不給就全部')
    ap.add_argument('--backend', choices=['openvino', 'onnxruntime'], default='openvino')
    ap.add_argument('--device', help='openvino：gpu／cpu（預設 gpu）；onnxruntime：cuda／cpu（預設 cuda）')
    ap.add_argument('--data', help='colab_pack.py 打包的資料夾（不給＝用專案的 data/ 與 experiments/cache/）')
    ap.add_argument('--out', help='輸出資料夾（預設：專案是 experiments/cache，--data 模式是 --data 本身）')
    ap.add_argument('--ckpt', type=int, default=600, help='每幾幀存一次暫存檔（0＝不存）')
    ap.add_argument('--limit', type=int, default=0, help='只跑前幾幀（測試用，必須搭配 --data 與 --out）')
    a = ap.parse_args()
    if a.limit and not (a.data and a.out):
        ap.error('--limit 會產生不完整的結果，必須搭配 --data 與 --out，避免蓋到正式的 cache')
    if a.out and not a.data:
        ap.error('--out 只能和 --data 一起用')
    if a.vids:
        vids = a.vids
    elif a.data:
        vids = sorted(p.name for p in Path(a.data).iterdir() if (p / 'pose.npz').exists())
    else:
        from footlib import LIT
        vids = LIT
    names = list(BOXES)
    pose = None
    for v in vids:
        odir = paths(v, a.data, a.out)[2]
        if all((odir / f'pose_{m}.npz').exists() for m in names):
            print(f'{v}: already done', flush=True)
            continue
        if pose is None:
            pose = make_pose(a.backend, a.device or ('gpu' if a.backend == 'openvino' else 'cuda'))
        extract(v, pose, names, a.data, a.out, a.ckpt, a.limit)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
