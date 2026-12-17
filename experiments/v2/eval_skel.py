"""骨架穩定度：python experiments/v2/eval_skel.py <tag> [...]

- 站穩抖動：一步著地後、同一隻腳下一次離地前，腳其實沒動；量腳尖（大小趾中點）、腳跟、腳踝離這段中位數的距離，
  以小腿長為單位，取 p50／p90（越小越穩；真值≈0，但腳在板上轉動、滑動也會算進去）。
- 跳點：某一幀跳開 >0.35 小腿長、下一幀又跳回來（來回方向相反）的次數，每千幀。
- 全身加速度：所有點二階差分的中位數（小腿長／幀²）；太低表示平滑過頭，要搭配著地誤差一起看。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, SHORT  # noqa: E402
from harness import vids  # noqa: E402

J = {'L': dict(knee=13, ankle=15, bt=20, st=22, heel=24), 'R': dict(knee=14, ankle=16, bt=21, st=23, heel=25)}


def load(vid, tag):
    f = CACHE / vid / f'v2_{tag}' / 'analysis.json'
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding='utf-8'))


def stats(a):
    K = np.array(a['frames']['kpts'], float)
    K[K < 0] = np.nan
    n = len(K)
    shank = np.nanmedian(np.r_[[np.linalg.norm(K[:, j['knee']] - K[:, j['ankle']], axis=1) for j in J.values()]])
    dev = {'toe': [], 'heel': [], 'ankle': []}
    for s, j in J.items():
        ss = sorted([x for x in a['steps'] if x['foot'] == s and (x.get('motion') or {}).get('valid')], key=lambda x: x['frame'])
        for cur, nxt in zip(ss[:-1], ss[1:]):
            lo = cur['motion']['landing_frame'] + 1
            hi = min(nxt['motion']['takeoff_frame'] - 1, lo + int(0.4 * a['fps']))   # 著地後 0.4 秒內
            if hi - lo < 3:
                continue
            seg = slice(lo, hi + 1)
            for name, P in (('toe', (K[seg, j['bt']] + K[seg, j['st']]) / 2), ('heel', K[seg, j['heel']]), ('ankle', K[seg, j['ankle']])):
                d = np.linalg.norm(P - np.nanmedian(P, 0), axis=1) / shank
                dev[name] += list(d[np.isfinite(d)])
    sp = 0
    for s, j in J.items():
        for jj in (j['ankle'], j['heel'], j['bt']):
            D = np.diff(K[:, jj], axis=0)
            m = np.linalg.norm(D, axis=1) / shank
            big = m > 0.35
            sp += int(np.sum(big[:-1] & big[1:] & ((D[:-1] * D[1:]).sum(1) < 0)))
    acc = np.linalg.norm(np.diff(K, 2, axis=0), axis=2) / shank
    out = {k: (np.percentile(v, 50), np.percentile(v, 90), len(v)) for k, v in dev.items() if v}
    return out, sp / n * 1000, float(np.nanmedian(acc))


def main(tags):
    for vid in vids():
        row = []
        for tag in tags:
            a = load(vid, tag)
            if a is None:
                continue
            d, sp, acc = stats(a)
            row.append(f"{tag}: 腳尖 p50/p90 {d['toe'][0]:.3f}/{d['toe'][1]:.3f}  腳跟 {d['heel'][0]:.3f}/{d['heel'][1]:.3f}"
                       f"  踝 {d['ankle'][1]:.3f}  跳點 {sp:.1f}/千幀  加速度 {acc:.4f}")
        print(f"{SHORT.get(vid, vid[:12])}\n   " + "\n   ".join(row))


if __name__ == '__main__':
    sys.stdout.reconfigure(errors='replace')
    main(sys.argv[1:])
