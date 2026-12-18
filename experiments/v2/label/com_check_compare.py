"""com_check.py 的結果：Astra 的重心移動（投影到程式量得到的方向）和舊版／新版比，看哪一版比較接近。

  python com_check_compare.py <短名>     # 讀 com_<短名>_key.json、com_<短名>_out/*.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main(short):
    key = json.loads((HERE / f'com_{short}_key.json').read_text(encoding='utf-8'))
    ax = np.array(key['com_axis'], float)
    ax_a = np.array([ax[0], -ax[1]])                  # Astra 座標 y 朝 ↑
    ans = {}
    for f in sorted((HERE / f'com_{short}_out').glob('com_*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        print('camera:', r['side_camera'])
        ans.update({it['image']: it for it in r['items']})
    print(f'{"image":12s} {"kind":7s} {"t_tgt":>7s} {"old":>6s} {"new":>6s} {"astra":>6s} conf    closer  note')
    eo, en = [], []
    for p in key['pairs']:
        a = ans.get(p['image'])
        if not a:
            continue
        ap = float(np.array([a['b_x'] - a['a_x'], a['b_y'] - a['a_y']]) @ ax_a)
        e_old, e_new = abs(p['old'] - ap), abs(p['new'] - ap)
        closer = 'new' if e_new < e_old - 0.02 else ('old' if e_old < e_new - 0.02 else '=')
        if p['kind'] == 'peak' and a['confidence'] != 'low':
            eo.append(e_old); en.append(e_new)
        print(f'{p["image"]:12s} {p["kind"]:7s} {p["t_tgt"]:7.2f} {p["old"]:+6.2f} {p["new"]:+6.2f} {ap:+6.2f} '
              f'{a["confidence"]:7s} {closer:6s}  {a["note"][:100]}')
    if eo:
        print(f'\npeaks (non-low confidence) n={len(eo)}: mean |old - astra| {np.mean(eo):.2f}, '
              f'mean |new - astra| {np.mean(en):.2f}; new closer in {sum(n_ < o_ - 0.02 for o_, n_ in zip(eo, en))}, '
              f'old closer in {sum(o_ < n_ - 0.02 for o_, n_ in zip(eo, en))}')


if __name__ == '__main__':
    main(sys.argv[1])
