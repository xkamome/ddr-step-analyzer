"""比對 Astra 推估的重心移動（com_out/*.json）和程式的推估（com_key.json）。

只比程式量得到的方向（com_axis）：Astra 的 (b - a) 投影到這個方向，和程式的 dev(B) - dev(A) 比。
Astra 座標 y = +1 是 ↑，程式踏板座標 y = -1 是 ↑。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    key = json.loads((HERE / 'com_key.json').read_text(encoding='utf-8'))
    ax = np.array(key['com_axis'], float)
    ax_astra = np.array([ax[0], -ax[1]])               # 換到 Astra 座標（y 朝 ↑）
    ans = {}
    for f in sorted((HERE / 'com_out').glob('com_*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        print('side_camera:', r['side_camera'])
        for it in r['items']:
            ans[it['image']] = it
    rows = []
    for p in key['pairs']:
        a = ans.get(p['image'])
        if not a:
            continue
        d_astra = np.array([a['b_x'] - a['a_x'], a['b_y'] - a['a_y']])
        prog = p['dev'] - p['dev_ref']
        rows.append((p, a, float(d_astra @ ax_astra), prog, float(np.linalg.norm(d_astra))))
    print(f'{"image":12s} {"kind":7s} {"t_ref":>7s} {"t_tgt":>7s} {"prog":>6s} {"astra":>6s} {"|astra|":>7s} conf   note')
    for p, a, ap, pr, mag in rows:
        print(f'{p["image"]:12s} {p["kind"]:7s} {p["t_ref"]:7.2f} {p["t_tgt"]:7.2f} {pr:+6.2f} {ap:+6.2f} {mag:7.2f} '
              f'{a["confidence"]:6s} {a["note"][:110]}')
    ev = [(ap, pr, a['confidence']) for p, a, ap, pr, _ in rows if p['kind'] == 'event']
    ct = [(ap, pr) for p, a, ap, pr, _ in rows if p['kind'] == 'control']
    if ev:
        same = [np.sign(ap) == np.sign(pr) for ap, pr, _ in ev]
        big = [abs(ap) >= 0.15 for ap, pr, _ in ev]
        print(f'\nevents: n={len(ev)}  same direction {sum(same)}/{len(ev)}  '
              f'Astra also sees a shift >= 0.15 panel along this axis {sum(big)}/{len(ev)}  '
              f'both {sum(s and b for s, b in zip(same, big))}/{len(ev)}')
        print(f'  median |astra| {np.median([abs(x[0]) for x in ev]):.2f}  vs program {np.median([abs(x[1]) for x in ev]):.2f}')
        hi = [(ap, pr) for ap, pr, c in ev if c != 'low']
        if hi:
            print(f'  non-low confidence: n={len(hi)} same direction {sum(np.sign(a_) == np.sign(b_) for a_, b_ in hi)}')
    if ct:
        print(f'controls: n={len(ct)}  median |astra along axis| {np.median([abs(x[0]) for x in ct]):.2f} '
              f'(program {np.median([abs(x[1]) for x in ct]):.2f})')


if __name__ == '__main__':
    main()
