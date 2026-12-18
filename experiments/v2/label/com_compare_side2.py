"""第五階段驗收結果：側面鏡頭方向的重心移動 vs Astra（com_side2_key.json、com_side2_out/）。
通過條件（advisor 建議）：明顯勝過「全部輸出 0」、大小比接近 1、對照組和 Astra 一致。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    key = json.loads((HERE / 'com_side2_key.json').read_text(encoding='utf-8'))
    ax = {'side': np.array(key['side_axis']), 'foot': np.array(key['foot_axis'])}
    ans = {}
    for f in sorted((HERE / 'com_side2_out').glob('com_*.json')):
        ans.update({it['image']: it for it in json.loads(f.read_text(encoding='utf-8'))['items']})
    rows = []
    print(f'{"image":12s} {"kind":7s} {"t":>7s} | {"side":>6s} {"astra":>6s} | {"foot":>6s} {"astra":>6s} conf')
    for p in key['pairs']:
        a = ans.get(p['image'])
        if not a:
            continue
        d = np.array([a['b_x'] - a['a_x'], -(a['b_y'] - a['a_y'])])    # 程式座標（y 朝 ↓）
        r = dict(kind=p['kind'], side=p['side'], foot=p['foot'], side_a=float(d @ ax['side']),
                 foot_a=float(d @ ax['foot']), conf=a['confidence'])
        rows.append(r)
        print(f'{p["image"]:12s} {p["kind"]:7s} {p["t_tgt"]:7.2f} | {r["side"]:+6.2f} {r["side_a"]:+6.2f} | '
              f'{r["foot"]:+6.2f} {r["foot_a"]:+6.2f} {r["conf"]:6s} {a["note"][:90]}')
    for cam in ('side', 'foot'):
        pk = [r for r in rows if r['kind'] == 'peak']
        x = np.array([r[cam] for r in pk]); y = np.array([r[cam + '_a'] for r in pk])
        big = np.abs(y) >= 0.08
        ct = [r for r in rows if r['kind'] == 'control']
        print(f'{cam}: peaks n={len(pk)}  MAE {np.mean(np.abs(x - y)):.3f} vs zero-predictor {np.mean(np.abs(y)):.3f}  '
              f'|prog|/|astra| median {np.median(np.abs(x)) / max(1e-6, np.median(np.abs(y))):.2f}  '
              f'corr {np.corrcoef(x, y)[0, 1]:.2f}  same sign where |astra|>=0.08: '
              f'{int((np.sign(x[big]) == np.sign(y[big])).sum())}/{int(big.sum())}  '
              f'controls |prog| {np.mean([abs(r[cam]) for r in ct]):.2f} |astra| {np.mean([abs(r[cam + "_a"]) for r in ct]):.2f}')


if __name__ == '__main__':
    main()
