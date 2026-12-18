"""最終驗收評分：任意版本的 analysis.json，在 com_hold 題目的 ref/tgt 幀上算重心移動，和 Astra 比。
沿該 analysis 的 com_axis 比（每台鏡頭只量得到那個方向）；若 analysis 有 2D 融合（view.com_axis 為 None 或另給 --2d），
也比 2D 距離。

  python com_score_hold.py <analysis.json> [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from com_compare_side import series

HERE = Path(__file__).resolve().parent


def main(paths):
    key = json.loads((HERE / 'com_hold_key.json').read_text(encoding='utf-8'))
    ans = {}
    for f in sorted((HERE / 'com_hold_out').glob('com_*.json')):
        ans.update({it['image']: it for it in json.loads(f.read_text(encoding='utf-8'))['items']})
    for p_ in paths:
        A = json.loads(Path(p_).read_text(encoding='utf-8'))
        ax = A['view'].get('com_axis')
        t, s = series(A)
        rows = []
        for p in key['pairs']:
            a = ans.get(p['image'])
            if not a:
                continue
            da = np.array([a['b_x'] - a['a_x'], -(a['b_y'] - a['a_y'])])
            dp = s[p['tgt']] - s[p['ref']]
            rows.append((p['kind'], dp, da, a['confidence']))
        print(p_)
        if ax is not None:
            ax = np.array(ax)
            x = np.array([r[1] @ ax for r in rows]); y = np.array([r[2] @ ax for r in rows])
            ok = np.isfinite(x)
            x, y = x[ok], y[ok]
            big = np.abs(y) >= 0.08
            print(f'  axis {ax.round(3)} n={len(x)}  MAE {np.mean(np.abs(x - y)):.3f} (always-zero {np.mean(np.abs(y)):.3f})  '
                  f'|prog|/|astra| {np.median(np.abs(x)) / max(1e-6, np.median(np.abs(y))):.2f}  '
                  f'corr {np.corrcoef(x, y)[0, 1]:.2f}  sign {int((np.sign(x[big]) == np.sign(y[big])).sum())}/{int(big.sum())}')
        X = np.array([r[1] for r in rows]); Y = np.array([r[2] for r in rows])
        ok = np.isfinite(X).all(1)
        e = np.linalg.norm(X[ok] - Y[ok], axis=1)
        print(f'  2D (only meaningful if both axes are measured): mean err {e.mean():.3f}  always-zero {np.linalg.norm(Y[ok], axis=1).mean():.3f}')


if __name__ == '__main__':
    main(sys.argv[1:])
