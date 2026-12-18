"""量各骨架方法的腳部座標誤差 → experiments/results/foot_precision.json。

用法：python -X utf8 experiments/foot/baseline.py [method ...]   （預設 halpe rtmw）
"""
from __future__ import annotations

import sys

from footlib import CROSS_PAIR, LIT, SHORT, cross_view, foot_pixels, jitter_dispersion, load_pose, pad_feet, \
    panel_hit, press_samples, sync_offset
from common import RESULTS, load_json, save_json

sys.stdout.reconfigure(errors='replace')


def run(methods):
    out = load_json(RESULTS / 'foot_precision.json', {})
    delta, nmatch, na, nb = sync_offset(*CROSS_PAIR)
    print(f'sync 1010DDR→footcam δ={delta:.3f}s, onsets matched {nmatch} / {na} / {nb}')
    out['_sync'] = dict(delta=delta, matched=nmatch, n_a=na, n_b=nb)
    out.setdefault('_pixels', {})
    for v in LIT:
        out['_pixels'][SHORT[v]] = foot_pixels(v)
    samples = {v: press_samples(v) for v in LIT}
    for m in methods:
        res = {}
        for smooth in (False, True):
            tag = 'smooth' if smooth else 'raw'
            feet = {}
            for v in LIT:
                try:
                    feet[v] = pad_feet(v, *load_pose(v, m)[1:], smooth=smooth)
                except FileNotFoundError:
                    print(f'{m}: {v} 沒有骨架檔，略過')
            for point in ('front', 'heel', 'toe'):
                cell = {}
                for v, fv in feet.items():
                    cell[SHORT[v]] = jitter_dispersion(fv, samples[v], point)
                if all(v in feet for v in CROSS_PAIR):
                    cell['cross_view'] = cross_view(feet[CROSS_PAIR[0]], feet[CROSS_PAIR[1]], point, delta=delta)
                res[f'{tag}/{point}'] = cell
                if point == 'front':
                    res[f'{tag}/panel_hit'] = {SHORT[v]: panel_hit(fv, samples[v]) for v, fv in feet.items()}
                    print(f"{m:8s} {tag:6s} panel_hit " +
                          ' '.join(f"{k}={c['hit']:.3f}" for k, c in res[f'{tag}/panel_hit'].items()))
                cv = cell.get('cross_view', {})
                jit = [c['jitter']['p50'] for k, c in cell.items() if k != 'cross_view']
                disp = [c['dispersion']['p50'] for k, c in cell.items() if k != 'cross_view']
                print(f"{m:8s} {tag:6s} {point:5s} cross p50={cv.get('p50', float('nan')):.3f} "
                      f"p90={cv.get('p90', float('nan')):.3f} out={cv.get('out', float('nan')):.2f} (n={cv.get('n')}) | "
                      f"jitter p50={' '.join(f'{x:.3f}' for x in jit)} | disp p50={' '.join(f'{x:.3f}' for x in disp)}")
        out[m] = res
    for k, v in out['_pixels'].items():
        print('pixels', k, v)
    save_json(out, RESULTS / 'foot_precision.json')


if __name__ == '__main__':
    run(sys.argv[1:] or ['halpe', 'rtmw'])
