"""第五階段驗收：側面鏡頭（看得到上半身）算出來的重心，和 Astra 對 994 的 20 個事件＋6 組對照比。

每台鏡頭只量得到一個方向（view.com_axis）。各自把 Astra 的 (b - a) 投影到該鏡頭的方向來比：
  foot  ＝腳部鏡頭（v2_<foot_tag>）
  side  ＝側面鏡頭（side 資料夾的 analysis.json）
兩台方向不同，合起來就是完整的 2D（踏板座標）。

  python com_compare_side.py <side analysis.json> [foot_tag]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FOOT_VID = '2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam'


def series(a):
    fr = a['frames']; fps = a['fps']
    t = np.asarray(fr['t'], float)
    st = [s['t'] for s in a['steps'] if s.get('lit')] or [s['t'] for s in a['steps']]
    act = (t >= min(st) + 0.5) & (t <= max(st) - 0.5)
    pad = np.array([[np.nan, np.nan] if p is None else p for p in fr['com_pad']], float)
    pad = pad - np.nanmedian(pad[act], 0)
    out = np.full_like(pad, np.nan)
    for c in range(2):
        ok = np.isfinite(pad[:, c])
        sm = uniform_filter1d(np.where(ok, pad[:, c], 0.0), max(1, int(0.1 * fps)))
        out[:, c] = np.where(ok, sm, np.nan)
    return t, out


def at(t, s, tt):
    i = int(np.argmin(np.abs(t - tt)))
    return s[i]


def main(side_json, foot_tag='p5e'):
    key = json.loads((HERE / 'com_key.json').read_text(encoding='utf-8'))
    ans = {}
    for f in sorted((HERE / 'com_out').glob('com_*.json')):
        ans.update({it['image']: it for it in json.loads(f.read_text(encoding='utf-8'))['items']})
    S = json.loads(Path(side_json).read_text(encoding='utf-8'))
    F = json.loads((ROOT / 'experiments' / 'cache' / FOOT_VID / f'v2_{foot_tag}' / 'analysis.json').read_text(encoding='utf-8'))
    ax = {'foot': np.array(F['view']['com_axis'], float), 'side': np.array(S['view']['com_axis'], float)}
    print('axes (pad coords, y=-1 is UP): foot', ax['foot'], ' side', ax['side'],
          f' angle between {np.degrees(np.arccos(abs(ax["foot"] @ ax["side"]))):.0f} deg')
    print('side calibration:', S['calibration']['source'], 'orientation_suspect', S['calibration'].get('orientation_suspect'),
          'com_conf', S['metrics'].get('com_conf'), S['metrics'].get('com_source_pct'))
    ser = {'foot': series(F), 'side': series(S)}
    rows = []
    for p in key['pairs']:
        a = ans.get(p['image'])
        if not a:
            continue
        d_astra = np.array([a['b_x'] - a['a_x'], -(a['b_y'] - a['a_y'])])   # 換到程式座標（y 朝 ↓）
        r = dict(img=p['image'], kind=p['kind'], t=p['t_tgt'], conf=a['confidence'])
        for cam in ('foot', 'side'):
            t, s = ser[cam]
            d = at(t, s, p['t_tgt']) - at(t, s, p['t_ref'])
            r[cam] = float(d @ ax[cam]); r[cam + '_astra'] = float(d_astra @ ax[cam])
        rows.append(r)
    print(f'{"image":12s} {"kind":7s} {"t":>7s} | {"foot":>6s} {"astra":>6s} | {"side":>6s} {"astra":>6s}')
    for r in rows:
        print(f'{r["img"]:12s} {r["kind"]:7s} {r["t"]:7.2f} | {r["foot"]:+6.2f} {r["foot_astra"]:+6.2f} | '
              f'{r["side"]:+6.2f} {r["side_astra"]:+6.2f}  {r["conf"]}')
    for cam in ('foot', 'side'):
        ev = [r for r in rows if r['kind'] == 'event' and np.isfinite(r[cam])]
        if not ev:
            continue
        x = np.array([r[cam] for r in ev]); y = np.array([r[cam + '_astra'] for r in ev])
        same = np.mean(np.sign(x) == np.sign(y)) * 100
        ratio = np.median(np.abs(x)) / max(1e-6, np.median(np.abs(y)))
        mae = np.mean(np.abs(x - y))
        corr = np.corrcoef(x, y)[0, 1] if len(x) > 2 else float('nan')
        ct = [r for r in rows if r['kind'] == 'control' and np.isfinite(r[cam])]
        print(f'{cam}: events n={len(ev)} same sign {same:.0f}%  |program|/|astra| median ratio {ratio:.2f}  '
              f'mean abs diff {mae:.2f}  corr {corr:.2f}  controls mean |program| '
              f'{np.mean([abs(r[cam]) for r in ct]):.2f}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
