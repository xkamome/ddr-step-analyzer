"""兩個 v2 tag 的 analysis.json 比較：步數、亮燈步、腳×板分布、亮燈色、交叉候選。

  python experiments/v2/cmp_steps.py <tagA> <tagB> [vid ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, SHORT  # noqa: E402
from harness import vids  # noqa: E402

from ddrpose.analyze import ARROW_SYM, _h_from_points  # noqa: E402
from ddrpose.glow import light_onsets, load_frames, panel_lights  # noqa: E402


def load(vid, tag):
    d = CACHE / vid / f'v2_{tag}'
    f = d / 'analysis.json'
    return (json.loads(f.read_text(encoding='utf-8')), d) if f.exists() else (None, d)


def onsets(a, d):
    pts = {k: np.asarray(v, float) for k, v in a['calibration']['points'].items() if k in 'LDUR'}
    z = np.load(d / 'glow.npz')
    info = {}
    L = panel_lights(load_frames(z), float(z['scale']), np.linalg.inv(_h_from_points(pts)), info)
    ons = light_onsets(L)
    # 起點當下（±2 幀）另一塊板也亮著
    co = sum(1 for i, k in ons if any(L[o][max(0, i - 2):i + 3].max() > 0.4 for o in L if o != k))
    return ons, info, co


def summary(a, d):
    lit = [s for s in a['steps'] if s.get('lit')]
    fp = Counter(s['foot'] + s['lit'] for s in lit)
    ons, info, co = onsets(a, d)
    return dict(steps=len(a['steps']), lit=len(lit), from_light=sum(bool(s.get('from_light')) for s in lit),
                onsets=len(ons), per_panel=dict(Counter(ARROW_SYM[k] for _, k in ons)), co_lit=co,
                colors=info.get('colors'), red_share=info.get('red_share'),
                opposite=fp.get('L→', 0) + fp.get('R←', 0), foot_panel=dict(sorted(fp.items())),
                parts=dict(Counter(s.get('part') for s in lit)))


if __name__ == '__main__':
    sys.stdout.reconfigure(errors='replace')
    ta, tb, *vs = sys.argv[1:]
    for vid in vs or vids():
        print(f'\n=== {SHORT.get(vid, vid[:30])}')
        for tag in (ta, tb):
            a, d = load(vid, tag)
            if a is None:
                print(f'  {tag}: (沒有 analysis.json)')
                continue
            s = summary(a, d)
            print(f'  {tag}: ' + json.dumps(s, ensure_ascii=False))
