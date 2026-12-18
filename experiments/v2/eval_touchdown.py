"""程式的著地幀 vs 看圖標註（Claude／Astra 的 touchdown_tile）：python experiments/v2/eval_touchdown.py <tag>"""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(errors='replace')
L = Path(__file__).resolve().parent / 'label'
CACHE = Path(__file__).resolve().parents[1] / 'cache'
tag = sys.argv[1]
ref = {}   # (vid, frame) -> tile offset
for vid, pat in [('IMG_1194', 'IMG_1194_*.json'), ('IMG_1194', 'heel_IMG_1194_*.json'), ('2026-03-26_2', 'heel_2026-03-26_2_*.json')]:
    for f in (L / 'foot_out').glob(pat):
        for i in json.loads(f.read_text(encoding='utf-8'))['items']:
            if i['confidence'] != 'low' and i['touchdown_tile'] not in ('none',):
                ref[(vid, int(i['image'].split('.')[0]))] = int(i['touchdown_tile'])
for fr, l in json.loads((L / 'claude_foot_IMG_1194.json').read_text(encoding='utf-8'))['items'].items():
    if l['td'] != '?': ref[('IMG_1194', int(fr))] = int(l['td'])
err = {}
for vid in {v for v, _ in ref}:
    a = json.loads((CACHE / vid / f'v2_{tag}' / 'analysis.json').read_text(encoding='utf-8'))
    lit = [s for s in a['steps'] if s.get('lit')]
    for (v, fr), off in ref.items():
        if v != vid: continue
        s = min(lit, key=lambda s: abs(s['frame'] - fr))
        m = s.get('motion') or {}
        if m.get('valid') and m.get('landing_frame') is not None:
            err.setdefault(vid, []).append((m['landing_frame'] - s['frame']) - off)
for vid, e in err.items():
    e = np.array(e)
    print(f'{tag} {vid}: n {len(e)}  誤差（幀，程式-標註） 中位 {np.median(e):+.1f}  |誤差| 中位 {np.median(np.abs(e)):.1f}  ≤1幀 {np.mean(np.abs(e) <= 1):.0%}  分布 {np.bincount(np.clip(e + 5, 0, 10).astype(int), minlength=11).tolist()}')
