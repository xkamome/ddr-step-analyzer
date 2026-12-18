"""每一步動作的覆蓋率與分布：python experiments/v2/eval_motion.py <tag> [...]"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, SHORT  # noqa: E402
from harness import vids  # noqa: E402


def main(tag):
    print(f'=== {tag}')
    for vid in vids():
        f = CACHE / vid / f'v2_{tag}' / 'analysis.json'
        if not f.exists():
            continue
        a = json.loads(f.read_text(encoding='utf-8'))
        lit = [s for s in a['steps'] if s.get('lit')]
        mv = [s['motion'] for s in lit if (s.get('motion') or {}).get('valid')]
        fl = Counter(x for s in lit for x in (s.get('motion') or {}).get('flags', []))
        sw = a.get('swings', [])
        lift = {ft: np.median([w['lift_cm'] for w in sw if w['foot'] == ft and w['lift_cm'] is not None] or [np.nan])
                for ft in 'LR'}
        med = lambda k: np.nanmedian([m[k] for m in mv if m.get(k) is not None] or [np.nan])
        print(f"  {SHORT.get(vid, vid[:24]):10s} 動作覆蓋 {len(mv)}/{len(lit)} ({len(mv) / max(len(lit), 1):.0%})"
              f"  swings 左{sum(w['foot'] == 'L' for w in sw)}/右{sum(w['foot'] == 'R' for w in sw)}"
              f"  抬腳 cm 左{lift['L']:.1f} 右{lift['R']:.1f}  擺動 {med('swing_ms'):.0f}ms"
              f"  多走 {med('extra_est'):.2f}格  站穩 {med('settle_ms'):.0f}ms  旗標 {dict(fl)}")


if __name__ == '__main__':
    sys.stdout.reconfigure(errors='replace')
    for tg in sys.argv[1:]:
        main(tg)
