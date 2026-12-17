"""左右腳的客觀指標：10/10 同一次遊玩用兩台鏡頭拍（1010DDR 直播全畫面、footcam 腳部鏡頭）。
同一個亮燈步（同板、時間差 ≤ tol）在兩台鏡頭應判成同一隻腳 → 兩台一致率。
另外列出每支影片「左腳踩 → ／右腳踩 ←」的比例（交叉候選，越少不一定越好，只當參考）。
有人工標註（experiments/v2/label/labels/<vid>.json）時，也算腳別正確率。

  python experiments/v2/eval_lr.py <tag> [<tag> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, SHORT  # noqa: E402
from harness import vids  # noqa: E402

A, B = '2026-10-10_DDR_41m26-43m36', '2026-10-10_SpanishSnowyDance_footcam'
LABELS = Path(__file__).with_name('label') / 'labels'


def steps(vid, tag):
    f = CACHE / vid / f'v2_{tag}' / 'analysis.json'
    if not f.exists():
        return None
    return [s for s in json.loads(f.read_text(encoding='utf-8'))['steps'] if s.get('lit')]


def two_cam(tag, tol=0.07):
    sa, sb = steps(A, tag), steps(B, tag)
    if not sa or not sb:
        return None
    ta = np.array([s['t'] for s in sa]); tb = np.array([s['t'] for s in sb])
    # 兩台的時間差：讓同板亮燈步對上最多的位移
    best = None
    for d in np.arange(-20, 20, 0.0167):
        j = np.searchsorted(tb, ta + d).clip(1, len(tb) - 1)
        near = np.minimum(np.abs(tb[j] - ta - d), np.abs(tb[j - 1] - ta - d))
        sc = (near <= tol).sum()
        if best is None or sc > best[0]:
            best = (sc, d)
    d = best[1]
    same = diff = 0
    for s in sa:
        c = [x for x in sb if x['lit'] == s['lit'] and abs(x['t'] - s['t'] - d) <= tol]
        if not c:
            continue
        x = min(c, key=lambda x: abs(x['t'] - s['t'] - d))
        if x.get('pose_far') or s.get('pose_far'):
            continue
        same += x['foot'] == s['foot']; diff += x['foot'] != s['foot']
    return dict(delta=round(float(d), 3), matched=same + diff, agree=round(same / max(same + diff, 1), 3))


def human(vid, tag, tol=3):
    f = LABELS / f'{vid}.json'
    st = steps(vid, tag)
    if not f.exists() or not st:
        return None
    lab = json.loads(f.read_text(encoding='utf-8'))
    if lab.get('key') != 'frame':
        return None
    ok = bad = 0
    for fr, l in lab['labels'].items():
        if l.get('foot') not in ('L', 'R') or l.get('bad'):
            continue
        c = [s for s in st if abs(s['frame'] - int(fr)) <= tol]
        if not c:
            continue
        s = min(c, key=lambda s: abs(s['frame'] - int(fr)))
        ok += s['foot'] == l['foot']; bad += s['foot'] != l['foot']
    return dict(n=ok + bad, acc=round(ok / max(ok + bad, 1), 3)) if ok + bad else None


if __name__ == '__main__':
    sys.stdout.reconfigure(errors='replace')
    for tag in sys.argv[1:]:
        print(f'=== {tag}  兩台鏡頭腳別一致：{two_cam(tag)}')
        for vid in vids():
            st = steps(vid, tag)
            if not st:
                continue
            opp = sum(1 for s in st if (s['foot'], s['lit']) in (('L', '→'), ('R', '←')))
            far = sum(1 for s in st if s.get('pose_far'))
            print(f'  {SHORT.get(vid, vid[:24]):10s} 亮燈步 {len(st):4d}  交叉候選 {opp:3d} ({opp / len(st):.1%})'
                  f'  pose_far {far:3d}  人工 {human(vid, tag)}')
