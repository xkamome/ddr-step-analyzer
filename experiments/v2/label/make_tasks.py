"""產生人工標註的題目：從 analysis.json 的亮燈步抽樣（亮燈＝板位與時間的標準答案，
腳別與著地部位要人看）。左腳踩 →、右腳踩 ← 的步（交叉候選）全部收，其餘隨機。

  python experiments/v2/label/make_tasks.py <vid> <n> [analysis.json 路徑]
輸出 experiments/v2/label/tasks/<vid>.json（不含預測結果，避免影響判斷）
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name('tasks')


def main(vid, n, src=None):
    a = json.loads(Path(src or ROOT / 'data' / vid / 'analysis.json').read_text(encoding='utf-8'))
    meta = json.loads((ROOT / 'data' / vid / 'meta.json').read_text(encoding='utf-8'))
    lit = [s for s in a['steps'] if s.get('lit')]
    opp = [s for s in lit if (s['foot'], s['lit']) in (('L', '→'), ('R', '←'))]
    rest = [s for s in lit if s not in opp]
    rnd = random.Random(20261217)
    pick = opp[:max(0, min(len(opp), n // 3))]
    pick += rnd.sample(rest, min(len(rest), n - len(pick)))
    pick.sort(key=lambda s: s['frame'])
    tasks = [dict(id=i, frame=int(s['frame']), t=float(s['t']), panel=s['lit'],
                  img=s.get('img'), dur=s.get('dur')) for i, s in enumerate(pick)]
    OUT.mkdir(exist_ok=True)
    f = OUT / f'{vid}.json'
    f.write_text(json.dumps(dict(vid=vid, video=f'/data/{vid}/preview.mp4', width=meta['width'],
                                 height=meta['height'], fps=a['fps'], tasks=tasks), ensure_ascii=False),
                 encoding='utf-8')
    idx_f = OUT / 'index.json'
    idx = json.loads(idx_f.read_text(encoding='utf-8')) if idx_f.exists() else []
    idx = [x for x in idx if x['vid'] != vid] + [dict(vid=vid, label=vid[:40], n=len(tasks))]
    idx_f.write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f, len(tasks), 'tasks', f'(交叉候選 {sum(1 for s in pick if s in opp)})')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
