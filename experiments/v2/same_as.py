"""兩版 analysis.json 是否逐欄位相同（略過 id、schema、steps[].show_vec），並列亮燈事件差異（Counter，同幀同箭頭重複也算）。
用法：same_as.py BASE TAG（例：same_as.py p7b0 p7dsp）。宣稱「腳別、配燈不變」的修改，七支都應該是 removed 0 added 0。"""
import json, sys
from collections import Counter
from pathlib import Path
base, tag = sys.argv[1], sys.argv[2]
def rd(p): return json.loads(p.read_text(encoding='utf-8'))
def strip(A):
    A = dict(A); A.pop('id', None); A.pop('schema', None)
    A['steps'] = [{k: v for k, v in s.items() if k != 'show_vec'} for s in A['steps']]
    return A
def ev(A): return Counter((s['frame'], s['lit'], s['foot'], bool(s.get('from_light')), bool(s.get('reassigned')), bool(s.get('pose_far'))) for s in A['steps'] if s.get('lit'))
def diff(a, b, path=''):
    if type(a) != type(b): return [path]
    if isinstance(a, dict):
        out = []
        for k in set(a) | set(b):
            if k not in a or k not in b: out.append(path + '.' + k)
            else: out += diff(a[k], b[k], path + '.' + k)
        return out
    if isinstance(a, list):
        if len(a) != len(b): return [path + f'[len {len(a)}!={len(b)}]']
        out = []
        for i, (x, y) in enumerate(zip(a, b)): out += diff(x, y, path + f'[{i}]')
        return out
    return [] if a == b or (a != a and b != b) else [path]
root = Path('experiments/cache')
for p in sorted(root.glob(f'*/v2_{base}/analysis.json')):
    q = p.parents[1] / f'v2_{tag}' / 'analysis.json'
    if not q.exists(): continue
    a, b = rd(p), rd(q)
    x, y = ev(a), ev(b)
    d = diff(strip(a), strip(b))
    sv = [s.get('show_vec', 'MISSING') for s in b['steps']]
    print(f"{p.parents[1].name[:30]:30s} 事件 removed {sum((x-y).values())} added {sum((y-x).values())}  其他差異 {len(d)} {d[:4]}  show_vec 有效 {sum(v not in (None, 'MISSING') for v in sv)}/{len(sv)}")
