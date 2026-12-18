"""腳跟腳尖反向（腳尖朝後 >120°，真正轉身也會算進去）的比例、俯視圖顯示方向的反向比例與有效比例、亮燈一致率、994 使用者標的部位一致數。用法：eval_heel.py <analysis.json> [...]"""
import json, sys, numpy as np
LAB = json.load(open(str(__import__('pathlib').Path(__file__).with_name('label') / 'labels' / '2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam.json'), encoding='utf-8'))['labels']
MAP = {'toe': {'腳尖'}, 'heel': {'腳跟'}, 'flat': {'全腳', '腳掌中段'}}
for p in sys.argv[1:]:
    A = json.load(open(p, encoding='utf-8'))
    st = [s for s in A['steps'] if s.get('heel_pad') and s.get('toe_pad') and s['heel_pad'][0] is not None]
    out = []
    for foot in 'LR':
        a = np.array([abs(np.degrees(np.arctan2(*(np.subtract(s['toe_pad'], s['heel_pad']) * [1, -1])))) for s in st if s['foot'] == foot])
        out.append(f'{foot} 反向 {100 * np.mean(a > 120):.0f}%')
    if any('show_vec' in s for s in A['steps']):     # 9 版起：俯視圖畫腳用的方向（None＝方向不可靠，不畫方向）
        sv = [s for s in A['steps'] if s.get('show_vec')]
        for foot in 'LR':
            a = np.array([abs(np.degrees(np.arctan2(*(np.multiply(s['show_vec'], [1, -1]))))) for s in sv if s['foot'] == foot])
            out.append(f'顯示{foot} {100 * np.mean(a > 120):.0f}%')
        out.append(f'顯示有效 {100 * len(sv) / len(A["steps"]):.0f}%')
    L = np.array([np.linalg.norm(np.subtract(s['toe_pad'], s['heel_pad'])) for s in st])
    M = A['metrics']
    line = f"{p.split('/')[-3][:28]:28s} {'  '.join(out)}  腳長中位 {np.median(L):.2f} p90 {np.percentile(L, 90):.2f}  亮燈一致 {M.get('lit_agree_pct')}%  板外 {M.get('offpanel_pct')}%  板緣 {M.get('edge_pct')}%"
    if 'ButterflyTwist' in p:
        ok = n = 0
        for fr, lb in LAB.items():
            if lb.get('bad') or 'part' not in lb or 'foot' not in lb: continue
            c = [s for s in A['steps'] if s['foot'] == lb['foot'] and abs(s['frame'] - int(fr)) <= 8]
            if not c: continue
            s = min(c, key=lambda s: abs(s['frame'] - int(fr))); n += 1; ok += s.get('part') in MAP[lb['part']]
        line += f'  標註部位一致 {ok}/{n}'
    print(line)
