"""雙鏡頭重心實驗。prepare 建立側面分析與單鏡頭對照，score 從逐幀輸出重算位移。"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / 'cache'
LABEL = HERE / 'label'
FOOT = '2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam'
SIDE = FOOT.removesuffix('footcam') + 'side'
SULK = '2026-12-10_01_Sulk_ESP14_PFC_footcam'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def analysis(vid, tag):
    return read(CACHE / vid / f'v2_{tag}' / 'analysis.json')


def prepare(tag):
    # 獨立 worktree 可能沒有個人的影片清單。只從七份基準重建，不覆寫已有清單。
    manifest = HERE.parent / 'videos.local.json'
    if not manifest.exists():
        vids = sorted(p.parent.parent.name for p in CACHE.glob('*/v2_p5e/analysis.json'))
        assert len(vids) == 7 and {FOOT, SULK} <= set(vids), vids
        data = dict(LIT=[v for v in vids if v not in (FOOT, SULK)], UNSCORED=[],
                    ALL=vids, GROUP={v: v for v in vids}, SHORT={v: v for v in vids})
        with manifest.open('x', encoding='utf-8') as out:
            json.dump(data, out, ensure_ascii=False, indent=2)
        print('建立本機清單', manifest)

    import harness
    harness.snap(tag)
    side = CACHE / SIDE / f'v2_{tag}'
    side.mkdir(exist_ok=True)
    for name in harness.FILES:
        src = side.parent / 'v2_p5u' / name
        if src.is_file():
            shutil.copy2(src, side / name)
    mono = harness.prep(FOOT, tag + 'mono')
    assert not (mono / 'com_side.json').exists()
    for folder, calib in [(side, read(side.parent / 'calib.json')), (mono, harness.user_calib(FOOT))]:
        print('分析', folder, flush=True)
        subprocess.run([sys.executable, '-X', 'utf8', '-c', harness.RUNNER, str(harness.src_dir(tag)),
                        str(folder), json.dumps(calib)], check=True)
    shutil.copy2(side / 'analysis.json', harness.prep(FOOT, tag) / 'com_side.json')


def series(a, axis=None):
    from scipy.ndimage import uniform_filter1d

    fr = a['frames']
    if axis is None:
        y = np.asarray(fr['com_obs'], float)
    else:
        y = np.array([p or [np.nan, np.nan] for p in fr['com_pad']]) @ axis
    ok = np.isfinite(y)
    d = np.where(ok, y - np.nanmedian(y), 0.)
    return np.where(ok, uniform_filter1d(d, max(1, int(0.1 * a['fps'])), axis=0), np.nan)


def compare(name, camera, axis, before, after):
    key = read(LABEL / (name + '_key.json'))
    answers = {q['image']: q for p in (LABEL / (name + '_out')).glob('com_*.json')
               for q in read(p)['items']}
    rows, ctrl = [], []
    for pair in key['pairs']:
        ans = answers[pair['image']]
        i, j = pair['ref'], pair['tgt']
        target = np.array([ans['b_x'] - ans['a_x'], ans['a_y'] - ans['b_y']]) @ axis
        row = (target, before[j] - before[i], after[j] - after[i])
        if pair['kind'] == 'control':
            ctrl.append(row)
        elif name != 'com_Sulk' or ans['confidence'] != 'low':
            rows.append(row)
    print(name, camera, '峰值 / 對照', len(rows), len(ctrl))
    assert np.isfinite(rows + ctrl).all()
    if camera == '2D':
        for group, data in [('峰值', rows), ('對照', ctrl)]:
            y, old, new = np.asarray(data).transpose(1, 0, 2)
            print(' ', group, '平均向量誤差 全零 / before / after',
                  np.round([np.linalg.norm(e, axis=1).mean() for e in (y, old-y, new-y)], 4))
        return
    y, old, new = np.array(rows).T
    large = abs(y) >= 0.08
    for label, x in [('before', old), ('after', new)]:
        print(f'  {label} MAE={np.mean(abs(x-y)):.4f} zero={np.mean(abs(y)):.4f} '
              f'medians={np.median(abs(x)):.3f}/{np.median(abs(y)):.3f} '
              f'ratio={np.median(abs(x))/max(np.median(abs(y)), 1e-6):.2f} '
              f'corr={np.corrcoef(x,y)[0,1]:.3f} sign={sum(x*y>0)}/{len(x)} '
              f'large={sum((x*y>0)&large)}/{large.sum()}')
    if ctrl:
        print('  對照平均絕對位移 Astra / before / after', np.mean(np.abs(ctrl), 0).round(4))


def check_origin(foot, side, tracks, mask):
    """沿用 eval_com 的靜止條件，固定同一批幀，分開看原點與軌跡的影響。"""
    from scipy.signal import savgol_filter
    from eval_com import nan2

    fr = foot['frames']
    left, right = [nan2(fr['foot_pad'][k]) for k in 'LR']
    mid, seg = (left + right) / 2, right - left
    both = np.asarray(fr['planted']['L'], bool) & np.asarray(fr['planted']['R'], bool)
    valid = mask & both & np.isfinite(mid).all(1)
    win = int(0.3 * foot['fps']) | 1
    sf = side['frames']
    smid = (nan2(sf['foot_pad']['L']) + nan2(sf['foot_pad']['R'])) / 2
    other = side['view']['com_axis']
    print('兩鏡頭腳中點投到側軸的中位數', np.round([np.nanmedian(m[mask] @ other) for m in (mid, smid)], 4))

    def residual(pos):
        k = np.clip(((pos - left) * seg).sum(1) / ((seg ** 2).sum(1) + 1e-9), 0, 1)
        return pos - (left + k[:, None] * seg)

    def pct(delta, sel):
        return round(float((np.linalg.norm(delta[sel], axis=1) <= 0.35).mean() * 100), 1)

    for a in [foot, *tracks]:
        c = nan2(a['frames']['com_pad'])
        ok = np.isfinite(c).all(1)
        idx = np.arange(len(c))
        cc = np.column_stack([np.interp(idx, idx[ok], col[ok]) for col in c.T])
        sm = savgol_filter(cc, win, 2, axis=0)
        vel = savgol_filter(cc, win, 2, deriv=1, axis=0) * foot['fps']
        st = valid & ok & (np.linalg.norm(vel, axis=1) < 0.5)
        diff = residual(sm)
        bad = st & (np.linalg.norm(diff, axis=1) > 0.35)
        offset = np.nanmedian((c - mid)[mask], 0)
        print(a['id'], '共同遊玩內靜止幀', st.sum(), 'inside%', pct(diff, st),
              '偏出 / 往後', bad.sum(), (bad & (diff[:, 1] > 0)).sum(),
              '相對腳中點中位數', offset.round(4), '僅試算移除偏移後%', pct(residual(sm - offset), st))
        if a is foot:
            base_st, base_diff = st, diff
        else:
            shared = st & base_st
            print('  同時靜止幀', shared.sum(), 'inside% p5e / 本版', pct(base_diff, shared), pct(diff, shared),
                  '偏出時側鏡頭自身重心相對腳中點的側軸中位數',
                  round(float(np.nanmedian((np.asarray(sf['com_obs'], float) - smid @ other)[bad])), 4) if bad.any() else None)


def score(tag):
    import harness
    failures = []
    for vid, old_tag, new_tag in ([(v, 'p5e', tag) for v in harness.vids()] +
                                  [(FOOT, 'p5e', tag + 'mono'), (SIDE, 'p5u', tag)]):
        a, b = analysis(vid, old_tag), analysis(vid, new_tag)
        steps = a['steps'] == b['steps']
        kpts = a['frames']['kpts'] == b['frames']['kpts']
        changed = [k for k in a.keys() | b.keys() if k != 'id' and a.get(k) != b.get(k)]
        print(vid, new_tag, 'steps 相同', steps, 'kpts 相同', kpts, '變動', changed)
        if not (steps and kpts) or (changed and (vid, new_tag) != (FOOT, tag)):
            failures.append((vid, new_tag))
        if vid == SULK:
            compare('com_Sulk', 'foot', a['view']['com_axis'], series(a), series(b))
        del a, b

    foot, side, new = analysis(FOOT, 'p5e'), analysis(SIDE, 'p5u'), analysis(FOOT, tag)
    info = new['view'].get('com_fusion')
    print('融合', info)
    for a in (foot, new):
        print(a['id'], {k: v for k, v in a['metrics'].items() if k.startswith('com_')})
        print('事件 (秒, 格)', [(e['t'], e['dev']) for e in a['events']])
    for name in ('com', 'com_side2'):
        compare(name, 'foot', foot['view']['com_axis'], series(foot), series(new))
        # 基準側軸由獨立側鏡頭取得，新版必須從主分析的雙鏡頭座標投回同一軸。
        axis = side['view']['com_axis']
        compare(name, 'side', axis, series(side), series(new, axis))
        compare(name, '2D', np.eye(2), series(foot, np.eye(2)), series(new, np.eye(2)))
    assert info and not failures, failures
    fr = new['frames']
    mask = np.zeros(len(fr['t']), bool)
    for start, end in info['ranges']:
        mask[start:end+1] = True
    assert mask.sum() == info['frames'] and all(mask[e['frame']] for e in new['events'])
    pad = np.array([p or [np.nan, np.nan] for p in fr['com_pad']])[mask]
    err = np.abs(pad @ new['view']['com_axis'] - np.asarray(fr['com_obs'], float)[mask])
    print('主軸投影最大捨入差', err.max(), '踏板中位數', np.median(pad, 0))
    assert err.max() < 0.003
    if tag != 'ax1':
        side_err = pad @ side['view']['com_axis'] - np.asarray(side['frames']['com_obs'], float)[mask]
        print('側軸逐幀最大絕對誤差 / 任兩幀位移最大誤差', abs(side_err).max(), np.ptp(side_err))
        assert info['side_source'] == 'com_obs' and abs(side_err).max() < 1e-6
        for field in ('com_pad', 'com_obs', 'com_ground', 'com', 'com_rel'):
            assert all(fr[field][i] == foot['frames'][field][i] for i in np.flatnonzero(~mask)), field
        prior = [analysis(FOOT, 'ax1')] if (CACHE / FOOT / 'v2_ax1/analysis.json').exists() else []
        check_origin(foot, side, prior + [new], mask)


if __name__ == '__main__':
    cmd, tag = sys.argv[1:]
    assert tag.startswith('ax') and tag.isalnum()
    {'prepare': prepare, 'score': score}[cmd](tag)
