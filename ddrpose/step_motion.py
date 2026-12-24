"""每一步的動作：離地 → 空中 → 落地 → 站穩。

舊版的「擺動期」只取骨架自己偵測到的兩次落地之間，亮燈補進來的步（約 8 成）都沒有，
左右腳的樣本也不平均（12/10 Sulk：左 76、右 30）。這裡改成以「最終的每一步」為主：
往回找同一隻腳上一步之後，腳開始移動的那一幀＝離地。

量的都是「估計」：空中的腳投影到踏板平面會偏，路徑長度適合拿來和自己比（同腳、同起訖板），
不適合當絕對值。
"""
from __future__ import annotations

import numpy as np

from .events import active_steps

MOVE = 1.0      # 腳速（小腿長／秒）超過＝在動（同 detect_contacts 的 enter）
STILL = 0.6     # 低於＝站穩
# 沒亮燈的影片，模型會多抓約一半的假步（腳其實沒動），抬腳中位數被拉到接近 0。
# 腳在踏板上至少移動這麼多（格）才算一次抬腳；把 9 份有亮燈的分析當成沒燈重跑，
# 中位數和亮燈版的平均差 0.63 → 0.36 cm（門檻 0.2–0.4 結果差不多）。
MIN_MOVE_UNLIT = 0.3


def _r(x, d=3):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def measure(steps, fps, t, speed, heel, toe, foot_pad, S_loc, shank_cm, max_swing_s=1.2):
    """為 steps 裡每個箭頭步加上 st['motion']；回傳和舊版 swings 相同格式的清單（給既有的抬腳指標用）。
    有亮燈的影片只量亮燈的步；整支都沒有亮燈時，量踩在箭頭板上的步（模型或骨架判定的）。"""
    n = len(t)
    targets = {id(st) for st in active_steps(steps)}
    swings = []
    by_foot = {}
    for st in sorted(steps, key=lambda s: s['frame']):
        by_foot.setdefault(st['foot'], []).append(st)
    for s, ss in by_foot.items():
        v = np.nan_to_num(speed[s], nan=0.0)
        for i, st in enumerate(ss):
            if id(st) not in targets:
                continue
            panel = st.get('lit') or st.get('panel')
            a = min(int(st['frame']), n - 1)
            prev = ss[i - 1] if i > 0 else None
            m = dict(valid=False, flags=[])
            lo = max(0, a - int(max_swing_s * fps))
            if prev is not None:
                lo = max(lo, int(prev['frame']) + 1)
                m['from_panel'] = prev.get('lit') or prev.get('panel')
                m['prev_t'] = prev['t']
            # 離地：從落地往回，找「最後一段在動」的開頭
            k = a
            while k > lo and v[k] < MOVE:          # 落地前幾幀可能已減速
                k -= 1
            jack = prev is not None and m.get('from_panel') == panel
            if k <= lo or v[k] < MOVE:
                if not jack:
                    m['flags'].append('no_swing')  # 換板卻沒看到腳在動：多半是骨架沒抓到或腳別判錯
                    st['motion'] = m
                    continue
                # 同一板連踩（jack）：腳本來就在板上，只量原地抬了多少
                take = max(lo, a - int(0.25 * fps))
                m['kind'] = 'jack_still'           # 看不到抬腳：不進 swings（抬腳高度≈0 會拉低平均）
                td = a
            else:
                while k > lo and v[k - 1] >= STILL:
                    k -= 1
                take = k
                m['kind'] = 'jack' if jack else 'move'
                # 著地：用位置判斷（速度是 7 幀平滑後的，會比實際停下晚 2–3 幀）。
                # 落地後的位置＝亮燈後 0–2 幀腳掌中心的中位數；從速度峰值往後，第一次進到它 0.12 小腿長內＝著地。
                hi_ = min(n - 1, a + int(0.15 * fps))
                pkv = take + int(np.argmax(v[take:a + 1]))
                C = (heel[s] + toe[s]) / 2
                plant = np.nanmedian(C[a:min(n, a + 3)], 0)
                td = pkv
                if np.isfinite(plant).all():
                    tol = 0.12 * S_loc[s][a]
                    while td < hi_ and not (np.linalg.norm(C[td] - plant) < tol):
                        td += 1
                else:
                    while td < hi_ and v[td] >= MOVE:
                        td += 1
            if st.get('lit'):                      # 沒亮燈的步，a 是模型估的踩下時間，不是亮燈
                m['lit_lag_ms'] = _r((a - td) / fps * 1000, 0)
            # 抬腳高度、路徑的基準線取到「站穩」（著地與亮燈較晚者），著地那幀腳可能還沒完全踩平
            seg = np.arange(take, max(td, a, take + 1) + 1)
            if len(seg) < 2:
                m['flags'].append('too_short')
                st['motion'] = m
                continue
            # 抬腳高度：腳最低點（腳跟、腳尖 y 較大者）相對於離地點→落地點連線，以小腿長換算
            low = np.nanmax(np.c_[heel[s][seg, 1], toe[s][seg, 1]], 1)
            if np.isnan(low).all():
                m['flags'].append('no_track')
                st['motion'] = m
                continue
            low = np.where(np.isnan(low), np.nanmedian(low), low)
            base = np.interp(seg, [seg[0], seg[-1]], [low[0], low[-1]])
            lift_rel = float(np.nanmax(base - low) / np.nanmean(S_loc[s][seg]))
            pk = int(seg[np.nanargmax(base - low)])
            # 地面上的路徑（估）
            P = foot_pad[s][seg]
            ok = ~np.isnan(P).any(1)
            path = direct = lat = None
            if ok.sum() >= 3:
                Q = P[ok]
                path = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())
                d = Q[-1] - Q[0]
                direct = float(np.linalg.norm(d))
                if direct > 1e-6:
                    nrm = np.array([-d[1], d[0]]) / direct
                    lat = float(np.max(np.abs((Q - Q[0]) @ nrm)))
                else:
                    lat = float(np.max(np.linalg.norm(Q - Q[0], axis=1)))
            # 落地後站穩：腳速連續 3 幀 < STILL
            e = td
            lim = min(n - 3, td + int(0.4 * fps))
            while e < lim and not (v[e:e + 3] < STILL).all():
                e += 1
            settle = (e - td) / fps if e < lim else None
            slide = None
            if settle is not None and not np.isnan(foot_pad[s][[td, e]]).any():
                slide = float(np.linalg.norm(foot_pad[s][e] - foot_pad[s][td]))
            m.update(valid=True, takeoff_frame=int(take), landing_frame=int(td),
                     lit_frame=int(a) if st.get('lit') else None,
                     swing_ms=_r((td - take) / fps * 1000, 0), lift_peak_frame=pk,
                     lift_cm_est=_r(lift_rel * shank_cm, 1), lift_rel=_r(lift_rel),
                     path_est=_r(path), direct=_r(direct),
                     extra_est=_r(None if path is None else path - direct),
                     lateral_est=_r(lat), peak_speed=_r(float(v[seg].max()), 2),
                     settle_ms=_r(None if settle is None else settle * 1000, 0), slide=_r(slide))
            st['motion'] = m
            if m['kind'] != 'jack_still' and (st.get('lit') or (direct or 0) >= MIN_MOVE_UNLIT):
                swings.append(dict(foot=s, t0=_r(t[take]), t1=_r(t[td]), lift=_r(lift_rel), lift_cm=m['lift_cm_est']))
    _flag_outliers(steps)
    return swings


def _flag_outliers(steps, z_hi=2.5, extra_floor=0.15, lift_floor_cm=3.0):
    """和自己比：同腳、同起訖板的步之間，繞路（多走的距離）或抬腳特別多的步標記出來。"""
    groups = {}
    for st in steps:
        m = st.get('motion') or {}
        if m.get('valid') and m.get('from_panel'):
            groups.setdefault((st['foot'], m['from_panel'], st.get('lit') or st.get('panel')), []).append(st)
    lifts = {}
    for st in steps:
        m = st.get('motion') or {}
        if m.get('valid') and m.get('lift_cm_est') is not None:
            lifts.setdefault(st['foot'], []).append(m['lift_cm_est'])
    for key, ss in groups.items():
        ex = np.array([st['motion']['extra_est'] if st['motion']['extra_est'] is not None else np.nan for st in ss])
        if np.isfinite(ex).sum() < 5:
            continue
        med = np.nanmedian(ex)
        mad = 1.4826 * np.nanmedian(np.abs(ex - med)) + 0.02
        for st, x in zip(ss, ex):
            if np.isfinite(x) and (x - med) / mad > z_hi and x - med > extra_floor:
                st['motion']['flags'].append('extra_path')
    for s, ls in lifts.items():
        ls = np.array(ls)
        if len(ls) < 10:
            continue
        med = np.median(ls)
        mad = 1.4826 * np.median(np.abs(ls - med)) + 0.3
        for st in steps:
            m = st.get('motion') or {}
            if st['foot'] == s and m.get('valid') and m.get('lift_cm_est') is not None:
                if (m['lift_cm_est'] - med) / mad > z_hi and m['lift_cm_est'] - med > lift_floor_cm:
                    m['flags'].append('high_lift')
