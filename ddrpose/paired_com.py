"""同步雙鏡頭扶桿影片：腳部特寫量腿，另一軸量全身。"""
from __future__ import annotations

import numpy as np


def _project(x, motion, points, axis):
    """先對齊參考幀。以兩對箭頭的跨度估算踏板中心附近的像素位移 → 格。

    只取可觀測軸，所以不必把每個關節當成地面點，也不會混入逐幀腳深度的變動。
    """
    lr = np.subtract(points['R'], points['L']) / 2
    du = np.subtract(points['D'], points['U']) / 2
    row = np.linalg.solve(np.array([lr, du]), axis)
    p = x @ motion[:, :2, :2].transpose(0, 2, 1) + motion[:, None, :2, 2]
    z = np.einsum('nji,ni->nj', x, motion[:, 2, :2]) + motion[:, 2, 2, None]
    return (p @ row) / z


def _legs(q):
    # compute_com 的 Winter 模型，兩側合計。大腿靠髖的質量另計。
    knee = q[:, 13:15].mean(1)
    ankle = q[:, 15:17].mean(1)
    foot = q[:, 20:26].mean(1)
    return 2 * ((0.100 * 0.433 + 0.0465 * 0.567) * knee +
                0.0465 * 0.433 * ankle + 0.0145 * foot)


def _upper(q):
    # 左右髖偶爾會疊成同一點，直接用 Halpe 骨盆。貼頂的肩仍有橫向資訊，
    # 與頸部取平均，不從單肩和髖的差值外推。扶桿時兩腕都用觀測值。
    hip = q[:, 19]
    shoulder = (q[:, 5:7].mean(1) + q[:, 18]) / 2
    elbow = q[:, 7:9].mean(1)
    wrist = q[:, 9:11].mean(1)
    return (0.497 * (hip + shoulder) / 2 + 0.081 * (1.3 * shoulder - 0.3 * hip)
            + 2 * (0.028 * (0.564 * shoulder + 0.436 * elbow)
                   + 0.016 * (0.57 * elbow + 0.43 * wrist) + 0.006 * wrist
                   + 0.100 * 0.567 * hip))


def fuse(side, t, fps, active, x, motion, points, axis, pad):
    """只接受同時間軸、同踏板方向的兩份分析。回傳替換幀、踏板座標、診斷資訊。"""
    from .events import active_steps

    view, fr = side['view'], side['frames']
    if view['mode'] != 'homography' or view['com_mode'] != 'trunk' or side['calibration']['hidden_arms']:
        raise ValueError('第二鏡頭需要踏板校正、軀幹和雙臂')
    if len(fr['t']) != len(t) or not np.allclose(t, fr['t'], atol=0.5 / fps, rtol=0):
        raise ValueError('兩鏡頭時間軸不同')
    # 單邊偶爾把上機或下機認成一步。只縮短重心統計的頭尾，保留歌曲中段的休息。
    st = [s['t'] for s in active_steps(side['steps'])]
    if not st:
        raise ValueError('第二鏡頭沒有遊玩步')
    use = active & (t >= min(st) - 0.5) & (t <= max(st) + 0.5)
    if use.sum() < max(5 * fps, 0.8 * active.sum()):
        raise ValueError('兩鏡頭遊玩區間重疊不足')
    fused, info = _solve(side, fps, use, x, motion, points, axis, pad)
    return use, fused, info


def _solve(side, fps, use, x, motion, points, axis, pad):
    # 解聯立方程時用檔案裡的軸，讓 com_pad 投回同一軸就得到原本的 com_obs。
    # 計算關節位移和兩軸夾角時才把已四捨五入的軸還原為單位向量。
    fr = side['frames']
    other = np.asarray(side['view']['com_axis'], float)
    axes = np.stack([axis, other])
    if not np.isfinite(axes).all() or abs(np.linalg.norm(other) - 1) > 0.001:
        raise ValueError('第二鏡頭的重心軸無效')
    other = other / np.linalg.norm(other)
    if abs(np.linalg.det(np.stack([axis, other]))) < 0.5:
        raise ValueError('兩鏡頭可觀測軸夾角不足')
    side_obs = np.asarray(fr['com_obs'], float)
    if side_obs.shape != use.shape or not np.isfinite(side_obs[use]).all():
        raise ValueError('第二鏡頭遊玩期間缺少重心觀測值')

    foot = _project(x, motion, points, axis)
    skel = np.asarray(fr['kpts'], float)
    skel[(skel == -1).all(2)] = np.nan
    q = _project(skel, np.asarray(fr['M'], float).reshape(-1, 3, 3),
                 side['calibration']['points'], other)
    # 只補短暫缺點。長缺口不拿固定姿勢或單鏡頭混接，以免製造假事件。
    for j in (*range(5, 11), 15, 16, 18, 19):
        missing = use & ~np.isfinite(q[:, j])
        if not missing.any():
            continue
        ok = np.flatnonzero(np.isfinite(q[:, j]))
        if not len(ok):
            raise ValueError('第二鏡頭缺關節')
        k = np.flatnonzero(missing)
        i = np.searchsorted(ok, k)
        if (i == 0).any() or (i == len(ok)).any() or (ok[i] - ok[i - 1] > 0.25 * fps).any():
            raise ValueError('第二鏡頭關節缺口過長')
        q[k, j] = np.interp(k, ok, q[ok, j])

    # 只用兩腕都靠近各自慣用握點（約 4 cm 內）的幀估計，排序避免左右誤認。
    wrists = np.sort(q[:, 9:11], axis=1)
    held = use & (np.abs(wrists - np.median(wrists[use], 0)) < 0.15).all(1)
    if held.sum() < 0.5 * use.sum():
        raise ValueError('雙手未穩定扶桿')
    upper = _upper(q)
    # 腳部特寫的膝蓋常貼到畫面上緣。改以雙踝中點估上身的移動尺度，
    # 膝蓋只負責 Winter 模型裡大腿與小腿各自分到的質量。
    ankle = q[:, 15:17].mean(1)
    lag = max(1, round(fps))
    valid = held[lag:] & held[:-lag]
    da = (ankle[lag:] - ankle[:-lag])[valid]
    du = (upper[lag:] - upper[:-lag])[valid]
    if len(da) < fps or np.mean(da ** 2) < 0.05 ** 2:
        raise ValueError('扶桿期間雙踝位移不足')
    corr = float(np.corrcoef(da, du)[0, 1])
    if not np.isfinite(corr) or corr <= 0:
        raise ValueError('扶桿期間雙踝與上身位移無正相關')
    # 用一秒位移的均方根比。最小平方法的斜率還會乘上相關係數，
    # 扶桿時上身與腿不同步，直接套用該斜率會縮小推估的上身活動幅度。
    # 假設缺少的方向也有相同幅度比，最多讓骨盆以上與大腿近端跟著雙踝等量平移。
    upper_mass = 1 - 2 * (0.100 * 0.433 + 0.0465 + 0.0145)
    gain = min(float(np.linalg.norm(du) / np.linalg.norm(da)), upper_mass)

    # 上身位移沿側軸的分量已有觀測，只用踝中點推算正交分量，再投回腳部軸。
    # 腳部軸保留原本的慣用姿勢。側軸直接採用第二鏡頭的完整重心觀測。
    across = foot[:, 15:17].mean(1) - (axis @ other) * ankle
    primary = (_legs(foot) + gain * across + (axis @ other) * upper)[use]
    primary += np.nanmedian(pad[use] @ axis) - np.median(primary)
    fused = np.linalg.solve(axes, np.stack([primary, side_obs[use]])).T
    if not np.isfinite(fused).all() or np.max(np.abs(fused)) > 2.5:
        raise ValueError('雙鏡頭重心超出有效範圍')
    info = dict(side_axis=axes[1].tolist(), side_source='com_obs', upper_proxy='ankle',
                upper_gain=round(gain, 4), upper_corr=round(corr, 4),
                held_pct=round(100 * held.sum() / float(use.sum()), 1), frames=int(use.sum()))
    return fused, info
