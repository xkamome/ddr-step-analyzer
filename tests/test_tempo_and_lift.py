"""BPM 推估與沒亮燈時的抬腳量測（不需要影片）：python tests/test_tempo_and_lift.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddrpose.events import estimate_bpm  # noqa: E402
from ddrpose.step_motion import measure  # noqa: E402


def test_bpm():
    """八分、十六分、混合：30 fps 量化＋踩點誤差 15 ms，都要推回原本的 BPM。"""
    rng = np.random.default_rng(0)
    for bpm in (105, 120, 137, 150, 180, 199):
        n16 = np.arange(int(60 * bpm / 60 * 4))
        for name, on in (('8th', n16 % 2 == 0), ('16th', n16 >= 0), ('mixed', (n16 % 2 == 0) | (rng.random(len(n16)) < 0.4))):
            t = n16[on] * 15 / bpm + rng.normal(0, 0.015, on.sum()) + 0.5
            got = estimate_bpm([dict(t=float(np.ceil(x * 30) / 30), lit='←') for x in t])
            assert abs(got - bpm) < 1, f'{name} {bpm} → {got}'


def _measure(lit):
    """右腳在 ← 與 → 之間來回，每次抬 0.2 小腿長；中間各插一個腳沒動的假步。"""
    fps, shank, period = 60, 100.0, 60
    n = period * 12
    t = np.arange(n) / fps
    x, up = np.zeros(n), np.zeros(n)
    steps = []
    for k in range(12):
        a, land, side = k * period, k * period + 12, 1.0 if k % 2 == 0 else -1.0
        u = np.linspace(0, 1, 12)
        x[a:land] = -side + 2 * side * (3 * u ** 2 - 2 * u ** 3)
        up[a:land] = 0.2 * np.sin(np.pi * u)
        x[land:a + period] = side
        for f, panel in ((land, '→' if side > 0 else '←'), (land + 25, '↑')):
            steps.append(dict(t=t[f], frame=f, foot='R', panel=panel, lit=panel if lit else None, dur=0.1))
    img = np.c_[500 + x * 100, 800 - up * shank]
    v = np.linalg.norm(np.gradient(img, axis=0), axis=1) * fps / shank
    foot, still = {'L': img * 0 + 300, 'R': img}, {'L': v * 0, 'R': v}
    pad = {'L': np.zeros((n, 2)), 'R': np.c_[x, np.zeros(n)]}
    return steps, measure(steps, fps, t, still, foot, foot, pad, {s: np.full(n, shank) for s in 'LR'}, 38)


def test_lift_without_lights():
    for lit in (True, False):
        steps, swings = _measure(lit)
        assert len(swings) >= 10, f'lit={lit}: {len(swings)} swings'
        med = float(np.median([s['lift_cm'] for s in swings]))
        assert abs(med - 0.2 * 38) < 1.0, f'lit={lit}: {med} cm'
        assert all('motion' in s for s in steps)


if __name__ == '__main__':
    test_bpm()
    test_lift_without_lights()
    print('ok')
