"""不需要任何影片的自我檢查（雲端 session、剛 clone 的電腦都能跑，約 10 秒）。

  python tests/selfcheck.py            # 全部
  python tests/selfcheck.py analysis   # 只跑其中一項：i18n / analysis / server

做三件事：
  i18n      web/i18n.js 的 zh／ja／en 文字鍵一致、{變數} 一致
  analysis  用程式產生的假骨架（已知每一步的時間、腳、箭頭）跑完整分析，和答案比對
  server    真的把伺服器開在空的資料夾上，走一次網頁會用到的 API

它只能抓「壞掉」，不能證明「變準」：準確度要用本機的真實影片（experiments/），那些是個人資料，不在 repo 裡。
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(errors='replace')

W, H, FPS = 1280, 960, 30.0
PANELS = {'L': (-1, 0), 'D': (0, 1), 'U': (0, -1), 'R': (1, 0)}   # 踏板座標：x 往右、y 往後


def to_img(p):
    """踏板座標 → 影像座標（鏡頭在玩家正後方，帶一點透視）。"""
    p = np.asarray(p, float)
    s = 1 + 0.12 * p[..., 1]
    return np.stack([W / 2 + 120 * p[..., 0] * s, 760 + 75 * p[..., 1] * s], -1)


def synth(seconds=40, beat=0.5, seed=7):
    """左右腳輪流踩（每拍一步）的假骨架。回傳 t, kpts, scores, valid, 答案 [(秒, 腳, 箭頭)]。"""
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    t = np.arange(n) / FPS
    truth, last = [], {'L': 'L', 'R': 'R'}
    for i in range(int((seconds - 3) / beat)):
        foot = 'LR'[i % 2]
        other = last['R' if foot == 'L' else 'L']
        # 不跨腳（左腳不踩 →、右腳不踩 ←）、不和另一腳同板、每步都換板
        choices = [p for p in 'LDUR' if p not in (other, last[foot], 'R' if foot == 'L' else 'L')]
        last[foot] = str(rng.choice(choices))
        truth.append((1.5 + i * beat, foot, last[foot]))

    pos, lift = {}, {}
    for foot, home in (('L', 'L'), ('R', 'R')):
        xy, up = np.tile(np.array(PANELS[home], float), (n, 1)), np.zeros(n)
        cur = np.array(PANELS[home], float)
        for ts, f, p in truth:
            if f != foot:
                continue
            dst, swing = np.array(PANELS[p], float), 0.22
            u = np.clip((t - (ts - swing)) / swing, 0, 1)
            m = t >= ts - swing
            xy[m] = (cur + (dst - cur) * (u * u * (3 - 2 * u))[:, None])[m]
            up[m] = (28 * np.sin(np.pi * u))[m]
            cur = dst
        pos[foot], lift[foot] = xy, up

    K, S = np.zeros((n, 26, 2)), np.full((n, 26), 0.9)
    mid = to_img((pos['L'] + pos['R']) / 2)
    hip_c = np.stack([W / 2 + 0.6 * (mid[:, 0] - W / 2), np.full(n, 760 - 330.0)], -1)
    for foot, sgn, j in (('L', -1, dict(sh=5, el=7, wr=9, hip=11, knee=13, ank=15, bt=20, st=22, heel=24)),
                         ('R', 1, dict(sh=6, el=8, wr=10, hip=12, knee=14, ank=16, bt=21, st=23, heel=25))):
        up = np.stack([np.zeros(n), -lift[foot]], -1)
        heel, toe = to_img(pos[foot] + [0, 0.35]) + up, to_img(pos[foot] + [0, -0.25]) + up
        K[:, j['heel']], K[:, j['bt']], K[:, j['st']] = heel, toe + [-6 * sgn, 0], toe + [10 * sgn, 2]
        K[:, j['ank']] = heel + [0, -28]
        K[:, j['hip']] = hip_c + [30 * sgn, 0]
        K[:, j['knee']] = (K[:, j['ank']] + K[:, j['hip']]) / 2 + [8 * sgn, 0]
        K[:, j['sh']] = hip_c + [48 * sgn, -190]
        K[:, j['el']] = hip_c + [70 * sgn, -100]
        K[:, j['wr']] = hip_c + [76 * sgn, -20]
    K[:, 19], K[:, 18], K[:, 17], K[:, 0] = hip_c, hip_c + [0, -200], hip_c + [0, -270], hip_c + [0, -235]
    for k, dx in ((1, -8), (2, 8), (3, -18), (4, 18)):
        K[:, k] = hip_c + [dx, -240]
    K += rng.normal(0, 0.8, K.shape)
    return t, K.astype(np.float32), S.astype(np.float32), np.ones(n, bool), truth


def write_video_dir(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    t, K, S, valid, truth = synth()
    np.savez_compressed(d / 'pose.npz', t=t, kpts=K, scores=S, valid=valid)
    (d / 'meta.json').write_text(json.dumps({'source': 'synthetic', 'width': W, 'height': H, 'frames': len(t),
                                             'duration': float(t[-1]), 'quality': 'accurate', 'seconds': 0}), encoding='utf-8')
    pts = {k: [round(float(v), 1) for v in to_img(p)] for k, p in PANELS.items()}
    # 假骨架沒有影片，也就沒有踏板亮燈 → 走「沒燈」的學習模型
    (d / 'calib.json').write_text(json.dumps({'points': pts, 'foot_offset': [0.0, 0.0], 'lights': False}), encoding='utf-8')
    return truth


def check_i18n():
    node = shutil.which('node')
    if not node:
        raise RuntimeError('找不到 node（i18n 檢查需要）')
    js = ("const fs=require('fs');const src=fs.readFileSync(process.argv[1],'utf8').split('// 第一次開啟')[0];"
          "process.stdout.write(JSON.stringify(new Function(src+';return {I18N,VAL};')()));")
    r = subprocess.run([node, '-e', js, str(ROOT / 'web' / 'i18n.js')], capture_output=True, check=True)
    data = json.loads(r.stdout.decode('utf-8'))
    import re
    bad = []
    base = data['I18N']['zh']
    for lang in ('ja', 'en'):
        cur = data['I18N'][lang]
        bad += [f'{lang} 少了 {k}' for k in base if k not in cur] + [f'zh 少了 {k}（{lang} 有）' for k in cur if k not in base]
        for k in base:
            if k in cur and set(re.findall(r'\{(\w+)\}', base[k])) != set(re.findall(r'\{(\w+)\}', cur[k])):
                bad.append(f'{lang} 的 {k} 變數和 zh 不同')
    if bad:
        raise AssertionError('; '.join(bad[:8]) + (f' …共 {len(bad)} 項' if len(bad) > 8 else ''))
    return f'{len(base)} 個文字鍵 × 3 語言'


def compare(steps, truth):
    """每一步找 0.15 秒內、同一塊箭頭板的分析結果（一對一）。"""
    steps = [s for s in steps if s['panel'] in tuple('←↓↑→')]
    name = dict(zip('LDUR', '←↓↑→'))
    used, hit, foot_ok = set(), 0, 0
    for ts, foot, p in truth:
        c = [(abs(s['t'] - ts), i) for i, s in enumerate(steps)
             if i not in used and s['panel'] == name[p] and abs(s['t'] - ts) <= 0.15]
        if c:
            i = min(c)[1]
            used.add(i)
            hit += 1
            foot_ok += steps[i]['foot'] == foot
    return hit / max(1, len(truth)), hit / max(1, len(steps)), foot_ok / max(1, hit), len(steps)


def check_analysis():
    from ddrpose import analyze as A
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / 'synthetic'
        truth = write_video_dir(d)
        r = A.analyze(d)
        saved = json.loads((d / 'analysis.json').read_text(encoding='utf-8'))
    recall, precision, foot, n = compare(r['steps'], truth)
    msg = f'答案 {len(truth)} 步、算出 {n} 步；找回 {recall:.0%}、正確 {precision:.0%}、左右腳 {foot:.0%}'
    if recall < 0.9 or precision < 0.9 or foot < 0.95:
        raise AssertionError(msg)
    if tuple(saved['langs']) != tuple(A.LANGS):
        raise AssertionError(f"analysis.json 的語言是 {saved['langs']}")
    for a in saved['advice']:
        blank = [k for k, v in a.items() if isinstance(v, dict) and set(A.LANGS) & set(v) and not all(v.get(x) for x in A.LANGS)]
        if blank:
            raise AssertionError(f'有建議缺少某個語言：{blank}')
    return msg


def check_server():
    import uvicorn
    import server as srv
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        srv.DATA, srv.UPLOADS, srv.LAYOUTS = data, data / '_uploads', data / '_layouts.json'
        write_video_dir(data / 'synthetic')
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        u = uvicorn.Server(uvicorn.Config(srv.app, host='127.0.0.1', port=port, log_level='error'))
        th = threading.Thread(target=u.run, daemon=True)
        th.start()

        def get(path, want=200):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=60) as r:
                    code, body = r.status, r.read()
            except urllib.error.HTTPError as e:
                code, body = e.code, e.read()
            if code != want:
                raise AssertionError(f'{path} 回 {code}（應該是 {want}）：{body[:200]!r}')
            return body

        try:
            for _ in range(100):
                if u.started:
                    break
                time.sleep(0.1)
            page = get('/').decode('utf-8')
            for f in ('app.js', 'i18n.js', 'style.css'):
                if f not in page:
                    raise AssertionError(f'首頁沒有載入 {f}')
                get(f'/{f}')
            if [v['id'] for v in json.loads(get('/api/videos'))] != ['synthetic']:
                raise AssertionError('/api/videos 沒有列出測試影片')
            n = len(json.loads(get('/api/videos/synthetic/analysis'))['steps'])
            get('/api/videos/no-such-video/analysis', 404)
        finally:
            u.should_exit = True
            th.join(10)
    return f'首頁、清單、分析（{n} 步）、404 都正常'


CHECKS = {'i18n': check_i18n, 'analysis': check_analysis, 'server': check_server}

if __name__ == '__main__':
    names = sys.argv[1:] or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        sys.exit(f'沒有這項檢查：{unknown}（可用：{list(CHECKS)}）')
    failed = 0
    for name in names:
        t0 = time.time()
        try:
            print(f'PASS {name}: {CHECKS[name]()}  ({time.time() - t0:.1f}s)', flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f'FAIL {name}: {type(e).__name__}: {e}  ({time.time() - t0:.1f}s)', flush=True)
    sys.exit(1 if failed else 0)
