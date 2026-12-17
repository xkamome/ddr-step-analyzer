"""v2 改版的前後比較：指定版本的 ddrpose 在 cache 複本上跑 analyze，不動 data/。

  python experiments/v2/harness.py snap <tag> [git-ref]   # 匯出程式（省略 ref＝目前工作目錄）
  python experiments/v2/harness.py run <tag> [vid ...]    # 在 cache/<vid>/v2_<tag>/ 跑 analyze
省略 vid＝videos.local.json 的 LIT ＋ V2_EXTRA。用正式版 venv 執行。
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CACHE, DATA, LIT, ROOT, load_json  # noqa: E402

V2_EXTRA = ['2026-12-10_01_Sulk_ESP14_PFC_footcam', '2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam']
FILES = ('meta.json', 'pose.npz', 'motion.npz', 'vertical.json', 'glow.npz', 'preview.mp4', 'background.jpg')
PROD_PY = Path(__import__('os').environ['LOCALAPPDATA']) / 'ddr-pose' / 'venv' / 'Scripts' / 'python.exe'

RUNNER = r'''
import sys, json
sys.path.insert(0, sys.argv[1])
sys.stdout.reconfigure(errors='replace')
from ddrpose.analyze import analyze
calib = json.loads(sys.argv[3]) if sys.argv[3] != 'null' else None
r = analyze(sys.argv[2], calib)
print(json.dumps({'n_steps': len(r['steps'])}))
'''


def src_dir(tag):
    return CACHE / f'v2src_{tag}'


def snap(tag, ref=None):
    d = src_dir(tag)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    if ref:
        data = subprocess.run(['git', 'archive', ref, 'ddrpose'], cwd=ROOT, capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(data)).extractall(d)
    else:
        shutil.copytree(ROOT / 'ddrpose', d / 'ddrpose', ignore=shutil.ignore_patterns('__pycache__', '*.bak*'))
    print('snap', tag, ref or 'worktree', '->', d)


def vids():
    return list(LIT) + V2_EXTRA


def prep(vid, tag):
    d = CACHE / vid / f'v2_{tag}'
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        src = DATA / vid / f
        # 新版亮燈快取（紅藍分開）在別的 tag 已經算過就直接用，不用再解碼一次影片
        if f == 'glow.npz':
            for sib in sorted((CACHE / vid).glob('v2_*/glow.npz')):
                z = __import__('numpy').load(sib)
                if 'ver' in z and sib.parent != d:
                    src = sib
                    break
        if src.exists() and not (d / f).exists():
            shutil.copy2(src, d / f)
    return d


def user_calib(vid):
    c = load_json(DATA / vid / 'calib.json', None)
    return dict(c) if c else None


def run(tag, vs):
    src = src_dir(tag)
    assert (src / 'ddrpose' / 'analyze.py').exists(), f'先 snap {tag}'
    for vid in vs:
        d = prep(vid, tag)
        (d / 'analysis.json').unlink(missing_ok=True)
        t0 = time.time()
        p = subprocess.run([str(PROD_PY), '-X', 'utf8', '-c', RUNNER, str(src), str(d), json.dumps(user_calib(vid))],
                           capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600)
        ok = p.returncode == 0
        print(vid, tag, 'ok' if ok else 'FAIL', f'{time.time() - t0:.0f}s',
              p.stdout.strip().splitlines()[-1] if ok else p.stderr[-1500:], flush=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(errors='replace')
    cmd, tag, *rest = sys.argv[1:]
    if cmd == 'snap':
        snap(tag, rest[0] if rest else None)
    elif cmd == 'run':
        run(tag, rest or vids())
