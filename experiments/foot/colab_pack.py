"""把下半身裁切擷取（extract_crop.py）搬到 Colab 跑用的打包／取回工具。只用標準函式庫（取回時有 numpy 會多做檢查）。

打包（預設只包還沒做完的計分影片；--all 全包）：
    python -X utf8 experiments/foot/colab_pack.py pack [vid ...] [--all] [--out dist/colab_crop]
  產生：
    colab_crop.ipynb          在 Colab 開啟、執行
    crop_code.zip             extract_crop.py
    crop_data_<vid>.zip       <vid>/pose.npz＋<vid>/source.<副檔名>（原始影片，不壓縮）
取回（Colab 下載的 crop_results.zip → experiments/cache/<vid>/pose_crop*.npz）：
    python -X utf8 experiments/foot/colab_pack.py unpack <crop_results.zip> [--force]

影片是個人資料：打包結果放 dist/（不進 git），上傳到哪裡由使用者決定。
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(errors='replace')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA, CACHE = ROOT / 'data', ROOT / 'experiments' / 'cache'
NAMES = ('crophip', 'cropknee')
MEMBER = re.compile(r'^([^/\\]+)/pose_(%s)\.npz$' % '|'.join(NAMES))


def lit():
    return json.loads((ROOT / 'experiments' / 'videos.local.json').read_text(encoding='utf-8'))['LIT']


def source_path(vid):
    s = Path(json.loads((DATA / vid / 'meta.json').read_text(encoding='utf-8'))['source'])
    return s if s.is_absolute() else ROOT / s


def done(vid):
    return all((CACHE / vid / f'pose_{n}.npz').exists() for n in NAMES)


def mb(p):
    return f'{p.stat().st_size / 1e6:.0f} MB'


def pack(vids, out, include_done):
    out.mkdir(parents=True, exist_ok=True)
    if not vids:
        vids = [v for v in lit() if include_done or not done(v)]
        if not vids:
            print('計分影片都已經有裁切結果，沒有要打包的（要重包加 --all）')
            return
    shutil.copyfile(HERE / 'colab_crop.ipynb', out / 'colab_crop.ipynb')
    with zipfile.ZipFile(out / 'crop_code.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(HERE / 'extract_crop.py', 'extract_crop.py')
    print(f'colab_crop.ipynb、crop_code.zip → {out}')
    total = 0
    for v in vids:
        pose, src = DATA / v / 'pose.npz', source_path(v)
        if not pose.exists() or not src.exists():
            print(f'{v}: 跳過（找不到 {"pose.npz" if not pose.exists() else src}）')
            continue
        dst = out / f'crop_data_{v}.zip'
        if dst.exists() and dst.stat().st_mtime >= max(pose.stat().st_mtime, src.stat().st_mtime):
            print(f'{v}: 已打包 {mb(dst)}')
        else:
            tmp = dst.with_suffix('.tmp')
            with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:   # 影片本來就壓過，不再壓
                z.write(pose, f'{v}/pose.npz')
                z.write(src, f'{v}/source{src.suffix.lower()}')
            tmp.replace(dst)
            print(f'{v}: {mb(dst)}')
        total += dst.stat().st_size
    print(f'合計要上傳 {total / 1e6:.0f} MB（{out}）')


def unpack(zpath, force):
    try:
        import numpy as np
    except ImportError:
        np = None
        print('（沒有 numpy：不檢查幀數）')
    known = {p.name for p in DATA.iterdir() if (p / 'pose.npz').exists()}
    n_ok = 0
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            m = MEMBER.match(name)
            if not m or m.group(1) not in known:   # 只收「已知影片/pose_crop*.npz」，其他一律不解
                if not name.endswith('/'):
                    print(f'略過 {name}')
                continue
            vid, dst = m.group(1), CACHE / m.group(1) / f'pose_{m.group(2)}.npz'
            if dst.exists() and not force:
                print(f'{name}: 本機已有，不覆寫（要覆寫加 --force）')
                continue
            raw = z.read(name)
            if np is not None:
                got = np.load(io.BytesIO(raw), allow_pickle=False)
                want = np.load(DATA / vid / 'pose.npz', allow_pickle=False)
                if got['kpts'].shape != want['kpts'].shape:
                    print(f'{name}: 幀數或點數和本機的 pose.npz 不同 {got["kpts"].shape} vs {want["kpts"].shape} → 不採用')
                    continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            n_ok += 1
            print(f'{name} → {dst.relative_to(ROOT)}')
    print(f'取回 {n_ok} 個檔案')
    for v in lit():
        if not done(v):
            print(f'還沒有裁切結果：{v}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pack')
    p.add_argument('vids', nargs='*')
    p.add_argument('--all', action='store_true', help='已經有結果的影片也包')
    p.add_argument('--out', default=str(ROOT / 'dist' / 'colab_crop'))
    u = sub.add_parser('unpack')
    u.add_argument('zip')
    u.add_argument('--force', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'pack':
        pack(a.vids, Path(a.out), a.all)
    else:
        unpack(Path(a.zip), a.force)


if __name__ == '__main__':
    main()
