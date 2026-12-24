"""DDR 踩點／重心分析 — 本機伺服器（介面：日文／中文／英文）。

啟動：python server.py  →  http://127.0.0.1:8765
  --no-browser   不自動開瀏覽器
  --no-auto-exit 不自動結束（開發用）

瀏覽器分頁每 4 秒回報一次；所有分頁關閉（或 90 秒沒回報）且沒有影片在分析時，10 秒後自動結束。
"""
from __future__ import annotations

import json
import queue
import re
import shutil
import socket
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

import subprocess
import zipfile

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ddrpose import analyze as A
from ddrpose import pose as P
from ddrpose.pair import read_pair

ROOT = Path(__file__).parent
DATA = ROOT / 'data'
UPLOADS = DATA / '_uploads'
DATA.mkdir(exist_ok=True)

PORT = 8765
URL = f'http://127.0.0.1:{PORT}'

app = FastAPI()
jobs: dict[str, dict] = {}
work: queue.Queue[str] = queue.Queue()
lock = threading.Lock()
current = {'vid': None}                  # 正在分析的影片
clients: dict[str, float] = {}           # 瀏覽器分頁 ID → 最後回報時間
seen = {'any': False}


def _job_file(vid):
    return DATA / vid / 'job.json'


def _set(vid, **kw):
    with lock:
        jobs.setdefault(vid, {}).update(kw)
        _job_file(vid).write_text(json.dumps(jobs[vid], ensure_ascii=False), encoding='utf-8')


def _crop(src: str, rect, d: Path) -> Path:
    """從直播合成畫面裁出一格（x, y, w, h：原始畫面像素），存成 data/<vid>/source.mp4。"""
    out = d / 'source.mp4'
    if out.exists():
        return out
    x, y, w, h = (int(round(v)) // 2 * 2 for v in rect)
    tmp = d / 'source.tmp.mp4'
    subprocess.run([P.ffmpeg_exe(), '-v', 'error', '-y', '-i', str(src), '-map', '0:v:0', '-vf', f'crop={w}:{h}:{x}:{y}',
                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough',
                    '-map', '0:a:0?', '-c:a', 'aac', '-b:a', '128k', str(tmp)], check=True)
    tmp.replace(out)
    return out


_alocks: dict[str, threading.RLock] = {}


def _alock(d: Path) -> threading.RLock:
    """同一場（主影片＋側面鏡頭）一次只跑一個分析：同時跑會寫同一個 analysis.json，也可能讀到寫一半的內容。"""
    key = (read_pair(d) or {}).get('main') or d.name
    with lock:
        return _alocks.setdefault(key, threading.RLock())


def _worker():
    while True:
        vid = work.get()
        current['vid'] = vid
        d = DATA / vid
        try:
            job = jobs[vid]
            src = job['source']
            if job.get('crop'):                       # 直播合成畫面：先裁出自己這一格
                _set(vid, status='crop', progress=0)
                src = str(_crop(src, job['crop'], d))
            if not (d / 'preview.mp4').exists():
                _set(vid, status='preview', progress=0)
                P.make_preview(src, d)
            if job.get('pose') == 'colab':            # 骨架交給 Colab：等使用者上傳結果
                _set(vid, status='colab', progress=0, video=src)
                continue
            _set(vid, status='pose', progress=0)
            P.extract(src, d, jobs[vid].get('quality', 'accurate'),
                      progress=lambda i, n, eta: _set(vid, progress=round(i / max(n, 1), 3), eta=round(eta)))
            _set(vid, status='analyze')
            with _alock(d):
                A.analyze(d)
            _set(vid, status='done', progress=1)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            _set(vid, status='error', error=str(e))
        finally:
            current['vid'] = None
            work.task_done()


def _new_id(name: str) -> str:
    base = re.sub(r'[^0-9A-Za-z_-]+', '_', Path(name).stem).strip('_') or 'video'
    vid, i = base, 2
    while (DATA / vid).exists():
        vid, i = f'{base}_{i}', i + 1
    return vid


def _enqueue(source: Path, quality: str, name: str | None = None, **extra) -> str:
    vid = _new_id(name or source.name)
    (DATA / vid).mkdir(parents=True)
    _set(vid, source=str(source), name=name or source.name, quality=quality, status='queued', progress=0, **extra)
    work.put(vid)
    return vid


def _write_pair(main: str, side: str, mode: str):
    (DATA / main / 'pair.json').write_text(json.dumps({'side': side, 'mode': mode}), encoding='utf-8')
    (DATA / side / 'pair.json').write_text(json.dumps({'main': main, 'role': 'side'}), encoding='utf-8')


def _status(d: Path) -> dict:
    job = jobs.get(d.name)
    if job is None and _job_file(d.name).exists():
        job = json.loads(_job_file(d.name).read_text(encoding='utf-8'))
    job = dict(job or {})
    if (d / 'pose.npz').exists() and job.get('status') is None:
        job['status'] = 'done'          # 由命令列跑完的（沒有 job.json）
    elif not job:
        job['status'] = 'processing'   # 由命令列在跑
    if (d / 'meta.json').exists():
        meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
        job.setdefault('name', Path(meta['source']).name)
        job['duration'] = meta.get('duration')
    job['id'] = d.name
    job['manual'] = 'points' in _read_calib(d)
    job['pair'] = read_pair(d)
    return job


OPT_KEYS = ('lights', 'hidden_arms', 'swap_feet', 'bpm')     # calib.json 裡與板位無關的每支影片設定（重設校正時保留）


def _read_calib(d: Path) -> dict:
    f = d / 'calib.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}


def _write_calib(d: Path, cal: dict):
    if cal:
        (d / 'calib.json').write_text(json.dumps(cal), encoding='utf-8')
    else:
        (d / 'calib.json').unlink(missing_ok=True)


def _opts_only(d: Path) -> dict:
    return {k: v for k, v in _read_calib(d).items() if k in OPT_KEYS}


def _msg(ja: str, zh: str, en: str) -> dict:
    """錯誤訊息：介面依目前語言顯示（app.js 的 L()）。"""
    return {'ja': ja, 'zh': zh, 'en': en}


def _stale(d: Path) -> bool:
    """analysis.json 不存在、比骨架舊，或是舊版產生的（缺少某個建議語言）→ 要重新分析。"""
    f = d / 'analysis.json'
    if not f.exists() or f.stat().st_mtime < (d / 'pose.npz').stat().st_mtime:
        return True
    pair = read_pair(d)                 # 第二台鏡頭的分析比主影片新（例：剛點完側面的板位）→ 主影片重算
    if pair and pair.get('side'):
        sf = DATA / pair['side'] / 'analysis.json'
        if sf.exists() and sf.stat().st_mtime > f.stat().st_mtime:
            return True
    with f.open('rb') as fh:
        head = fh.read(64)
    return not head.startswith(('{"langs": ' + json.dumps(list(A.LANGS)) + ', "schema": ' + str(A.SCHEMA) + ',').encode())


# ───────────── API ─────────────

class AddReq(BaseModel):
    path: str
    quality: str = 'accurate'


class CalibReq(BaseModel):
    points: dict[str, list[float]]
    foot_offset: list[float] | None = None     # 手動的腳位置偏移（踏板座標，格）


class OptsReq(BaseModel):
    lights: bool = True                        # 踏板會亮燈
    hidden_arms: list[str] = []                # 不在畫面裡的手：'L' / 'R'
    swap_feet: bool = False                    # 左右腳對調（自動判斷反過來）
    bpm: float | None = None                   # 歌曲 BPM（沒填就從踩點推估）


@app.get('/api/videos')
def list_videos():
    return [_status(d) for d in sorted(DATA.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if d.is_dir() and not d.name.startswith('_')]


@app.post('/api/videos')
def add_video(req: AddReq):
    src = Path(req.path.strip().strip('"'))
    if not src.is_file():
        raise HTTPException(400, _msg(f'ファイルが見つかりません：{src}', f'找不到檔案：{src}', f'File not found: {src}'))
    if req.quality not in P.POSE_MODELS:
        raise HTTPException(400, _msg('quality は accurate か fast', 'quality 必須是 accurate 或 fast', 'quality must be accurate or fast'))
    return {'id': _enqueue(src, req.quality)}


def _save_upload(file: UploadFile) -> Path:
    """存進 data/_uploads。檔名已經有了就加編號：兩支手機都可能拍出 IMG_0001.MOV，不能蓋掉先傳的。"""
    UPLOADS.mkdir(parents=True, exist_ok=True)
    name = Path(Path(file.filename or '').name or 'video.mp4')
    dst, i = UPLOADS / name, 2
    while True:
        try:
            out = dst.open('xb')
            break
        except FileExistsError:
            dst, i = UPLOADS / f'{name.stem}_{i}{name.suffix}', i + 1
    try:
        with out:
            shutil.copyfileobj(file.file, out, length=8 << 20)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return dst


@app.post('/api/upload')
def upload(file: UploadFile = File(...), quality: str = Form('accurate')):
    return {'id': _enqueue(_save_upload(file), quality)}


def _vdir(vid: str) -> Path:
    d = DATA / vid
    if not re.fullmatch(r'[0-9A-Za-z_-]+', vid) or not d.is_dir():
        raise HTTPException(404, _msg('動画が見つかりません', '沒有這支影片', 'Video not found'))
    return d


def _analysis_json(d: Path) -> Response:
    """在 _alock 裡整份讀完再送出，送到一半才不會被下一次分析改寫。"""
    return Response((d / 'analysis.json').read_bytes(), media_type='application/json')


@app.get('/api/videos/{vid}/analysis')
def get_analysis(vid: str):
    d = _vdir(vid)
    if not (d / 'pose.npz').exists():
        raise HTTPException(409, _msg('骨格認識がまだ終わっていません', '姿勢擷取尚未完成', 'Skeleton detection is not finished yet'))
    with _alock(d):
        pair = read_pair(d)
        if pair and pair.get('side'):       # 第二台鏡頭有骨架但還沒分析 → 先分析它，主影片才用得上
            sd = DATA / pair['side']
            if (sd / 'pose.npz').exists() and _stale(sd):
                try:
                    A.analyze(sd)
                    if (jobs.get(sd.name) or {}).get('status') == 'error':
                        _set(sd.name, status='done', progress=1)
                except Exception as e:  # noqa: BLE001  側面失敗不能連主影片都打不開：記在側面的狀態，主影片照單鏡頭顯示
                    traceback.print_exc()
                    _set(sd.name, status='error', error=str(e))
        if _stale(d):
            A.analyze(d)
        return _analysis_json(d)


# ───────────── 兩台鏡頭 ─────────────

SIDE_POSE = ('local', 'colab')
SIDE_QUALITY = 'accurate'   # 側面鏡頭一律用準確模型：快速模型在 994 側面抓不到肩膀（重心退回骨盆估計，無法融合），而且只快約 2 倍
LAYOUTS = DATA / '_layouts.json'


class Rect(BaseModel):
    x: float
    y: float
    w: float
    h: float


class PairReq(BaseModel):
    mode: str                                  # composite：同一個直播合成畫面；separate：兩支分開的影片
    path: str                                  # composite 的畫面，或主影片（腳部）
    side_path: str | None = None               # separate：第二台（側面）
    foot: Rect | None = None                   # composite：腳部格
    side: Rect | None = None                   # composite：側面格
    size: list[int] | None = None              # composite 畫面大小（記住排版）
    quality: str = 'accurate'
    side_pose: str = 'local'                   # 側面骨架：local＝這台電腦、colab＝打包到 Colab 跑


class SideReq(BaseModel):
    path: str
    side: Rect | None = None                   # 從直播合成畫面裁側面格；沒給＝整支就是側面鏡頭
    size: list[int] | None = None
    side_pose: str = 'local'


def _file(p: str) -> Path:
    src = Path(p.strip().strip('"'))
    if not src.is_file():
        raise HTTPException(400, _msg(f'ファイルが見つかりません：{src}', f'找不到檔案：{src}', f'File not found: {src}'))
    return src


def _rect(r: Rect | None, what) -> list[float]:
    if r is None or r.w < 64 or r.h < 64 or r.x < 0 or r.y < 0:
        raise HTTPException(400, _msg(f'{what[0]}の枠を描いてください', f'請框出{what[1]}', f'Please draw the {what[2]} box'))
    return [r.x, r.y, r.w, r.h]


def _save_layout(size, foot, side):
    if not size or len(size) != 2:
        return
    lay = [x for x in (json.loads(LAYOUTS.read_text(encoding='utf-8')) if LAYOUTS.exists() else []) if x.get('size') != size]
    lay.insert(0, {'size': size, 'foot': foot, 'side': side})
    LAYOUTS.write_text(json.dumps(lay[:20]), encoding='utf-8')


def _check_pose_opts(quality, side_pose):
    if quality not in P.POSE_MODELS or side_pose not in SIDE_POSE:
        raise HTTPException(400, _msg('設定が正しくありません', '設定不正確', 'Invalid settings'))


FOOT_W, SIDE_W = ('足元', '腳部格', 'feet'), ('横', '側面格', 'side')


@app.get('/api/layouts')
def get_layout(w: int, h: int):
    lay = json.loads(LAYOUTS.read_text(encoding='utf-8')) if LAYOUTS.exists() else []
    return next((x for x in lay if x.get('size') == [w, h]), None)


@app.get('/api/frame')
def get_frame(path: str, t: float = 10.0):
    """直播合成畫面的一幀（框選兩格用）。"""
    src = _file(path)
    r = subprocess.run([P.ffmpeg_exe(), '-v', 'error', '-ss', str(max(0.0, t)), '-i', str(src), '-frames:v', '1',
                        '-q:v', '3', '-f', 'image2pipe', '-vcodec', 'mjpeg', 'pipe:1'], capture_output=True)
    if r.returncode or not r.stdout:
        r = subprocess.run([P.ffmpeg_exe(), '-v', 'error', '-i', str(src), '-frames:v', '1', '-q:v', '3',
                            '-f', 'image2pipe', '-vcodec', 'mjpeg', 'pipe:1'], capture_output=True)
    if r.returncode or not r.stdout:
        raise HTTPException(400, _msg('動画を読み込めません', '無法讀取影片', 'Cannot read the video'))
    return Response(r.stdout, media_type='image/jpeg')


@app.post('/api/upload_raw')
def upload_raw(file: UploadFile = File(...)):
    """只存檔、不分析（兩台鏡頭：之後再用 /api/pairs 或 /api/videos/{vid}/side 建立）。"""
    return {'path': str(_save_upload(file))}


@app.post('/api/pairs')
def add_pair(req: PairReq):
    _check_pose_opts(req.quality, req.side_pose)
    src = _file(req.path)
    stem = Path(src).stem
    if req.mode == 'composite':
        foot, side = _rect(req.foot, FOOT_W), _rect(req.side, SIDE_W)
        _save_layout(req.size, foot, side)
        main = _enqueue(src, req.quality, f'{stem}_foot', crop=foot)
        sid = _enqueue(src, SIDE_QUALITY, f'{stem}_side', crop=side, pose=req.side_pose)
    elif req.mode == 'separate':
        side_src = _file(req.side_path or '')
        main = _enqueue(src, req.quality)
        sid = _enqueue(side_src, SIDE_QUALITY, f'{Path(side_src).stem}_side', pose=req.side_pose)
    else:
        raise HTTPException(400, _msg('設定が正しくありません', '設定不正確', 'Invalid settings'))
    _write_pair(main, sid, req.mode)
    return {'id': main, 'side': sid}


@app.post('/api/videos/{vid}/side')
def add_side(vid: str, req: SideReq):
    """已分析的影片加上第二台鏡頭（時間用踏板燈對齊）。"""
    d = _vdir(vid)
    old = read_pair(d)
    if old and old.get('role') == 'side':
        raise HTTPException(400, _msg('これは横カメラの動画です', '這支已經是側面鏡頭', 'This video is already a side camera'))
    _check_pose_opts(SIDE_QUALITY, req.side_pose)
    src = _file(req.path)
    extra = {'pose': req.side_pose}
    if req.side is not None:
        extra['crop'] = _rect(req.side, SIDE_W)
        _save_layout(req.size, None, extra['crop'])
    sid = _enqueue(src, SIDE_QUALITY, f'{vid}_side', **extra)
    _write_pair(vid, sid, 'separate')
    return {'id': vid, 'side': sid}


@app.delete('/api/videos/{vid}/side')
def remove_side(vid: str):
    """解除配對（兩支影片都保留，各自變回單台）。"""
    d = _vdir(vid)
    pair = read_pair(d)
    if pair:
        other = pair.get('side') or pair.get('main')
        for x in (d, DATA / other if other else None):
            if x is not None:
                (x / 'pair.json').unlink(missing_ok=True)
        main = d if pair.get('side') else DATA / pair['main']
        if (main / 'pose.npz').exists():
            with _alock(main):
                A.analyze(main)
    return {'ok': True}


# Colab：骨架擷取搬到 Colab（免費 GPU）跑。筆記本＋資料 zip 下載 → Colab 執行 → 上傳結果 zip。
COLAB_NB = ROOT / 'tools' / 'colab_pose.ipynb'


def _colab_job(vid):
    d = _vdir(vid)
    job = jobs.get(vid) or (json.loads(_job_file(vid).read_text(encoding='utf-8')) if _job_file(vid).exists() else {})
    if job.get('pose') != 'colab':
        raise HTTPException(400, _msg('Colab 用の動画ではありません', '這支不是交給 Colab 的影片', 'This video is not set to use Colab'))
    video = job.get('video') or job.get('source')
    if not video or not Path(video).is_file():
        raise HTTPException(409, _msg('準備中です', '還在準備中', 'Still preparing'))
    return d, job, Path(video)


@app.get('/api/videos/{vid}/colab/notebook')
def colab_notebook(vid: str):
    _colab_job(vid)
    return FileResponse(COLAB_NB, filename='colab_pose.ipynb', media_type='application/x-ipynb+json')


@app.get('/api/videos/{vid}/colab/data')
def colab_data(vid: str):
    d, job, video = _colab_job(vid)
    z = d / 'colab_data.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_STORED) as zf:
        zf.write(video, 'video' + video.suffix.lower())
        zf.write(ROOT / 'ddrpose' / 'pose.py', 'pose.py')
        zf.writestr('job.json', json.dumps({'vid': vid, 'quality': job.get('quality', 'accurate'), 'video': 'video' + video.suffix.lower()}))
    return FileResponse(z, filename=f'colab_data_{vid}.zip', media_type='application/zip')


@app.post('/api/videos/{vid}/colab/result')
def colab_result(vid: str, file: UploadFile = File(...)):      # 不能用 async：分析要跑很久，會卡住整個伺服器
    d, job, video = _colab_job(vid)
    try:
        with zipfile.ZipFile(file.file) as zf:
            names = zf.namelist()
            pose_name = next(n for n in names if n.endswith('pose.npz'))
            meta = json.loads(zf.read(next(n for n in names if n.endswith('meta.json'))))
            if meta.get('vid') not in (None, vid):
                raise ValueError('vid')
            tmp = d / 'pose.tmp.npz'
            tmp.write_bytes(zf.read(pose_name))
    except (zipfile.BadZipFile, StopIteration, KeyError, ValueError):
        raise HTTPException(400, _msg('Colab の結果 zip ではありません（別の動画の結果かもしれません）',
                                      '這不是這支影片的 Colab 結果 zip',
                                      'This is not the Colab result zip for this video'))
    import numpy as np
    import cv2
    with np.load(tmp) as z:
        n = len(z['t'])
    cap = cv2.VideoCapture(str(video)); n_local = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    if abs(n - n_local) > 3:
        tmp.unlink(missing_ok=True)
        raise HTTPException(400, _msg(f'フレーム数が合いません（{n} / {n_local}）', f'幀數對不起來（{n} / {n_local}）',
                                      f'Frame counts do not match ({n} / {n_local})'))
    tmp.replace(d / 'pose.npz')
    meta = {**{k: meta[k] for k in ('width', 'height', 'frames', 'duration', 'quality', 'seconds') if k in meta},
            'source': str(video), 'via': 'colab'}
    (d / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    _set(vid, status='analyze')
    try:
        with _alock(d):
            A.analyze(d)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        _set(vid, status='error', error=str(e))
        raise HTTPException(500, _msg(f'解析に失敗しました：{e}', f'分析失敗：{e}', f'The analysis failed: {e}'))
    _set(vid, status='done', progress=1)
    return {'ok': True}


@app.post('/api/videos/{vid}/calibration')
def set_calibration(vid: str, req: CalibReq):
    d = _vdir(vid)
    if set(req.points) != set('LDUR') or any(len(v) != 2 for v in req.points.values()):
        raise HTTPException(400, _msg('L/D/U/R の 4 点が必要です', '需要 L/D/U/R 四個點', 'All 4 points (L/D/U/R) are needed'))
    cal = {**_opts_only(d), 'points': req.points}
    if req.foot_offset and len(req.foot_offset) == 2:
        cal['foot_offset'] = req.foot_offset
    with _alock(d):
        _write_calib(d, cal)
        A.analyze(d)
        return _analysis_json(d)


@app.delete('/api/videos/{vid}/calibration')
def reset_calibration(vid: str):
    d = _vdir(vid)
    with _alock(d):
        _write_calib(d, _opts_only(d))
        A.analyze(d)
        return _analysis_json(d)


@app.post('/api/videos/{vid}/options')
def set_options(vid: str, req: OptsReq):
    d = _vdir(vid)
    cal = {k: v for k, v in _read_calib(d).items() if k not in OPT_KEYS}
    if not req.lights:
        cal['lights'] = False
    arms = sorted({s for s in req.hidden_arms if s in ('L', 'R')})
    if arms:
        cal['hidden_arms'] = arms
    if req.swap_feet:
        cal['swap_feet'] = True
    if req.bpm and 40 <= req.bpm <= 400:
        cal['bpm'] = round(float(req.bpm), 2)
    with _alock(d):
        _write_calib(d, cal)
        A.analyze(d)
        return _analysis_json(d)


@app.post('/api/heartbeat')
def heartbeat(id: str):
    clients[id] = time.time(); seen['any'] = True
    return {'ok': True, 'busy': current['vid'] is not None}


@app.post('/api/bye')
def bye(id: str):
    clients.pop(id, None)
    return {'ok': True}


@app.middleware('http')
async def no_cache_ui(request, call_next):
    # 介面檔（html/js/css）每次都向伺服器確認，更新後重新整理就生效
    resp = await call_next(request)
    if not request.url.path.startswith(('/data/', '/api/')):
        resp.headers['Cache-Control'] = 'no-cache'
    return resp


app.mount('/data', StaticFiles(directory=DATA), name='data')
app.mount('/', StaticFiles(directory=ROOT / 'web', html=True), name='web')


def _watchdog(server):
    """沒有瀏覽器分頁、也沒有影片在分析時自動結束。"""
    started, empty_since = time.time(), None
    while not server.should_exit:
        time.sleep(2)
        now = time.time()
        alive = [c for c, ts in clients.items() if now - ts < 90]
        busy = current['vid'] is not None or not work.empty()
        if alive or busy:
            empty_since = None
            continue
        if not seen['any']:
            if now - started > 600:          # 10 分鐘都沒有開過網頁
                break
            continue
        empty_since = empty_since or now
        if now - empty_since > 10:           # 留 10 秒給「重新整理頁面」
            break
    print('ブラウザが閉じられたので終了します。／瀏覽器已關閉，伺服器結束。／The browser was closed, so the server stops.', flush=True)
    server.should_exit = True


def _already_running():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(('127.0.0.1', PORT)) == 0


def main():
    sys.stdout.reconfigure(errors='replace')   # 主控台是 cp932 等編碼時，無法顯示的字元以 ? 代替
    if _already_running():
        print(f'すでに起動しています／已經在執行／Already running: {URL}', flush=True)
        if '--no-browser' not in sys.argv:
            webbrowser.open(URL)
        return
    # 伺服器重啟時，把沒跑完的工作重新排入
    for d in DATA.iterdir():
        jf = d / 'job.json'
        if d.is_dir() and jf.exists():
            job = json.loads(jf.read_text(encoding='utf-8'))
            jobs[d.name] = job
            if job.get('status') not in ('done', 'error') and not (d / 'pose.npz').exists():
                work.put(d.name)
            elif job.get('status') == 'analyze':         # 分析到一半就關掉了：骨架還在，打開影片時會重新分析
                (d / 'analysis.json').unlink(missing_ok=True)
                _set(d.name, status='done', progress=1)
    threading.Thread(target=_worker, daemon=True).start()
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=PORT, log_level='warning'))
    if '--no-auto-exit' not in sys.argv:
        threading.Thread(target=_watchdog, args=(server,), daemon=True).start()
    if '--no-browser' not in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(URL)).start()
    print(f'DDR ステップ解析／DDR 踩點分析／DDR Step Analyzer: {URL}', flush=True)
    print('このウィンドウは解析サーバーです。ブラウザを閉じると自動で終了します（解析中は完了まで待ちます）。', flush=True)
    print('這個視窗是分析伺服器；關閉瀏覽器後會自動結束（分析中會等完成）。', flush=True)
    print('This window is the analysis server. It closes by itself when you close the browser '
          '(if a video is being analyzed, it waits until that is finished).', flush=True)
    server.run()


if __name__ == '__main__':
    main()
