"""一支影片的成品：骨架疊加影片＋HTML 報告（點重心事件或同腳連踩 → 0.25× 慢動作）。

  python -X utf8 tools/make_report.py <影片 id> [--start 秒 --dur 秒]
輸出 data/<id>/report/overlay.mp4、data/<id>/report/index.html（data/ 是個人資料，不進 git）。
需要 numpy、opencv、Pillow（系統 python 即可；產品 venv 沒有 Pillow）。

疊加影片版面（1280×720）：
  左上  主影片（腳部）＋骨架、踏板格線、重心落點
  右上  第二台鏡頭（有配對時）＋骨架
  右下  俯視踏板：亮燈、雙腳、重心與 1 秒軌跡
  左下  重心移動曲線（前 6 秒～後 2 秒）＋重心事件（紅＝特別大）、同腳連踩（藍）
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
sys.path.insert(0, str(ROOT))
from ddrpose.pose import ffmpeg_exe  # noqa: E402

FONT = 'C:/Windows/Fonts/msjh.ttc'
W, H = 1280, 720
MAIN = (0, 0, 832, 468)          # x, y, w, h
SIDE = (832, 0, 448, 252)
PAD = (832, 252, 448, 468)
CHART = (0, 468, 832, 252)
COL = {'L': (96, 165, 250), 'R': (244, 114, 182), 'C': (220, 220, 220)}   # RGB
COM = (250, 204, 21)
BONES = [(5, 7, 'L'), (7, 9, 'L'), (6, 8, 'R'), (8, 10, 'R'), (5, 6, 'C'), (11, 12, 'C'), (5, 11, 'L'), (6, 12, 'R'),
         (11, 13, 'L'), (13, 15, 'L'), (12, 14, 'R'), (14, 16, 'R'),
         (15, 24, 'L'), (15, 20, 'L'), (20, 22, 'L'), (24, 20, 'L'), (16, 25, 'R'), (16, 21, 'R'), (21, 23, 'R'), (25, 21, 'R')]
ARROW_POS = {'←': (-1, 0), '↓': (0, 1), '↑': (0, -1), '→': (1, 0)}
ARROW_SYM = {'L': '←', 'D': '↓', 'U': '↑', 'R': '→'}
LIGHT_COL = {'←': (96, 165, 250), '→': (96, 165, 250), '↑': (248, 113, 113), '↓': (248, 113, 113)}


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def src_of(d):
    m = load(d / 'meta.json')
    s = Path(m['source'])
    s = s if s.is_absolute() else ROOT / s
    return s if s.exists() else d / 'preview.mp4'


def bgr(c):
    return (c[2], c[1], c[0])


class Tile:
    """把影片的一幀縮放放進版面的一格（保持比例），回傳座標換算。"""

    def __init__(self, box, w, h):
        x, y, bw, bh = box
        self.k = min(bw / w, bh / h)
        self.ox = x + (bw - w * self.k) / 2
        self.oy = y + (bh - h * self.k) / 2
        self.size = (int(round(w * self.k)), int(round(h * self.k)))

    def pt(self, p):
        return int(round(self.ox + p[0] * self.k)), int(round(self.oy + p[1] * self.k))

    def paste(self, canvas, frame):
        im = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA if self.k < 1 else cv2.INTER_LINEAR)
        x, y = int(round(self.ox)), int(round(self.oy))
        canvas[y:y + im.shape[0], x:x + im.shape[1]] = im


def draw_skel(c, tile, K, S, thick=2):
    for a, b, s in BONES:
        if K[a][0] < 0 or K[b][0] < 0 or S[a] < 0.3 or S[b] < 0.3:
            continue
        cv2.line(c, tile.pt(K[a]), tile.pt(K[b]), bgr(COL[s]), thick, cv2.LINE_AA)
    for j in range(26):
        if K[j][0] >= 0 and S[j] >= 0.3:
            cv2.circle(c, tile.pt(K[j]), 2, (255, 255, 255), -1, cv2.LINE_AA)


def arrows(v):
    """踏板座標（x 往 →、y 往 ↓）的方向 → 箭頭字，例如 (0.76, -0.66) → '→↑'。"""
    h = '→' if v[0] > 0.38 else ('←' if v[0] < -0.38 else '')
    w = '↓' if v[1] > 0.38 else ('↑' if v[1] < -0.38 else '')
    return h + w or '?'


def ap3(m, p):
    w = m[2, 0] * p[0] + m[2, 1] * p[1] + m[2, 2]
    return ((m[0, 0] * p[0] + m[0, 1] * p[1] + m[0, 2]) / w, (m[1, 0] * p[0] + m[1, 1] * p[1] + m[1, 2]) / w)


def homog(src, dst):
    """四組點對應的單應矩陣（src → dst）。"""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    h = np.linalg.svd(np.asarray(A, float))[2][-1]
    return (h / h[-1]).reshape(3, 3)


def smooth(x, n):
    ok = np.isfinite(x)
    k = np.ones(n) / n
    num = np.convolve(np.where(ok, x, 0), k, 'same'); den = np.convolve(ok.astype(float), k, 'same')
    return np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)


def render(vid, out, t0=None, dur=None):
    d = DATA / vid
    A = load(d / 'analysis.json')
    F, fps = A['frames'], A['fps']
    n = len(F['t'])
    pair = load(d / 'pair.json') if (d / 'pair.json').exists() else None
    side_id = pair.get('side') if pair else None
    SA = load(DATA / side_id / 'analysis.json') if side_id and (DATA / side_id / 'analysis.json').exists() else None
    off = (A['view'].get('pair') or {}).get('offset_s') or 0.0

    cap = cv2.VideoCapture(str(src_of(d)))
    mw, mh = int(cap.get(3)), int(cap.get(4))
    sc_main = A['meta']['width'] / mw if A.get('meta') and A['meta'].get('width') else 1.0
    tm = Tile(MAIN, mw, mh)
    scap, ts_side, st_tile = None, None, None
    if SA is not None:
        scap = cv2.VideoCapture(str(src_of(DATA / side_id)))
        sw, sh = int(scap.get(3)), int(scap.get(4))
        st_tile = Tile(SIDE, sw, sh)
        ts_side = np.asarray(SA['frames']['t'], float)
        sc_side = SA['meta']['width'] / sw if SA.get('meta') and SA['meta'].get('width') else 1.0

    # 重心移動曲線：沿兩個方向（有雙鏡頭時）或可觀測軸，各自減中位數
    pad = np.array([[np.nan, np.nan] if p is None else p for p in F['com_pad']], float)
    axes = []
    if A['view'].get('com_axis'):
        axes.append((np.asarray(A['view']['com_axis'], float), (250, 204, 21)))
    fus = A['view'].get('com_fusion')
    if fus:
        axes.append((np.asarray(fus['side_axis'], float), (52, 211, 153)))
    curves = []
    for ax, col in axes:
        v = smooth(pad @ ax, max(1, int(0.1 * fps)))
        curves.append((v - np.nanmedian(v), f'往上＝重心往 {arrows(ax)}、往下＝往 {arrows(-ax)}', col))

    ev, runs = A.get('events') or [], A.get('same_foot') or []
    grid = A['calibration'].get('grid') or []          # 參考幀座標；每幀用 M 的反矩陣換回畫面座標（鏡頭晃動補正，和網頁一致）
    Ms = np.asarray(F['M'], float).reshape(-1, 3, 3)
    cpts = A['calibration'].get('points') or {}
    Hp = homog([ARROW_POS[ARROW_SYM[k]] for k in 'LDUR'], [cpts[k] for k in 'LDUR']) if all(k in cpts for k in 'LDUR') else None
    font = ImageFont.truetype(FONT, 18); small = ImageFont.truetype(FONT, 14); big = ImageFont.truetype(FONT, 30)

    f0 = 0 if t0 is None else int(t0 * fps)
    f1 = n if dur is None else min(n, f0 + int(dur * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    src_main = src_of(d)
    cmd = [ffmpeg_exe(), '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
           '-ss', str(f0 / fps), '-t', str((f1 - f0) / fps), '-i', str(src_main), '-map', '0:v', '-map', '1:a?',
           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest',
           '-movflags', '+faststart', str(out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    side_next = -1
    side_frame = None
    trail = int(fps)
    for i in range(f0, f1):
        ok, fr = cap.read()
        if not ok:
            break
        c = np.full((H, W, 3), (26, 22, 18), np.uint8)
        tm.paste(c, fr)
        # 踏板格線、骨架、重心落點
        Mi = np.linalg.inv(Ms[i])
        ref = lambda p: tm.pt(tuple(v / sc_main for v in ap3(Mi, p)))  # noqa: E731
        for line in grid:
            pts = [ref(p) for p in line]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(c, a, b, (200, 200, 200), 1, cv2.LINE_AA)
        lights_i = F.get('lights') or {}
        if Hp is not None:                        # 亮燈中的箭頭板：框在畫面上，可以直接對照格線有沒有對準
            for sym, (ax, ay) in ARROW_POS.items():
                if (lights_i.get(sym) or [0] * n)[i] > 0.4:
                    q = np.array([ref(ap3(Hp, (ax + dx, ay + dy))) for dx, dy in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))], np.int32)
                    cv2.polylines(c, [q], True, bgr(LIGHT_COL[sym]), 2, cv2.LINE_AA)
        K = (np.asarray(F['kpts'][i], float) / sc_main).tolist()
        draw_skel(c, tm, K, F['score'][i], 3)
        g = F['com_ground'][i]
        if g is not None:
            p = tm.pt((g[0] / sc_main, g[1] / sc_main))
            cv2.circle(c, p, 9, bgr(COM), 2, cv2.LINE_AA)
            cv2.drawMarker(c, p, bgr(COM), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        # 第二台鏡頭：照時間差取最近的一幀
        if scap is not None:
            ts = F['t'][i] - off
            j = int(np.clip(np.searchsorted(ts_side, ts), 0, len(ts_side) - 1))
            if j > 0 and abs(ts_side[j - 1] - ts) < abs(ts_side[j] - ts):
                j -= 1
            if 0 <= ts <= ts_side[-1] + 0.05:
                if j != side_next - 1:
                    if j != side_next:
                        scap.set(cv2.CAP_PROP_POS_FRAMES, j)
                    ok2, side_frame = scap.read()
                    side_next = j + 1
                if side_frame is not None:
                    st_tile.paste(c, side_frame)
                    SK = (np.asarray(SA['frames']['kpts'][j], float) / sc_side).tolist()
                    draw_skel(c, st_tile, SK, SA['frames']['score'][j], 2)
        # 俯視踏板
        px, py, pw, ph = PAD
        cx, cy, u = px + pw // 2, py + 40 + (ph - 80) // 2, (min(pw, ph - 80) - 30) / 3
        P = lambda q: (int(round(cx + q[0] * u)), int(round(cy + q[1] * u)))  # noqa: E731
        lights = F.get('lights') or {}
        for gx in range(-1, 2):
            for gy in range(-1, 2):
                a = P((gx - 0.5, gy - 0.5)); b = P((gx + 0.5, gy + 0.5))
                sym = next((k for k, v in ARROW_POS.items() if v == (gx, gy)), None)
                lit = sym and lights.get(sym) and (lights[sym][i] or 0) > 0.5
                fill = tuple(int(x * 0.55) for x in bgr(LIGHT_COL[sym])) if lit else ((52, 44, 38) if sym else (40, 34, 30))
                cv2.rectangle(c, (a[0] + 2, a[1] + 2), (b[0] - 2, b[1] - 2), fill, -1)
        for k in ('L', 'R'):
            q = F['foot_pad'][k][i]
            if q is not None and np.isfinite(q).all():
                planted = F['planted'][k][i]
                cv2.circle(c, P(q), 11, bgr(COL[k]), -1 if planted else 3, cv2.LINE_AA)
        tr = [P(q) for q in pad[max(0, i - trail):i + 1] if np.isfinite(q).all()]
        for a, b in zip(tr[:-1], tr[1:]):
            cv2.line(c, a, b, tuple(int(x * 0.7) for x in bgr(COM)), 2, cv2.LINE_AA)
        if np.isfinite(pad[i]).all():
            cv2.circle(c, P(pad[i]), 8, bgr(COM), -1, cv2.LINE_AA)
        # 曲線
        x0, y0, cw, chh = CHART
        gx0, gx1, gy0, gy1 = x0 + 60, x0 + cw - 16, y0 + 56, y0 + chh - 26
        ti = F['t'][i]
        X = lambda tt: gx0 + (tt - (ti - 6)) / 8 * (gx1 - gx0)  # noqa: E731
        Y = lambda v: (gy0 + gy1) / 2 - v / 0.3 * (gy1 - gy0) / 2  # noqa: E731
        cv2.rectangle(c, (gx0, gy0), (gx1, gy1), (70, 60, 52), 1)
        for e in ev:
            if e['t1'] < ti - 6 or e['t0'] > ti + 2:
                continue
            a, b = int(max(gx0, X(e['t0']))), int(min(gx1, X(e['t1'])))
            cv2.rectangle(c, (a, gy0 + 1), (max(a + 2, b), gy1 - 1), (60, 40, 170) if e.get('alert') else (90, 60, 110), -1)
        for r in runs:
            if r['t1'] < ti - 6 or r['t0'] > ti + 2:
                continue
            a, b = int(max(gx0, X(r['t0'] - 0.03))), int(min(gx1, X(r['t1'] + 0.03)))
            cv2.rectangle(c, (a, gy1 - 10), (max(a + 3, b), gy1 - 1), (250, 165, 96), -1)
        for v in (-0.25, 0.25):
            cv2.line(c, (gx0, int(Y(v))), (gx1, int(Y(v))), (60, 52, 46), 1)
        a, b = max(0, int((ti - 6) * fps)), min(n, int((ti + 2) * fps))
        for v, _, col in curves:
            pts = np.array([(X(F['t'][k]), np.clip(Y(v[k]), gy0, gy1)) for k in range(a, b) if np.isfinite(v[k])], np.int32)
            if len(pts) > 1:
                cv2.polylines(c, [pts], False, bgr(col), 2, cv2.LINE_AA)
        cv2.line(c, (int(X(ti)), gy0), (int(X(ti)), gy1), (255, 255, 255), 1)

        # 文字（PIL：中文）
        im = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(im)
        m, s_ = divmod(ti, 60)
        dr.text((x0 + 12, y0 + 8), f'{int(m)}:{s_:05.2f}', font=big, fill=(255, 255, 255))
        lab = []
        for k, e in enumerate(ev):
            if e['t0'] - 0.1 <= ti <= e['t1'] + 0.3:
                lab.append(((248, 113, 113) if e.get('alert') else (244, 114, 182),
                            f'重心事件 #{k + 1}  {e["dev_cm"]} cm' + ('  ⚠ 特別大' if e.get('alert') else '')))
        for k, r in enumerate(runs):
            if r['t0'] - 0.1 <= ti <= r['t1'] + 0.3:
                ft = '左' if r['foot'] == 'L' else '右'
                lab.append(((96, 165, 250), f'同腳連踩 #{k + 1}  {ft}腳 ×{r["n"]}  {"".join(p or "?" for p in r["panels"])}'))
        xx = x0 + 150
        for col, txt in lab[:1]:
            dr.text((xx, y0 + 14), txt, font=font, fill=col); xx += dr.textlength(txt, font=font) + 28
        lx = gx0
        for _, name, col in curves:
            dr.line((lx, gy1 + 13, lx + 18, gy1 + 13), fill=col, width=3)
            dr.text((lx + 24, gy1 + 4), name, font=small, fill=col); lx += 24 + dr.textlength(name, font=small) + 22
        note = '細線 ±7 cm・紅底＝重心事件・藍條＝同腳連踩'
        dr.text((gx1 - dr.textlength(note, font=small), gy0 - 20), note, font=small, fill=(150, 150, 160))
        dr.text((px + 14, py + 10), '俯視踏板（↑ 在上）', font=font, fill=(230, 230, 230))
        lx = px + 14
        for col, txt in ((COL['L'], '左腳'), (COL['R'], '右腳'), (COM, '重心')):
            dr.ellipse((lx, py + ph - 25, lx + 11, py + ph - 14), fill=col)
            dr.text((lx + 15, py + ph - 30), txt, font=small, fill=(200, 200, 210)); lx += 15 + dr.textlength(txt, font=small) + 14
        dr.text((lx, py + ph - 30), '實心＝著地・亮色格＝踏板亮燈', font=small, fill=(150, 150, 160))
        dr.text((MAIN[0] + 10, MAIN[1] + 8), '腳部鏡頭', font=small, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        if scap is not None:
            dr.text((SIDE[0] + 10, SIDE[1] + 8), '側面鏡頭', font=small, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        ff.stdin.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR).tobytes())
        if (i - f0) % 600 == 0:
            print(f'{i - f0}/{f1 - f0}', flush=True)
    ff.stdin.close(); ff.wait()
    cap.release()
    if scap is not None:
        scap.release()
    return A, SA, f0 / fps


# ───────── HTML 報告 ─────────

def esc(x):
    return html.escape(str(x))


def report_html(vid, A, SA, t_start):
    M, T = A['metrics'], A.get('tempo') or {}
    ev, runs = A.get('events') or [], A.get('same_foot') or []
    P = A['view'].get('pair') or {}
    fused = A['view'].get('com_fusion')
    parts = {}
    for s in A['steps']:
        if s.get('lit') and s.get('part'):
            parts[s['part']] = parts.get(s['part'], 0) + 1
    tot = sum(parts.values()) or 1
    ranked = [f'{k} {v * 100 / tot:.0f}%' for k, v in sorted(parts.items(), key=lambda kv: -kv[1])]
    part_txt, part_rest = '・'.join(ranked[:2]), '・'.join(ranked[2:])
    nj = sum(r['kind'] == 'jack' for r in runs); ns = len(runs) - nj; nsus = sum(r['suspect'] for r in runs)
    alerts = sum(bool(e.get('alert')) for e in ev)
    title = vid.replace('_footcam', '').replace('_', ' ')
    cards = [
        ('步數', f'{M["steps"]}', f'{M.get("steps_per_s", "-")} 步／秒'),
        ('踩到板的部位', part_txt or '-', (part_rest + '。' if part_rest else '') + '只算有亮燈確認的步'),
        ('重心晃動', f'{M.get("com_sway_cm", "-")} cm', '雙鏡頭（側面看上半身）' if fused else '只用一台鏡頭'),
        ('重心事件', f'{len(ev)} 段', f'特別大 {alerts} 段'),
        ('同腳連踩', f'{len(runs)} 處', f'同一板 {nj}・換板 {ns}・可能重複計算 {nsus}'),
        ('BPM', f'{T.get("bpm", "-")}', '你填的' if T.get('source') == 'user' else '從踩點推估，可能差一倍'),
    ]
    adv_level = {'bad': '需改善', 'warn': '注意', 'good': '良好', 'info': '資訊'}
    adv = ''.join(f'<div class="adv {a["level"]}"><div class="h"><span class="lv">{adv_level.get(a["level"], a["level"])}</span>'
                  f'<b>{esc(a["title"]["zh"])}</b><span class="area">{esc(a["area"])}</span></div>'
                  f'<p>{esc(a["evidence"]["zh"])}</p><p class="fx">怎麼改：{esc(a["fix"]["zh"])}</p></div>' for a in A['advice'])
    data = dict(t_start=t_start,
                events=[dict(t=e['t'], t0=e['t0'], t1=e['t1'], cm=e['dev_cm'], alert=bool(e.get('alert')),
                             dir=(A['view']['com_axis_names'] or {}).get('pos' if e['dir'] == 'pos' else 'neg', ''),
                             causes=e['causes'], seq=[(s['foot'], s.get('panel') or '') for s in e['seq']]) for e in ev],
                runs=[dict(t=r['t0'], t0=r['t0'], t1=r['t1'], foot=r['foot'], n=r['n'], kind=r['kind'], suspect=r['suspect'],
                           panels=r['panels'], gaps=r['gap_ms']) for r in runs])
    pair_txt = ''
    if P.get('status') == 'fused':
        pair_txt = (f'兩台鏡頭（腳部＋側面）一起分析：時間差 {P.get("offset_s", 0)} 秒，踏板燈吻合 {round((P.get("light_match") or 0) * 100)}%'
                    f'（時間故意錯開時只有 {round((P.get("light_chance") or 0) * 100)}%）。')
    causes = {'crossover': '交叉步', 'jump': '跳', 'same_foot': '同一腳連踩', 'wide': '大跨距', 'bar_release': '手離開扶桿', 'fast': '比平常密集'}
    return f'''<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} — 踩點分析報告</title>
<style>
:root {{ --bg:#0f1218; --panel:#171b24; --line:#2a3140; --text:#e6e8ee; --muted:#8b93a7; --yel:#facc15; --pink:#f472b6; --blue:#60a5fa; --red:#f87171; --green:#34d399; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:15px/1.6 "Noto Sans TC","Microsoft JhengHei",sans-serif; }}
header {{ padding:22px 28px 6px; }}
h1 {{ margin:0; font-size:24px; letter-spacing:.02em; }}
h1 small {{ color:var(--muted); font-weight:normal; font-size:14px; margin-left:10px; }}
.sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
main {{ display:grid; grid-template-columns:minmax(0,1fr) 380px; gap:18px; padding:14px 28px 40px; }}
@media (max-width:1100px) {{ main {{ grid-template-columns:1fr; }} }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin-bottom:14px; }}
.k {{ color:var(--muted); font-size:12px; }} .v {{ font-size:20px; font-weight:bold; }} .n {{ color:var(--muted); font-size:12px; }}
video {{ width:100%; border-radius:8px; background:#000; display:block; }}
.ctl {{ display:flex; gap:8px; align-items:center; margin-top:8px; flex-wrap:wrap; }}
button {{ background:#222836; color:var(--text); border:1px solid var(--line); border-radius:6px; padding:4px 12px; cursor:pointer; font:inherit; font-size:13px; }}
button.on {{ background:#334155; border-color:var(--blue); }}
#now {{ color:var(--yel); font-size:13px; margin-left:auto; }}
.tabs {{ display:flex; gap:6px; margin-bottom:8px; }}
.list {{ max-height:62vh; overflow:auto; display:flex; flex-direction:column; gap:6px; }}
.row {{ border:1px solid var(--line); border-left:3px solid var(--pink); border-radius:0 6px 6px 0; padding:6px 10px; cursor:pointer; font-size:13px; }}
.row.run {{ border-left-color:var(--blue); }} .row:hover {{ background:#1e2430; }} .row.sel {{ background:#262033; }}
.chip {{ display:inline-block; font-size:11px; padding:0 6px; border-radius:4px; background:#2b2f3d; color:#cbd5e1; margin:2px 4px 0 0; }}
.alert {{ background:#dc2626; color:#fff; font-weight:bold; }}
.sq {{ display:inline-block; font-size:12px; padding:0 4px; margin:2px 2px 0 0; border-radius:3px; }}
.sq.L {{ background:#1e3a5f; color:#bfdbfe; }} .sq.R {{ background:#5b2145; color:#fbcfe8; }}
.dim {{ color:var(--muted); }}
section {{ margin-top:16px; }} h2 {{ font-size:17px; margin:0 0 8px; }}
.adv {{ border-left:3px solid var(--muted); padding:6px 12px; margin:8px 0; background:#141821; border-radius:0 6px 6px 0; }}
.adv.bad {{ border-color:var(--red); }} .adv.warn {{ border-color:var(--yel); }} .adv.good {{ border-color:var(--green); }}
.adv .h {{ display:flex; gap:10px; align-items:baseline; }} .adv .lv {{ font-size:12px; color:var(--muted); }} .adv .area {{ margin-left:auto; color:var(--muted); font-size:12px; }}
.adv p {{ margin:4px 0; font-size:14px; }} .adv .fx {{ color:#cbd5e1; }}
.trust li {{ margin:4px 0; }}
</style></head><body>
<header><h1>{esc(title)}<small>踩點分析報告</small></h1>
<div class="sub">{esc(pair_txt)} 影片：骨架（藍＝左腳、粉＝右腳）、重心（黃），右下是俯視踏板。點右邊的重心事件或同腳連踩，會從前 0.6 秒開始用 0.25 倍慢動作播放。</div></header>
<main>
<div>
  <div class="cards">{''.join(f'<div class="card"><div class="k">{esc(a)}</div><div class="v">{esc(b)}</div><div class="n">{esc(c)}</div></div>' for a, b, c in cards)}</div>
  <div class="card"><video id="v" src="overlay.mp4" controls preload="auto"></video>
    <div class="ctl">速度 <button data-r="0.25">0.25×</button><button data-r="0.5">0.5×</button><button data-r="1" class="on">1×</button>
      <button id="back">⏪ 1 秒</button><span id="now"></span></div></div>
  <section class="card"><h2>修正建議</h2>{adv}</section>
  <section class="card trust"><h2>這份報告可以信到什麼程度</h2><ul>
    <li><b>哪隻腳、踩哪個箭頭</b>：有踏板亮燈確認的步最可靠；骨架和亮燈一致的比例 {M.get("lit_agree_pct", "-")}%。</li>
    <li><b>踩到板的部位（腳尖／腳跟）</b>：在 994 驗證時，和你親手標的 23 步比，一致 17 步。落地後腳跟有沒有放下，照你的決定以 AI 為準，所以不另外標「踮腳」。</li>
    <li><b>重心「移動多少、往哪移」</b>：{"用兩台鏡頭算。在 994 驗證時，和 Astra 看畫面的判斷比，14 個沒拿來調整的時間點平均差約 1.7 cm（只用腳部鏡頭時約 4 cm）。這 14 題的總分在調整過程中給 Astra 看過一次，所以不算完全沒偷看。只支援雙手扶桿的玩法。" if fused else "只用一台鏡頭，可信度較低。"}</li>
    <li><b>重心「停在哪個位置」</b>：沒有驗證過，所以報告不給這類建議（例如偏左後、在腳後方）。</li>
    <li><b>同腳連踩</b>：BPM {"是你填的" if T.get("source") == "user" else "是從踩點推估的，可能差一倍"}；標「可能重複計算」的是間隔極短，可能是同一步被算成兩步，請看慢動作確認。</li>
  </ul></section>
</div>
<div class="card" style="align-self:start;position:sticky;top:10px">
  <div class="tabs"><button id="tE" class="on">重心事件 {len(ev)}</button><button id="tR">同腳連踩 {len(runs)}</button></div>
  <div id="list" class="list"></div>
</div>
</main>
<script>
const D = {json.dumps(data, ensure_ascii=False)};
const CAUSE = {json.dumps(causes, ensure_ascii=False)};
const v = document.getElementById('v'), list = document.getElementById('list');
let tab = 'E', sel = null;
const fmt = t => {{ const m = Math.floor(t / 60), s = t - m * 60; return m + ':' + s.toFixed(2).padStart(5, '0'); }};
const sq = (f, p) => `<span class="sq ${{f}}">${{f === 'L' ? '左' : '右'}}${{p}}</span>`;
function render() {{
  const rows = tab === 'E' ? D.events.map((e, k) => `<div class="row${{sel === 'E' + k ? ' sel' : ''}}" data-k="${{k}}">
      ${{e.alert ? '<span class="chip alert">⚠ 特別大</span>' : ''}}<b>#${{k + 1}}</b> ${{fmt(e.t)}}　往${{e.dir}} <b>${{e.cm}} cm</b>
      <div>${{e.causes.map(c => `<span class="chip">${{CAUSE[c] || c}}</span>`).join('') || '<span class="chip">無明顯原因</span>'}}</div>
      <div>${{e.seq.map(([f, p]) => sq(f, p)).join('')}}</div></div>`)
    : D.runs.map((r, k) => `<div class="row run${{sel === 'R' + k ? ' sel' : ''}}" data-k="${{k}}">
      <b>#${{k + 1}}</b> ${{fmt(r.t)}}　${{r.foot === 'L' ? '左' : '右'}}腳 ×${{r.n}}
      <span class="chip">${{r.kind === 'jack' ? '同一板連踩' : '換板單腳連踩'}}</span>${{r.suspect ? '<span class="chip">可能重複計算</span>' : ''}}
      <div>${{r.panels.map(p => sq(r.foot, p || '?')).join('')}} <span class="dim">${{r.gaps.join(' / ')}} ms</span></div></div>`);
  list.innerHTML = rows.join('') || '<p class="dim">沒有資料</p>';
  list.querySelectorAll('.row').forEach(el => el.onclick = () => play(+el.dataset.k));
}}
let stopAt = null;
function setRate(r) {{ v.playbackRate = r; document.querySelectorAll('[data-r]').forEach(b => b.classList.toggle('on', +b.dataset.r === r)); }}
function play(k) {{
  const it = (tab === 'E' ? D.events : D.runs)[k]; sel = tab + k; render();
  v.currentTime = Math.max(0, it.t0 - 0.6 - D.t_start); stopAt = it.t1 + 0.6 - D.t_start; setRate(0.25); v.play();
}}
v.addEventListener('timeupdate', () => {{
  if (stopAt != null && v.currentTime >= stopAt) {{ v.pause(); stopAt = null; }}
  document.getElementById('now').textContent = fmt(v.currentTime + D.t_start);
}});
document.querySelectorAll('[data-r]').forEach(b => b.onclick = () => setRate(+b.dataset.r));
document.getElementById('back').onclick = () => {{ v.currentTime = Math.max(0, v.currentTime - 1); }};
document.getElementById('tE').onclick = () => {{ tab = 'E'; document.getElementById('tE').classList.add('on'); document.getElementById('tR').classList.remove('on'); render(); }};
document.getElementById('tR').onclick = () => {{ tab = 'R'; document.getElementById('tR').classList.add('on'); document.getElementById('tE').classList.remove('on'); render(); }};
render();
</script></body></html>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vid')
    ap.add_argument('--start', type=float)
    ap.add_argument('--dur', type=float)
    ap.add_argument('--html-only', action='store_true', help='只重寫 index.html（影片要是完整版，從 0 秒開始）')
    ap.add_argument('--out', help='影片輸出到別的檔名（分段產生再接起來時用；不寫 index.html）')
    a = ap.parse_args()
    out = DATA / a.vid / 'report'
    out.mkdir(exist_ok=True)
    if a.out:
        render(a.vid, Path(a.out), a.start, a.dur)
        return
    if a.html_only:
        A, SA, t_start = load(DATA / a.vid / 'analysis.json'), None, 0.0
    else:
        A, SA, t_start = render(a.vid, out / 'overlay.mp4', a.start, a.dur)
    (out / 'index.html').write_text(report_html(a.vid, A, SA, t_start), encoding='utf-8')
    print('->', out / 'index.html')


if __name__ == '__main__':
    main()
