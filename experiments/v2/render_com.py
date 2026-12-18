"""994 重心：原版（單鏡頭）vs 雙鏡頭融合的對照影片。

  python experiments/v2/render_com.py <直播合成影片> <舊 analysis.json> <新 analysis.json> <起秒> <秒數> <輸出.mp4>

左：直播畫面的側面＋腳部兩格（腳部格上畫兩版重心的地面落點）。
右上：重心「移動」俯視圖（各自減掉中位數，只看移動，不看絕對位置）。右下：腳部鏡頭方向的移動曲線。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter1d

FF = os.environ.get('FFMPEG', 'ffmpeg')   # ffmpeg 執行檔（環境變數 FFMPEG，預設用 PATH 上的 ffmpeg）
FONT = 'C:/Windows/Fonts/msjh.ttc'
CROP = (16, 472, 528, 1068)        # 直播畫面裡 側面格（上）＋腳部格（下）
FOOT_OFF = (16, 780)               # 腳部格在直播畫面中的左上角（= 腳部影片的原點）
W, H = 1280, 720
OLD, NEW = (255, 110, 60), (60, 220, 120)
PANEL_CM = 28


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def track(A, rng):
    fr = A['frames']; fps = A['fps']
    pad = np.array([[np.nan, np.nan] if p is None else p for p in fr['com_pad']], float)
    pad -= np.nanmedian(pad[rng[0]:rng[1]], 0)
    for c in range(2):
        ok = np.isfinite(pad[:, c])
        pad[:, c] = np.where(ok, uniform_filter1d(np.where(ok, pad[:, c], 0.), max(1, int(0.1 * fps))), np.nan)
    g = np.array([[np.nan, np.nan] if p is None else p for p in fr['com_ground']], float)
    return pad, g


def main(src, old, new, t0, dur, out):
    A, B = load(old), load(new)
    fps = A['fps']
    rng = B['view']['com_fusion']['ranges'][0]
    axis = np.array(B['view']['com_axis'])
    (pa, ga), (pb, gb) = track(A, rng), track(B, rng)
    fa, fb = pa @ axis, pb @ axis
    f0, f1 = int(t0 * fps), int((t0 + dur) * fps)
    font = ImageFont.truetype(FONT, 22); small = ImageFont.truetype(FONT, 16); big = ImageFont.truetype(FONT, 26)

    x0, y0, x1, y1 = CROP
    sc = H / (y1 - y0); lw = int(round((x1 - x0) * sc))
    cx, cy, S = lw + (W - lw) // 2, 235, 290          # 俯視圖中心、1 格 = S 像素
    gx0, gx1, gy0, gy1 = lw + 50, W - 20, 480, 690   # 曲線區
    win_back, win_fwd, ymax = 6.0, 1.0, 0.6

    def gxy(t, v, ti):
        return gx0 + (t - (ti - win_back)) / (win_back + win_fwd) * (gx1 - gx0), (gy0 + gy1) / 2 - v / ymax * (gy1 - gy0) / 2

    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    p = subprocess.Popen([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
                          '-i', '-', '-ss', str(t0), '-t', str(dur), '-i', src, '-map', '0:v', '-map', '1:a?',
                          '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(out)],
                         stdin=subprocess.PIPE)
    for i in range(f0, f1):
        ok, im = cap.read()
        if not ok:
            break
        ti = i / fps
        left = cv2.resize(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), (lw, H))
        img = Image.new('RGB', (W, H), (18, 18, 22)); img.paste(Image.fromarray(left), (0, 0))
        d = ImageDraw.Draw(img)
        # 腳部格上的重心地面落點
        for g, col in ((ga, OLD), (gb, NEW)):
            if np.isfinite(g[i]).all():
                u = (g[i][0] + FOOT_OFF[0] - x0) * sc; v = (g[i][1] + FOOT_OFF[1] - y0) * sc
                d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=col, width=4)
        d.text((10, 8), '側面鏡頭', font=small, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((10, int((FOOT_OFF[1] - y0) * sc) + 8), '腳部鏡頭（圓圈＝重心落點）', font=small, fill=(255, 255, 255),
               stroke_width=2, stroke_fill=(0, 0, 0))

        # 俯視圖：同心圓 2.8 / 7 / 14 cm
        d.text((lw + 20, 12), '重心移動（從上往下看，只看移動量）', font=font, fill=(235, 235, 235))
        for r_ in (0.1, 0.25, 0.5):
            r = r_ * S
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(70, 70, 80), width=1)
            if r_ > 0.1: d.text((cx + r * 0.71 + 3, cy - r * 0.71 - 18), f'{r_ * PANEL_CM:.0f} cm',
                   font=small, fill=(120, 120, 130))
        d.line([cx - 0.6 * S, cy, cx + 0.6 * S, cy], fill=(55, 55, 62)); d.line([cx, cy - 0.6 * S, cx, cy + 0.6 * S], fill=(55, 55, 62))
        for txt, (ux, uy) in (('↑', (0, -1)), ('↓', (0, 1)), ('←', (-1, 0)), ('→', (1, 0))):
            d.text((cx + ux * 0.62 * S - 10, cy + uy * 0.62 * S - 14), txt, font=big, fill=(150, 150, 160))
        for P, col in ((pa, OLD), (pb, NEW)):
            k0 = max(0, i - int(fps))
            pts = [(cx + q[0] * S, cy + q[1] * S) for q in P[k0:i + 1] if np.isfinite(q).all()]
            if len(pts) > 1:
                d.line(pts, fill=tuple(c // 2 for c in col), width=3)
            if np.isfinite(P[i]).all():
                u, v = cx + P[i][0] * S, cy + P[i][1] * S
                d.ellipse([u - 9, v - 9, u + 9, v + 9], fill=col)

        # 圖例
        d.rectangle([lw + 20, 418, lw + 36, 434], fill=OLD); d.text((lw + 44, 413), '原版（只用腳部鏡頭）', font=small, fill=(230, 230, 230))
        d.rectangle([lw + 250, 418, lw + 266, 434], fill=NEW); d.text((lw + 274, 413), '新版（兩台鏡頭，Astra 寫）', font=small, fill=(230, 230, 230))

        # 曲線：腳部鏡頭方向（↗↙）的移動
        d.text((gx0 - 30, gy0 - 30), f'腳部鏡頭方向 {B["view"]["com_axis_names"]["axis"]} 的移動（格；虛線 ±7 cm）',
               font=small, fill=(200, 200, 200))
        d.rectangle([gx0, gy0, gx1, gy1], outline=(60, 60, 68))
        for v in (0.25, -0.25):
            yy = gxy(0, v, ti)[1]
            for xx in range(gx0, gx1, 12):
                d.line([xx, yy, xx + 5, yy], fill=(80, 80, 90))
        d.line([gxy(ti, 0, ti)[0], gy0, gxy(ti, 0, ti)[0], gy1], fill=(200, 200, 60))
        a, b = max(0, int((ti - win_back) * fps)), min(len(fa), int((ti + win_fwd) * fps))
        for F, col in ((fa, OLD), (fb, NEW)):
            pts = [gxy(k / fps, F[k], ti) for k in range(a, b) if np.isfinite(F[k])]
            pts = [(x, min(gy1, max(gy0, y))) for x, y in pts]
            if len(pts) > 1:
                d.line(pts, fill=col, width=2)
        d.text((W - 110, gy1 + 6), f'{ti:6.2f} s', font=small, fill=(200, 200, 200))
        p.stdin.write(np.asarray(img).tobytes())
    p.stdin.close(); p.wait()
    print('->', out)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], a[2], float(a[3]), float(a[4]), a[5])
