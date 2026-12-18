"""標註網頁的本機伺服器（只綁 127.0.0.1）。
  /            → 標註網頁
  /data/...    → step/data（影片）
  /tasks/...   → 題目
  POST /save/<vid>  → 存到 experiments/v2/label/labels/<vid>.json

  python experiments/v2/label/serve.py [port]
"""
from __future__ import annotations

import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LABELS = HERE / 'labels'


class H(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        p = path.split('?', 1)[0]
        if p.startswith('/data/'):
            return str(ROOT / 'data' / p[len('/data/'):])
        if p.startswith('/tasks/'):
            return str(HERE / 'tasks' / p[len('/tasks/'):])
        if p.startswith('/labels/'):
            return str(LABELS / p[len('/labels/'):])
        if p in ('/', '/index.html'):
            return str(HERE / 'index.html')
        return str(HERE / '__none__')

    def send_head(self):
        # 影片要能跳轉：瀏覽器用 Range 請求一段一段讀（SimpleHTTPRequestHandler 不支援）
        rng = self.headers.get('Range')
        path = Path(self.translate_path(self.path))
        if not rng or not path.is_file() or not rng.startswith('bytes='):
            return super().send_head()
        size = path.stat().st_size
        a, _, b = rng[6:].split(',')[0].partition('-')
        start = int(a) if a else max(0, size - int(b))
        end = min(int(b), size - 1) if (a and b) else size - 1
        if start >= size:
            self.send_error(416); return None
        f = open(path, 'rb'); f.seek(start)
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(str(path)))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length', str(end - start + 1))
        self.end_headers()
        self._remain = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        n = getattr(self, '_remain', None)
        if n is None:
            return super().copyfile(source, outputfile)
        while n > 0:
            buf = source.read(min(65536, n))
            if not buf:
                break
            outputfile.write(buf); n -= len(buf)
        self._remain = None

    def do_POST(self):
        if not self.path.startswith('/save/'):
            self.send_error(404); return
        vid = Path(self.path[len('/save/'):]).name
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        json.loads(body)                          # 必須是 JSON
        LABELS.mkdir(exist_ok=True)
        (LABELS / f'{vid}.json').write_bytes(body)
        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f'http://127.0.0.1:{port}/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), partial(H, directory=str(HERE))).serve_forever()
