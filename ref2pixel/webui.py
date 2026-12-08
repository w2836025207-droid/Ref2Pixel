import io
import json
import secrets
import tempfile
import threading
import zipfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from PIL import Image
from . import scene
from .cli import generate


FILES = {
    'walk_demo.gif': 'image/gif',
    'spritesheet.png': 'image/png',
    'turnaround_8dir.png': 'image/png',
    **dict.fromkeys(scene.VIEW_EXPORTS, 'image/png'),
    'viewer.html': 'text/html; charset=utf-8',
    'scene_2d.png': 'image/png',
    'scene_2d_preview.png': 'image/png',
    'depth_map.png': 'image/png',
    'scene_3d_preview.png': 'image/png',
    'scene_3d_orbit.gif': 'image/gif',
    'scene_viewer.html': 'text/html; charset=utf-8',
    'assets.zip': 'application/zip',
}


def make_server(host,port,root):
    root=Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,body,mime):
            self.send_response(code)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/':
                return self.reply(200,Path(__file__).with_name('index.html').read_bytes(),'text/html; charset=utf-8')
            parts=path.strip('/').split('/')
            if len(parts)==2 and len(parts[0])==16 and all(c in '0123456789abcdef' for c in parts[0]) and parts[1] in FILES:
                file=root/parts[0]/parts[1]
                if file.is_file():
                    return self.reply(200,file.read_bytes(),FILES[parts[1]])
            self.send_error(404)

        def do_POST(self):
            parsed=urlsplit(self.path)
            if parsed.path not in ('/render', '/render-scene'):
                return self.send_error(404)
            if not lock.acquire(False):
                return self.reply(429, b'A render is already running. Please try again when it finishes.',
                                  'text/plain; charset=utf-8')
            try:
                size=int(self.headers.get('Content-Length',0))
                if not 0 < size <= 32 * 1024**2:
                    return self.reply(413, b'Choose a non-empty image no larger than 32 MiB.',
                                      'text/plain; charset=utf-8')
                params = {key: values[0] for key, values in parse_qs(parsed.query).items()}
                param = params.get
                data=io.BytesIO(self.rfile.read(size))
                job=secrets.token_hex(8)
                reply = {'job': job}
                with tempfile.TemporaryDirectory(dir=root) as work:
                    dest = Path(work) / 'assets'
                    if parsed.path == '/render-scene':
                        report = scene.generate(data, dest, mode=param('mode', 'all'),
                                                width=int(param('width', 320)), colors=int(param('colors', 64)),
                                                sharpness=float(param('sharpness', .5)), dither=float(param('dither', .25)),
                                                depth=float(param('depth', 1.)),
                                                depth_engine=param('depth_engine', param('depth-engine', 'auto')),
                                                orbit_frames=int(param('orbit_frames', 24)))
                        reply.update((key, value) for key, value in report.items() if key != 'output')
                    else:
                        generate(data, dest, mode=param('mode', 'all'), quality=param('quality', 'fine'),
                                 sprite_height=int(params['height']) if 'height' in params else None,
                                 slices=int(params['slices']) if 'slices' in params else None,
                                 colors=int(params['colors']) if 'colors' in params else None,
                                 order=param('order', 'auto'), sharpness=float(param('sharpness', .5)))
                    files = sorted(f for f in dest.rglob('*') if f.is_file())
                    reply['available'] = sorted({f.name for f in files if f.parent == dest and f.name in FILES}
                                                | {'assets.zip'})
                    with zipfile.ZipFile(dest/'assets.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                        for f in files:
                            archive.write(f, f.relative_to(dest))
                    dest.rename(root / job)
                self.reply(200,json.dumps(reply).encode(),'application/json')
            except Image.UnidentifiedImageError:
                self.reply(400, b'Could not read this image. Try a PNG, JPEG, or WebP file.',
                           'text/plain; charset=utf-8')
            except (ValueError, OSError, Image.DecompressionBombError) as error:
                self.reply(400, str(error).encode('utf8'), 'text/plain; charset=utf-8')
            finally:
                lock.release()
    return ThreadingHTTPServer((host,port),Handler)


def serve_app(host='127.0.0.1',port=8765):
    with tempfile.TemporaryDirectory() as root, make_server(host,port,root) as server:
        print(f'http://{host}:{server.server_port}',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__=='__main__':
    serve_app()

