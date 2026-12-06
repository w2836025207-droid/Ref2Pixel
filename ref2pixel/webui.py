import io
import json
import secrets
import tempfile
import threading
import zipfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from .cli import generate


def make_server(host,port,root):
    root=Path(root)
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
            types={'walk_demo.gif':'image/gif','viewer.html':'text/html','assets.zip':'application/zip'}
            if len(parts)==2 and len(parts[0])==16 and all(c in '0123456789abcdef' for c in parts[0]) and parts[1] in types:
                file=root/parts[0]/parts[1]
                if file.is_file():
                    return self.reply(200,file.read_bytes(),types[parts[1]])
            self.send_error(404)

        def do_POST(self):
            parsed=urlsplit(self.path)
            if parsed.path!='/render':
                return self.send_error(404)
            if not lock.acquire(False):
                return self.reply(429,b'Render in progress','text/plain')
            try:
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<=32*1024**2:
                    return self.send_error(413)
                params=parse_qs(parsed.query)
                data=io.BytesIO(self.rfile.read(size))
                job=secrets.token_hex(8)
                dest=root/job
                generate(data, dest, quality=params.get('quality',['fine'])[0],
                         sprite_height=int(params['height'][0]) if 'height' in params else None,
                         slices=int(params['slices'][0]) if 'slices' in params else None,
                         sharpness=float(params['sharpness'][0]) if 'sharpness' in params else 0.5)
                with zipfile.ZipFile(dest/'assets.zip','w') as archive:
                    for f in dest.rglob('*'):
                        if f.is_file() and f.name!='assets.zip':
                            archive.write(f,f.relative_to(dest))
                self.reply(200,json.dumps({'job':job}).encode(),'application/json')
            except (ValueError,OSError) as error:
                self.reply(400,str(error).encode(),'text/plain')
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

