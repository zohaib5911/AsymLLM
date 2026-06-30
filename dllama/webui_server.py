#!/usr/bin/env python3
"""Static server for the AsymLLM web UI plus a /shutdown endpoint that
kills the whole inference stack (worker + dllama-api + this server)."""
import os, signal, subprocess, threading, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("UPORT", "8080"))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui")


def kill_stack():
    for pat in ("dllama worker", "dllama-api"):
        subprocess.run(["pkill", "-9", "-f", pat],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def log_message(self, *a):
        pass  # quiet

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_POST(self):
        if self.path.rstrip("/") == "/shutdown":
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true,"msg":"inference stopped"}')
            try:
                self.wfile.flush()
            except Exception:
                pass
            print("==> /shutdown received: killing inference stack")
            kill_stack()
            # stop this server shortly after responding
            threading.Timer(0.4, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
            return
        self.send_response(404)
        self._cors()
        self.end_headers()


def main():
    os.chdir(ROOT)
    httpd = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"UI server on :{PORT} (root {ROOT})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        kill_stack()


if __name__ == "__main__":
    main()
