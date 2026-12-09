"""Serve this viewer on http://localhost:8765/ (local only) and open it in the browser.

Python's default server takes MIME types from the Windows registry, which often maps .mjs
(and sometimes .js) to text/plain; browsers then refuse to run the modules. No-cache headers
make a rebuilt viewer show up without a hard reload.
usage: python serve.py [--no-browser] [--port 8765]

Password: when password.txt (one line) lies next to this file, or VIEWER_PASSWORD is set, every
request needs that password: login.html asks for it (a password field only, no user name) and a
cookie remembers it for 30 days. Use it whenever the viewer is reachable from outside this PC;
password.txt itself is never served. scripts/publish_viewer.py hosts a copy with the same login.
"""
import hashlib
import hmac
import http.server
import os
import sys
import urllib.parse
import webbrowser


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript",
                      ".json": "application/json", ".sog": "application/octet-stream"}

    password = None

    # Password: a page with one password field (login.html) sets a cookie; no user name.
    # The same scheme as the hosted copy (scripts/publish_viewer.py, functions/_middleware.js).
    @classmethod
    def token(cls):
        return hashlib.sha256(("viewer:" + cls.password).encode()).hexdigest()

    def allowed(self):
        if not self.password:
            return True
        cookies = [c.strip() for c in self.headers.get("Cookie", "").split(";")]
        return any(hmac.compare_digest(c, "viewer_auth=" + self.token()) for c in cookies)

    def guard(self, serve):
        name = os.path.basename(self.path.split("?")[0]).lower()
        if not self.allowed():
            body = open("login.html", "rb").read()
            self.send_response(401)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        elif name == "password.txt":
            self.send_error(404)
        else:
            serve()

    def do_GET(self):
        self.guard(super().do_GET)

    def do_HEAD(self):
        self.guard(super().do_HEAD)

    def do_POST(self):
        if self.path.split("?")[0] != "/login" or not self.password:
            return self.send_error(404)
        form = urllib.parse.parse_qs(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4096)).decode("utf-8", "replace"))
        ok = hmac.compare_digest(form.get("password", [""])[0].encode(), self.password.encode())
        self.send_response(303)
        self.send_header("Location", "/" if ok else "/?wrong=1")
        if ok:
            self.send_header("Set-Cookie", f"viewer_auth={self.token()}; Path=/; Max-Age=2592000; HttpOnly; SameSite=Lax")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


os.chdir(os.path.dirname(os.path.abspath(__file__)))
Handler.password = os.environ.get("VIEWER_PASSWORD") or (
    open("password.txt", encoding="utf-8").read().strip() if os.path.exists("password.txt") else None)
port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8765
server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
print(f"viewer at http://localhost:{port}/  (Ctrl+C to stop)" + ("  [password on]" if Handler.password else ""))
if "--no-browser" not in sys.argv:
    webbrowser.open(f"http://localhost:{port}/")
server.serve_forever()
