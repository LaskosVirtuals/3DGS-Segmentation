"""Host a built viewer on Cloudflare Pages behind a password (viewing only; nothing is processed there).

usage: python scripts/publish_viewer.py <viewer dir> --project maunula-preview [--r2-bucket NAME] [--deploy]
The viewer dir is a built viewer (make_viewer.py / make_compare_viewer.py) with a password.txt
(one line). Writes <viewer dir>_pages/:
  site/                     the viewer's files; files over 24 MiB (Pages allows 25 MiB) are split into
                            <file>.part0..n and listed under "parts" in data/layers.json, and
                            viewer.mjs joins them in the browser
  functions/_middleware.js  every request needs the password: a page with one password field
                            (viewer/login.html) sets a cookie for 30 days; the same login as serve.py
Without --deploy it stops there and prints the wrangler commands. With --deploy it creates the Pages
project if needed, stores the password as the secret VIEWER_PASSWORD (not in any file that is
uploaded) and deploys. Needs wrangler, logged in (wrangler login).
serve.py, serve.bat and password.txt are never copied.

--r2-bucket NAME: the splat files (*.sog) go to that R2 bucket instead of the site, and the
middleware serves them from it after the same password check. Pages reads a large file slowly the
first time it is asked for (measured: 0.1-1.5 MB/s, then 35 MB/s once cached at the edge); R2 does
not, and has no 25 MiB limit, so nothing is split. Use a bucket of its own for the viewer: keys are
the files' paths in the viewer. --deploy creates the bucket if needed and uploads the files that
changed since the last upload (sizes and times are kept in <viewer dir>_pages.r2.json).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LIMIT = 24 * 2 ** 20
CHUNK = 20 * 2 ** 20
SKIP = {"serve.py", "serve.bat", "password.txt", "login.html"}

MIDDLEWARE = r"""// Written by scripts/publish_viewer.py. Every request needs the password cookie; without it the
// login page (one password field) is returned. The password is the Pages secret VIEWER_PASSWORD.
const LOGIN = __LOGIN__;
const hex = buf => [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, '0')).join('');
const sha = async s => hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)));

export async function onRequest({ request, env, next }) {
    const password = env.VIEWER_PASSWORD;
    if (!password) return new Response('VIEWER_PASSWORD is not set', { status: 500 });
    const url = new URL(request.url);
    const token = await sha('viewer:' + password);
    if (url.pathname === '/login' && request.method === 'POST') {
        const form = await request.formData();
        // compare digests, so the comparison time does not depend on the password
        const ok = (await sha('given:' + (form.get('password') || ''))) === (await sha('given:' + password));
        const headers = { Location: ok ? '/' : '/?wrong=1', 'Cache-Control': 'no-store' };
        if (ok) headers['Set-Cookie'] = `viewer_auth=${token}; Path=/; Max-Age=2592000; HttpOnly; Secure; SameSite=Lax`;
        return new Response(null, { status: 303, headers });
    }
    const cookies = (request.headers.get('Cookie') || '').split(';').map(c => c.trim());
    if (cookies.includes('viewer_auth=' + token)) {
        if (env.DATA && url.pathname.endsWith('.sog')) {  // splat files live in R2 (--r2-bucket)
            const obj = await env.DATA.get(decodeURIComponent(url.pathname.slice(1)), { onlyIf: request.headers });
            if (!obj) return new Response('not found', { status: 404 });
            const headers = { ETag: obj.httpEtag, 'Cache-Control': 'private, max-age=86400', 'X-Robots-Tag': 'noindex' };
            if (!obj.body) return new Response(null, { status: 304, headers });
            return new Response(obj.body, { headers: { ...headers, 'Content-Type': 'application/octet-stream', 'Content-Length': String(obj.size) } });
        }
        const res = await next();
        const out = new Response(res.body, res);
        out.headers.set('X-Robots-Tag', 'noindex');
        return out;
    }
    return new Response(LOGIN, { status: 401, headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'X-Robots-Tag': 'noindex' } });
}
"""

ap = argparse.ArgumentParser()
ap.add_argument("viewer"); ap.add_argument("--project", required=True)
ap.add_argument("--r2-bucket"); ap.add_argument("--deploy", action="store_true")
a = ap.parse_args()
src = Path(a.viewer).resolve()
repo = Path(__file__).resolve().parents[1]
if not (src / "data" / "layers.json").exists():
    sys.exit(f"{src}: not a built viewer (no data/layers.json)")
if not (src / "password.txt").exists() or not (src / "password.txt").read_text(encoding="utf-8").strip():
    sys.exit(f"{src / 'password.txt'}: put the viewing password there (one line); a hosted viewer is never published without one")
build = src.with_name(src.name + "_pages")
site = build / "site"
if build.exists():
    shutil.rmtree(build)
site.mkdir(parents=True)

parts, n_files, total, r2 = {}, 0, 0, {}
for f in sorted(src.rglob("*")):
    if not f.is_file() or f.name in SKIP:
        continue
    rel = f.relative_to(src).as_posix()
    dst = site / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = f.stat().st_size
    total += size
    if a.r2_bucket and f.suffix == ".sog":
        r2[rel] = f
        continue
    if size > LIMIT:
        with open(f, "rb") as fh:
            k = 0
            while chunk := fh.read(CHUNK):
                (dst.parent / f"{dst.name}.part{k}").write_bytes(chunk)
                k += 1
        parts[rel] = k
        n_files += k
        continue
    try:
        os.link(f, dst)
    except OSError:
        shutil.copy2(f, dst)
    n_files += 1
meta_path = site / "data" / "layers.json"
meta = json.loads(meta_path.read_text(encoding="utf-8"))
meta["parts"] = parts
meta_path.unlink()  # a hard link: write a new file, so the source viewer stays as it is
meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")

login = (repo / "viewer" / "login.html").read_text(encoding="utf-8")
(build / "functions").mkdir()
(build / "functions" / "_middleware.js").write_text(MIDDLEWARE.replace("__LOGIN__", json.dumps(login)), encoding="utf-8")
if a.r2_bucket:
    (build / "wrangler.toml").write_text(
        f'name = "{a.project}"\npages_build_output_dir = "site"\ncompatibility_date = "2025-01-01"\n\n'
        f'[[r2_buckets]]\nbinding = "DATA"\nbucket_name = "{a.r2_bucket}"\n', encoding="utf-8")
print(f"{build}: {n_files} files, {total / 1e6:.0f} MB, {len(parts)} split ({', '.join(parts) or 'none'})"
      + (f", {len(r2)} splat files for R2 bucket {a.r2_bucket}" if r2 else ""))

wrangler = shutil.which("wrangler") or "wrangler"
steps = [
    ([wrangler, "pages", "project", "create", a.project, "--production-branch", "main"], None, True),
    ([wrangler, "pages", "secret", "put", "VIEWER_PASSWORD", "--project-name", a.project], "password", False),
    ([wrangler, "pages", "deploy", "site", "--project-name", a.project, "--branch", "main", "--commit-dirty=true"], None, False),
]
if not a.deploy:
    print("to publish, run with --deploy, or in", build, ":")
    for cmd, stdin, _ in steps:
        print("  " + " ".join(["wrangler"] + cmd[1:]) + ("   (give the password when asked)" if stdin else ""))
    sys.exit(0)
password = (src / "password.txt").read_text(encoding="utf-8").strip()
if r2:
    subprocess.run([wrangler, "r2", "bucket", "create", a.r2_bucket], cwd=src, shell=os.name == "nt",
                   capture_output=True)  # fails when it exists already, which is fine
    sent_path = src.with_name(src.name + "_pages.r2.json")
    sent = json.loads(sent_path.read_text()) if sent_path.exists() else {}
    if sent.get("bucket") != a.r2_bucket:
        sent = {"bucket": a.r2_bucket, "files": {}}
    for rel, f in r2.items():
        stamp = [f.stat().st_size, f.stat().st_mtime_ns]
        if sent["files"].get(rel) == stamp:
            continue
        print(f"> r2 put {a.r2_bucket}/{rel}  ({stamp[0] / 1e6:.1f} MB)", flush=True)
        r = subprocess.run([wrangler, "r2", "object", "put", f"{a.r2_bucket}/{rel}", "--file", str(f), "--remote",
                            "--content-type", "application/octet-stream"], cwd=src, shell=os.name == "nt", capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            sys.exit(f"failed: r2 put {rel}\n{r.stdout[-800:]}{r.stderr[-800:]}")
        sent["files"][rel] = stamp
        sent_path.write_text(json.dumps(sent, indent=1))
for cmd, stdin, may_fail in steps:
    print(">", " ".join(["wrangler"] + cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=build, input=password if stdin else None, text=True, shell=os.name == "nt")
    if r.returncode and not may_fail:
        sys.exit(f"failed: {' '.join(cmd[1:])}")
print(f"published: https://{a.project}.pages.dev/  (the URL wrangler printed above is this deployment's own)")
