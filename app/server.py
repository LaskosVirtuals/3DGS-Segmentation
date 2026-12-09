"""Pipeline UI server: http://127.0.0.1:8780/ (local only; customer data stays on this PC).

usage: .venv\\Scripts\\python app\\server.py [--port 8780] [--no-browser]
Standard library only, except the 3D preview of the setup page (app/preview.py: numpy and the
pipeline's camera placement, loaded when first used). One job at a time (the GPU is shared with
other tools); a job is a list of steps, each an existing script run as a subprocess; a project
with several splats runs them one after the other in one job. Logs: <project>/logs/<job>.log.
Requests must come from this origin (Host check, JSON bodies), so other web pages cannot
drive it.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
import sound  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MIME = {".mjs": "text/javascript", ".js": "text/javascript", ".css": "text/css", ".html": "text/html; charset=utf-8",
        ".json": "application/json", ".sog": "application/octet-stream", ".png": "image/png", ".jpg": "image/jpeg",
        ".svg": "image/svg+xml", ".webp": "image/webp"}
PROGRESS = re.compile(r"^\s*(\d+)/(\d+)\b")
ETA = re.compile(r"ETA (\d+) min")


# jobs -----------------------------------------------------------------------------------

class Job:
    def __init__(self, jid: str, proj: dict, steps: list[dict], title: str):
        self.id, self.pid, self.title = jid, proj["id"], title
        self.proj = proj
        self.steps = [{**s, "status": "queued", "progress": None, "eta_min": None, "started": None, "ended": None}
                      for s in steps]
        self.status, self.created, self.started, self.ended = "queued", time.time(), None, None
        self.lines: list[str] = []
        self.dropped = 0  # lines taken off the start of self.lines (the log file has them all)
        self.proc: subprocess.Popen | None = None
        self.cancel = False
        logs = Path(proj["folder"]) / "logs"; logs.mkdir(parents=True, exist_ok=True)
        self.log_path = logs / f"{jid}.log"

    def log(self, line: str) -> None:
        self.lines.append(line)
        if len(self.lines) > 5000:
            del self.lines[:1000]
            self.dropped += 1000
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def view(self, since: int = 0) -> dict:
        dropped = self.dropped
        return {"id": self.id, "project": self.pid, "title": self.title, "status": self.status,
                "created": self.created, "started": self.started, "ended": self.ended, "log_path": str(self.log_path),
                "steps": [{k: s[k] for k in ("key", "title", "group", "status", "progress", "eta_min", "started", "ended")}
                          for s in self.steps],
                "lines": self.lines[max(0, since - dropped):], "next": dropped + len(self.lines)}


JOBS: dict[str, Job] = {}
QUEUE: "queue.Queue[Job]" = queue.Queue()
LOCK = threading.Lock()


def submit(proj: dict, steps: list[dict], title: str) -> Job:
    with LOCK:
        busy = [j for j in JOBS.values() if j.pid == proj["id"] and j.status in ("queued", "running")]
        if busy:
            raise ValueError(P.T("project already has a job queued: {title}" if busy[0].status == "queued"
                                 else "project already has a job running: {title}", title=P.T(busy[0].title)))
        jid = time.strftime("%Y%m%d-%H%M%S") + f"-{len(JOBS)}"
        job = Job(jid, proj, steps, title)
        JOBS[jid] = job
    QUEUE.put(job)
    return job


def job_ended(job: Job, batch: dict) -> None:
    """Play the sound of the settings when no job is waiting any more: the "failed" one when a job
    since the last sound failed. Nothing after a cancelled job: the user is at the page."""
    batch["failed"] = batch.get("failed", False) or job.status == "failed"
    with LOCK:
        if any(j.status == "queued" and not j.cancel for j in JOBS.values()):
            return
    failed, batch["failed"] = batch["failed"], False
    if job.status != "cancelled" and P.settings()["done_sound"]:
        try:
            sound.play("failed" if failed else "done")
        except Exception:  # no winsound, a broken settings file: a run does not fail for its sound
            pass


def keep_awake(on: bool) -> None:
    """While a job runs, Windows does not go to sleep: the computing alone is no use of the PC for
    Windows' sleep timer. The screen may still turn off; closing the lid or choosing Sleep still
    puts the PC to sleep. The request belongs to the calling thread (the worker's)."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:  # not Windows: nothing to do
        pass


def worker() -> None:
    batch: dict = {}  # the jobs run one after the other until none is waiting (job_ended)
    while True:
        job = QUEUE.get()
        if job.cancel:
            job.status, job.ended = "cancelled", time.time(); job_ended(job, batch); continue
        job.status, job.started = "running", time.time()
        RENDER.stop()  # the GPU is the job's now
        keep_awake(True)
        job.log(f"== {job.title}: started {time.strftime('%Y-%m-%d %H:%M:%S')}")
        try:
            for ply in dict.fromkeys(s["ply"] for s in job.steps):
                P.write_config(job.proj, ply)
            failed = set()  # splats of the queue with a failed step: their later steps are skipped, the next splat runs
            many = len({s["group"] for s in job.steps}) > 1
            for s in job.steps:
                if job.cancel:
                    s["status"] = "cancelled"; continue
                if s["group"] in failed:
                    s["status"] = "skipped"; continue
                name = f"{s['group']}: {s['title']}" if many else s["title"]
                skip = P.already_done(s)
                if skip:
                    s["status"] = "done"; s["progress"] = 1.0; job.log(f"== {name}: skipped, {skip}"); continue
                P.before_step(s)
                s["status"], s["started"] = "running", time.time()
                job.log(f"== {name}  [{time.strftime('%H:%M:%S')}]")
                job.log("$ " + " ".join(s["argv"]))
                env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
                job.proc = subprocess.Popen(s["argv"], cwd=P.REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            env=env, text=True, encoding="utf-8", errors="replace", bufsize=1,
                                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                for line in job.proc.stdout:
                    line = line.rstrip()
                    job.log(line)
                    m = PROGRESS.match(line)
                    if m and int(m[2]) > 0:
                        s["progress"] = int(m[1]) / int(m[2])
                    m = ETA.search(line)
                    if m:
                        s["eta_min"] = int(m[1])
                rc = job.proc.wait(); job.proc = None
                s["ended"] = time.time()
                if job.cancel:
                    s["status"] = "cancelled"
                elif rc == 0:
                    s["status"], s["progress"], s["eta_min"] = "done", 1.0, 0
                else:
                    s["status"] = "failed"; failed.add(s["group"])
                    job.log(f"!! step failed with exit code {rc}")
                job.log(f"-- {name}: {s['status']} {'in' if s['status'] == 'done' else 'after'} "
                        f"{P.fmt_duration(s['ended'] - s['started'])}")
            job.status = "cancelled" if job.cancel else ("failed" if failed else "done")
        except Exception:  # the job itself broke (a step could not be started, a file could not be written)
            job.log(traceback.format_exc()); job.status = "failed"
            for s in job.steps:  # no step may stay "running" or "queued" on the page
                if s["status"] in ("running", "queued"):
                    s["status"] = "failed" if s["status"] == "running" else "skipped"
        job.ended = time.time()
        if QUEUE.empty():
            keep_awake(False)  # nothing waiting: Windows may sleep again
        job.log(f"== {job.title}: {job.status} {'in' if job.status == 'done' else 'after'} {P.fmt_duration(job.ended - job.started)}"
                f" (started {time.strftime('%H:%M:%S', time.localtime(job.started))},"
                f" ended {time.strftime('%H:%M:%S', time.localtime(job.ended))})")
        try:
            P.note_job(job.proj, job.title, job.status, job.steps, job.started, job.ended)
        except OSError:
            pass
        job_ended(job, batch)


class Renderer:
    """The camera view's render helper (app/render_worker.py): a process that holds one splat on the
    GPU and renders single views of it. Started on the first request; stopped when a job starts and
    after IDLE seconds without a request, so the GPU memory goes back to the other programs."""
    IDLE = 240

    def __init__(self):
        self.lock, self.proc, self.last = threading.Lock(), None, 0.0
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while True:
            time.sleep(30)
            if self.proc and time.time() - self.last > self.IDLE:
                self.stop()

    def stop(self) -> None:
        with self.lock:
            if self.proc:
                self.proc.kill()
                self.proc = None

    def render(self, ply: str, cam, **more) -> bytes:
        """A JPEG of the view; with op="detect", checkpoint, classes and threshold: the JSON of
        SAM 3's detections in it (render_worker.py)."""
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                log = open(P.DATA / "render_worker.log", "ab")
                self.proc = subprocess.Popen([str(P.PYTHON), "-u", str(Path(__file__).resolve().parent / "render_worker.py")],
                                             cwd=P.REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            self.last = time.time()
            req = {"ply": ply, "viewmat": cam.viewmat.tolist(), "K": cam.K.tolist(), "width": cam.width, "height": cam.height, **more}
            try:
                self.proc.stdin.write((json.dumps(req) + "\n").encode()); self.proc.stdin.flush()
                head = self.proc.stdout.read(6)
                if len(head) < 6:
                    raise OSError(P.T("the render helper stopped"))
                data = self.proc.stdout.read(int.from_bytes(head[2:], "little"))
            except OSError as e:
                self.proc.kill(); self.proc = None
                raise ValueError(P.T("the camera view could not be rendered ({why}); see app_data/render_worker.log", why=e))
            self.last = time.time()
            if head[:2] != b"OK":
                raise ValueError(P.T(data.decode("utf-8", "replace")))  # the helper's own messages: translated when known
            return data


RENDER = Renderer()


def run_queue() -> dict:
    """Queue a full run of every project that has not run yet (status "new"), in the order of the list."""
    started, skipped = [], []
    with LOCK:
        busy = {j.pid for j in JOBS.values() if j.status in ("queued", "running")}
    for item in P.list_projects():
        if item["status"] != "new" or item["id"] in busy:
            continue
        proj = P.load_project(item["id"])
        bad = [c["msg"] for c in P.check(proj) if not c["ok"] and c["field"] != "folder"]  # low disk space only warns
        try:
            if bad:
                raise ValueError("; ".join(bad))
            submit(proj, P.steps(proj, export=proj["export"].get("after_run", True)), "Run pipeline")
            started.append(item["name"])
        except ValueError as e:
            skipped.append({"name": item["name"], "why": str(e)})
    return {"started": started, "skipped": skipped}


def cancel(job: Job) -> None:
    job.cancel = True
    if job.proc and job.proc.poll() is None:
        subprocess.run(["taskkill", "/PID", str(job.proc.pid), "/T", "/F"], capture_output=True)


# system info ----------------------------------------------------------------------------

def gpu() -> dict | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        name, used, total, util = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
        return {"name": name, "used_gb": int(used) / 1024, "total_gb": int(total) / 1024, "util": int(util)}
    except Exception:
        return None


# HTTP -----------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "seg-ui"

    def log_message(self, *a):
        pass

    def _ok_origin(self) -> bool:
        host = self.headers.get("Host", "")
        return host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers(); self.wfile.write(body)

    def _json(self, data, code: int = 200) -> None:
        self._send(code, json.dumps(data).encode(), "application/json")

    def _error(self, code: int, msg: str) -> None:
        self._json({"error": msg}, code)

    def _file(self, path: Path, root: Path) -> None:
        try:
            path = path.resolve(); path.relative_to(root.resolve())
        except ValueError:
            return self._error(404, "not found")
        if not path.is_file():
            return self._error(404, "not found")
        ctype = MIME.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(200, path.read_bytes(), ctype)

    @staticmethod
    def _ply(proj: dict, index) -> str:
        plys = P.plys(proj)
        if not 0 <= int(index) < len(plys):
            raise ValueError(P.T("this project has no such splat" if plys else "add a splat (.ply) first"))
        return plys[int(index)]

    def _rig(self, proj: dict, body: dict):
        """(cameras, moved, removed) of the virtual rig as the page has it, saved or not (PLY-only mode)."""
        import preview
        ply = self._ply(proj, body.get("ply", 0))
        v = {**proj["virtual"], **(body.get("virtual") or {})}
        moved = {int(k): x for k, x in (body.get("moved") or {}).items()}
        removed = {int(k) for k in body.get("removed") or []}
        return preview.virtual_cameras(P.ensure_ply(proj, ply), v, moved, removed), moved, removed

    def _real(self, proj: dict, body: dict) -> dict:
        """The real cameras of a splat's run and their photos (preview.real_set)."""
        import preview
        ply = self._ply(proj, body.get("ply", 0))
        mode = P.mode_of(proj)
        if mode not in P.RUNNABLE or mode == "ply":
            raise ValueError(P.T(P.MODES[mode]))
        P.ensure_ply(proj, ply)  # a .sog: the config names its unpacked copy
        return preview.real_set(P.config(proj, ply), mode)

    def _preview_cam(self, proj: dict, body: dict, gpu: bool = True):
        """(camera, its photo or None) of a camera view request: a virtual camera of the rig (PLY
        only) or a real one. gpu: the request renders or detects, which waits for the pipeline."""
        if gpu:
            with LOCK:
                if any(j.status in ("queued", "running") for j in JOBS.values()):
                    raise ValueError(P.T("The camera view is paused while the pipeline runs: the GPU is busy."))
        import preview
        rs = {"cams": self._rig(proj, body)[0], "photos": None} if P.mode_of(proj) == "ply" else self._real(proj, body)
        k = int(body.get("view", 0))
        if not 0 <= k < len(rs["cams"]):
            raise ValueError(P.T("no such view"))
        return rs["cams"][k], preview.photo(rs, k)

    def _preview_detect(self, proj: dict, body: dict) -> bytes:
        """SAM 3 on one camera's view, as a run would do it: a virtual view as rendered, a real camera's
        photo (or, on a camera path without photos, the render from it) at the run's working size;
        the project's classes, detection threshold and mask expansion. JSON, see render_worker.py."""
        from seg.views import work_size
        cam, photo = self._preview_cam(proj, body)
        ck = P.settings()["sam3_checkpoint"]
        if not ck or not Path(ck).is_file():
            raise ValueError(P.T("SAM 3 checkpoint missing: {path} (see the settings)", path=ck) if ck
                             else P.T("SAM 3 checkpoint not set (see the settings)"))
        classes = [{"name": c["name"], "prompts": c["prompts"], "color": c["color"]} for c in proj["classes"]]
        if not classes:
            raise ValueError(P.T("no classes to detect"))
        more = {}
        if P.mode_of(proj) != "ply":
            cam = cam.resized(*work_size(cam, int(proj["lift"]["size"])))
            if photo is not None:
                if not Path(photo).is_file():
                    raise ValueError(P.T("{path}: file not found", path=photo))
                more["image"] = str(photo)
        return RENDER.render(P.ensure_ply(proj, self._ply(proj, body.get("ply", 0))), cam, op="detect", checkpoint=str(ck),
                             classes=classes, threshold=float(proj["lift"]["sam3_threshold"]),
                             expand_px=int(proj["lift"].get("mask_expand_px", 0)), **more)

    def _preview_render(self, proj: dict, body: dict) -> bytes:
        """A JPEG of what one camera sees: the splat rendered as the pipeline renders it."""
        cam = self._preview_cam(proj, body)[0]
        long_side = max(256, min(1600, int(body.get("size", 900))))
        s = long_side / max(cam.width, cam.height)
        return RENDER.render(P.ensure_ply(proj, self._ply(proj, body.get("ply", 0))), cam.resized(round(cam.width * s), round(cam.height * s)))

    def _preview_photo(self, proj: dict, body: dict) -> bytes:
        """A JPEG of the photo one real camera took (no GPU: shown while the pipeline runs too)."""
        import preview
        photo = self._preview_cam(proj, body, gpu=False)[1]
        if photo is None:
            raise ValueError(P.T("this camera has no photo"))
        return preview.photo_jpeg(photo, max(256, min(2400, int(body.get("size", 1200)))))

    def _preview_cameras(self, proj: dict, body: dict) -> dict:
        """The cameras a run would use for one splat: the virtual rig (PLY only) or the real poses."""
        import preview
        if P.mode_of(proj) == "ply":
            cams, moved, removed = self._rig(proj, body)
            return preview.describe(cams, rig=True, moved=moved, removed=removed)
        rs = self._real(proj, body)
        d = {**preview.describe(rs["cams"], "real"), "photos": rs["photos"] is not None}
        if rs["approx"]:
            d["note"] = P.T("Placed from the sparse point cloud: they can be tens of metres off until the first run calibrates them.")
        return d

    def _body(self) -> dict:
        if "application/json" not in self.headers.get("Content-Type", ""):
            raise PermissionError("JSON body required")
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if not self._ok_origin():
            return self._error(403, "wrong host")
        u = urlparse(self.path); path = unquote(u.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if path == "/":
                return self._file(STATIC / "index.html", STATIC)
            if path.startswith("/static/"):
                return self._file(STATIC / path[len("/static/"):], STATIC)
            m = re.fullmatch(r"/view/([a-z0-9-]+)/(\d+)/(.*)", path)
            if m:  # the 3D viewer of one splat of the project's queue
                proj = P.load_project(m[1])
                root = P.out_dir(proj, self._ply(proj, m[2])) / f"viewer_{P.RUN}"
                rel = m[3] or "index.html"
                if not rel.startswith("data/") and (root / "index.html").exists():
                    # the viewer's own files from this repo, not the copy made when the splat ran:
                    # every project gets the viewer's fixes without being built again
                    return self._file(P.REPO / "viewer" / rel, P.REPO / "viewer")
                return self._file(root / rel, root)
            if path == "/api/state":
                return self._json({"modes": P.modes(), "presets": P.presets(), "settings": P.settings(),
                                   "projects": P.list_projects(), "gpu": gpu(),
                                   "jobs": [j.view(len(j.lines) + j.dropped) for j in JOBS.values()]})
            m = re.fullmatch(r"/api/projects/([a-z0-9-]+)/preview/points", path)
            if m:
                import preview
                proj = P.load_project(m[1])
                ply = P.ensure_ply(proj, self._ply(proj, q.get("ply", 0)))  # a .sog: unpacked first
                return self._send(200, preview.points(ply), "application/octet-stream")
            m = re.fullmatch(r"/api/projects/([a-z0-9-]+)(/\w+)?", path)
            if m:
                proj = P.load_project(m[1])
                if not m[2]:
                    return self._json(proj)
                if m[2] == "/results":
                    return self._json(P.results(proj, self._ply(proj, q.get("ply", 0))))
                if m[2] == "/steps":
                    return self._json([{k: s[k] for k in ("key", "title", "group")}
                                       for s in P.steps(proj, export=q.get("export") == "1")])
            m = re.fullmatch(r"/api/jobs/([\w-]+)", path)
            if m and m[1] in JOBS:
                return self._json(JOBS[m[1]].view(int(q.get("since", 0))))
            self._error(404, "not found")
        except KeyError as e:
            self._error(404, P.T("unknown project {id}", id=e))
        except Exception as e:
            self._error(400, str(e))

    def do_POST(self):
        self._write("POST")

    def do_PUT(self):
        self._write("PUT")

    def _write(self, method: str):
        if not self._ok_origin():
            return self._error(403, "wrong host")
        u = urlparse(self.path); path = u.path
        try:
            body = self._body()
            if method == "POST" and path == "/api/presets":
                return self._json(P.save_preset(body.get("name", ""), body["classes"], body.get("count")))
            m = re.fullmatch(r"/api/presets/([a-z0-9-]+)/delete", path)
            if method == "POST" and m:
                return self._json(P.delete_preset(m[1]))
            if method == "POST" and path == "/api/queue/run":
                return self._json(run_queue())
            if method == "POST" and path == "/api/locate":  # where dropped files are on this PC
                return self._json({"paths": P.locate(body.get("items", []), body.get("near", []))})
            if method == "POST" and path == "/api/pick":
                return self._json({"path": P.pick(body.get("kind", "file"), body.get("title", "Choose"),
                                                  body.get("start", ""), body.get("ext", ""))})
            if method == "POST" and path == "/api/projects":
                return self._json(P.new_project(str(body["ply"]).strip() if body.get("ply") else None))
            if method == "PUT" and path == "/api/settings":
                return self._json(P.save_settings(body))
            if method == "POST" and path == "/api/sound":  # the settings' test button
                sound.play(body.get("kind", "done"), wait=True); return self._json({"ok": True})
            m = re.fullmatch(r"/api/projects/([a-z0-9-]+)/preview/cameras", path)
            if method == "POST" and m:
                return self._json(self._preview_cameras(P.load_project(m[1]), body))
            m = re.fullmatch(r"/api/projects/([a-z0-9-]+)/preview/render", path)
            if method == "POST" and m:
                return self._send(200, self._preview_render(P.load_project(m[1]), body), "image/jpeg")
            m = re.fullmatch(r"/api/projects/([a-z0-9-]+)/preview/photo", path)
            if method == "POST" and m:
                return self._send(200, self._preview_photo(P.load_project(m[1]), body), "image/jpeg")
            m = re.fullmatch(r"/api/projects/([a-z0-9-]+)/preview/detect", path)
            if method == "POST" and m:
                return self._send(200, self._preview_detect(P.load_project(m[1]), body), "application/json")
            m = re.fullmatch(r"/api/projects/([a-z0-9-]+)/preview/cover", path)
            if method == "POST" and m:  # the labels of the last run at another minimum masked cover
                import cover
                proj = P.load_project(m[1])
                return self._json(cover.labels(proj, self._ply(proj, body.get("ply", 0)), float(body["min_cover"])))
            m = re.fullmatch(r"/api/projects/([a-z0-9-]+)(/\w+)?", path)
            if m:
                proj = P.load_project(m[1])
                if method == "PUT" and not m[2]:
                    keep = {k: proj[k] for k in ("id", "created")}
                    keep["slots"] = {**(body.get("slots") or {}), **proj["slots"]}  # a splat keeps its output folder
                    return self._json(P.save_project({**proj, **body, **keep}))
                if m[2] == "/check":
                    return self._json(P.check(proj))
                if m[2] == "/run":
                    keys = body.get("steps")
                    st = [s for s in P.steps(proj, relift=body.get("relift", True), export=bool(body.get("export")))
                          if not keys or s["key"] in keys or s["key"] == "export"]
                    return self._json(submit(proj, st, body.get("title") or "Run pipeline").view())
                if m[2] == "/export":
                    return self._json(submit(proj, P.export_steps(proj), "Export").view())
                if m[2] == "/open":  # show the export (or output) folder in File Explorer
                    ply = self._ply(proj, body["ply"]) if P.plys(proj) else None
                    return self._json({"path": P.open_folder(proj, ply, body.get("what", "export"))})
                if m[2] == "/forget":
                    P.forget_project(m[1]); return self._json({"ok": True})
            m = re.fullmatch(r"/api/jobs/([\w-]+)/cancel", path)
            if m and m[1] in JOBS:
                cancel(JOBS[m[1]]); return self._json(JOBS[m[1]].view())
            self._error(404, "not found")
        except PermissionError as e:
            self._error(403, str(e))
        except KeyError as e:
            self._error(400, f"missing or unknown {e}")
        except Exception as e:
            self._error(400, str(e))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8780); ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    PORT = a.port
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"pipeline UI at http://127.0.0.1:{PORT}/  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(f"http://127.0.0.1:{PORT}/")
    srv.serve_forever()
