"""Projects of the pipeline UI: settings, generated config, step commands, input checks.

A project is a project.json (what the UI edits) and its job logs, kept in app_data/projects/<id>/.
It holds a queue of splats (inputs.plys). Inputs are used where they are; each splat has its own
output folder with the config.yaml the scripts read (regenerated before every job).
proj["slots"] maps a splat's path to that folder: a new folder next to the splat,
<splat name>_segmentation. The registry app_data/projects.json maps project ids to project
folders. Steps call the existing scripts, so the UI never runs different code than the command
line.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lang  # noqa: E402
from seg.classes import DEFAULT, ClassTable  # noqa: E402

DATA = REPO / "app_data"
REGISTRY = DATA / "projects.json"
HOMES = DATA / "projects"     # <id>/project.json and logs/ of every project
NEW_NAME = "New project"      # until the first splat names the project
OUT_SUFFIX = "_segmentation"  # output folder next to a splat: <splat name>_segmentation
SETTINGS = DATA / "settings.json"
USER_PRESETS = DATA / "class_presets"  # class presets saved on the page: <id>.json
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"
RUN = "seg"            # lift run name inside a project
VIRTUAL = "virtual"    # virtual view folder (PLY-only mode)
CAMPATH = "campath"    # views rendered at the real camera poses (camera path without photos)
# The mode follows from the inputs given (mode_of): the UI has one input page.
MODES = {
    "photos_rs": "PLY + RealityScan camera path + photos",
    "photos_colmap": "PLY + COLMAP camera path + photos",
    "campath_colmap": "PLY + COLMAP camera path (renders from the real camera positions)",
    "ply": "PLY only (virtual cameras)",
    "photos_no_cameras": "Photos without a camera path (not supported)",
    "campath_rs": "RealityScan camera path without photos (not supported: the photos are needed to align it with the splat)",
}
RUNNABLE = ("photos_rs", "photos_colmap", "campath_colmap", "ply")
# horizon_deg: the aerial rig's almost level views (at every position, always), for the sky and
# the distant trees the downward obliques never show
VIRTUAL_DEFAULTS = {"rig": "aerial", "height": 70.0, "spacing": 40.0, "max_pos": 120, "down": 40.0, "horizon_deg": 5.0,
                    "eye": 1.7, "street_spacing": 4.0, "street_max_pos": 60, "ring": False}
COLMAP_FILES = {f"{n}.{e}" for n in ("cameras", "images", "points3D") for e in ("bin", "txt")}


def _find_checkpoint() -> str:
    """sam3.pt in models/ of this repo or next to the repo; "" when it is in neither (the input
    check then asks for it: the file is chosen on the settings page). No other program's folders
    are looked in: this pipeline stands on its own."""
    places = [REPO / "models", REPO.parent / "models"]
    return next((str(p / "sam3.pt").replace("\\", "/") for p in places if (p / "sam3.pt").is_file()), "")


# done_sound: play a sound on this PC when the last waiting job has ended (app/sound.py)
# language: of the page and of the server's messages, "fi" or "en" (app/lang.py, static/fi.js)
DEFAULT_SETTINGS = {"sam3_checkpoint": _find_checkpoint(), "done_sound": False, "language": "en"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# settings and registry ------------------------------------------------------------------

# The page's requests are served at the same time (a save, a check, the list every few seconds), and
# Windows refuses to replace a file that another thread has open ("[WinError 5] Access is denied").
# So the JSON files are read and written by one request at a time, and a replace that is refused
# anyway (a virus scanner or the search index looking at the file) is tried again for a moment.
_IO = threading.RLock()


def _read(path: Path, default):
    with _IO:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write(path: Path, data) -> None:
    text = json.dumps(data, indent=1)
    with _IO:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(10):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.03 * (attempt + 1))


def settings() -> dict:
    return {**DEFAULT_SETTINGS, **_read(SETTINGS, {})}


def save_settings(s: dict) -> dict:
    """Save the settings given in s (of their default's type); the others stay as they are."""
    with _IO:
        given = {k: s[k] is True if isinstance(d, bool) else type(d)(s[k]) for k, d in DEFAULT_SETTINGS.items() if k in s}
        if given.get("language", "en") not in lang.LANGS:
            raise ValueError(f"language must be one of {lang.LANGS}")
        _write(SETTINGS, {**_read(SETTINGS, {}), **given})
    return settings()


def language() -> str:
    return settings().get("language") if settings().get("language") in lang.LANGS else "en"


def T(text: str, **values) -> str:
    """A message for the page in the language of the settings (app/lang.py)."""
    return lang.tr(language(), text, **values)


def N(n: int) -> str:
    return lang.number(language(), n)


def modes() -> dict:
    """MODES in the language of the settings."""
    return {k: T(v) for k, v in MODES.items()}


def registry() -> dict:
    return _read(REGISTRY, {})


def list_projects() -> list[dict]:
    """The queue of the side panel, oldest first: the order "Run queue" runs it in."""
    out = []
    for pid, folder in registry().items():
        try:
            d = load_project(pid) if (Path(folder) / "project.json").exists() else None
        except Exception:
            d = None
        if d:
            first = (plys(d) or [""])[0]
            where = str(Path(first).parent) if first else T("no splat yet")  # the outputs are next to the splats
            out.append({"id": pid, "name": d.get("name", pid), "folder": folder, "where": where, "mode": d["mode"],
                        "created": d.get("created"), "status": status(d)})
        else:
            out.append({"id": pid, "name": pid, "folder": folder, "missing": True, "status": "error"})
    return sorted(out, key=lambda d: d.get("created") or "")


# What a run's results depend on: the whole project except its name and bookkeeping. The export
# settings are kept apart, so an Export job alone brings a project whose export changed up to date.
NOT_RUN_SETTINGS = ("id", "name", "created", "updated", "folder", "mode", "slots", "preset", "export")


def _digest(d) -> str:
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def made_with(proj: dict) -> dict:
    """{run, export}: digests of the settings a run's results and its export files follow from.
    A mask expansion of 0 is left out, so projects run before the setting existed stay done."""
    run = {k: v for k, v in proj.items() if k not in NOT_RUN_SETTINGS}
    if isinstance(run.get("lift"), dict) and not run["lift"].get("mask_expand_px"):
        run["lift"] = {k: v for k, v in run["lift"].items() if k != "mask_expand_px"}
    return {"run": _digest(run),
            "export": _digest({k: v for k, v in proj.get("export", {}).items() if k != "after_run"})}


def status(proj: dict) -> str:
    """empty (no splat), new (not run yet, or settings changed since the run), done, or error (its
    last job failed, and nothing was changed since). logs/last_run.json holds the settings of the
    last finished run (made_with); a project run before it was kept is taken to be up to date."""
    if not plys(proj):
        return "empty"
    logs, now = Path(proj["folder"]) / "logs", made_with(proj)
    last = _read(logs / "last_job.json", {})
    if last.get("status") == "failed" and last.get("made_with", now) == now:
        return "error"
    if not all((out_dir(proj, p) / RUN / "stats.json").exists() for p in plys(proj)):
        return "new"
    run = _read(logs / "last_run.json", None)
    if run is None:
        _write(logs / "last_run.json", now)
        return "done"
    return "done" if run == now else "new"


def fmt_duration(seconds: float) -> str:
    """45 s, 12 min 05 s, 2 h 03 min."""
    s = max(0, round(seconds))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


RUN_TIMES = "run_times.json"  # in a splat's output folder: the step times of its last run


def _step_times(steps: list[dict]) -> list[dict]:
    return [{"key": s["key"], "title": s["title"], "status": s["status"],
             "seconds": round(s["ended"] - s["started"], 1) if s.get("started") and s.get("ended") else None}
            for s in steps]


def note_job(proj: dict, title: str, job_status: str, steps: list[dict] | None = None,
             started: float | None = None, ended: float | None = None) -> None:
    """Remember how a project's last job ended (the side panel's indicator survives a restart), and
    with what settings: proj is the project as the job got it. With the job's steps, also how long
    it and each step took: in logs/last_job.json, and for every splat whose SAM 3 step the job ran
    (a run, not an export) in RUN_TIMES of its output folder, which the Results tab shows."""
    logs, now = Path(proj["folder"]) / "logs", made_with(proj)
    if job_status == "done" and title == "Run pipeline":
        _write(logs / "last_run.json", now)
    elif job_status == "done" and title == "Export" and (logs / "last_run.json").exists():
        _write(logs / "last_run.json", {**_read(logs / "last_run.json", {}), "export": now["export"]})
    job = {"title": title, "status": job_status, "ended": time.strftime("%Y-%m-%d %H:%M:%S"), "made_with": now}
    if steps is not None and started and ended:
        job.update(started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
                   seconds=round(ended - started, 1), steps=_step_times(steps))
        for out in dict.fromkeys(s["out"] for s in steps):
            mine = [s for s in steps if s["out"] == out]
            if not any(s["key"] in ("virtual", "masks") and s["status"] not in ("queued", "skipped") for s in mine):
                continue  # an export, or a splat the job did not reach: its last run's times stay
            st = [s["status"] for s in mine]
            times = [s["ended"] - s["started"] for s in mine if s.get("started") and s.get("ended")]
            _write(Path(out) / RUN_TIMES, {
                "ended": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ended)),
                "status": "failed" if "failed" in st else "cancelled" if "cancelled" in st else "done",
                "seconds": round(sum(times), 1), "job_seconds": round(ended - started, 1),
                "steps": _step_times(mine)})
    _write(logs / "last_job.json", job)


def presets() -> list[dict]:
    """Built-in default table, every configs/classes/*.yaml, and the presets saved on the page (user: True)."""
    out = [{"id": "default", "name": T("Default (5 classes)"), "classes": [dict(c) for c in DEFAULT]}]
    for f in sorted((REPO / "configs" / "classes").glob("*.yaml")):
        spec = yaml.safe_load(f.read_text(encoding="utf-8"))
        spec = spec.get("classes", spec) if isinstance(spec, dict) else spec
        title = f.stem.replace("_", " ").capitalize()
        out.append({"id": f.stem, "name": T(title), "classes": ClassTable(spec).classes})
    for f in sorted(USER_PRESETS.glob("*.json")) if USER_PRESETS.exists() else []:
        try:
            d = _read(f, {})
            out.append({"id": f.stem, "name": d["name"], "classes": ClassTable(d["classes"]).classes,
                        "count": d.get("count"), "user": True})
        except Exception:
            continue  # an unreadable preset file must not take the page down
    return out


def save_preset(name: str, classes: list[dict], count: list[str] | None = None) -> dict:
    """Save a class table as a preset of the user; the same name saves over it."""
    name = " ".join(str(name).split())
    if not name:
        raise ValueError(T("give the preset a name"))
    pid = "user-" + (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "preset")
    table = ClassTable(classes).classes  # validates names, prompts, colours
    _write(USER_PRESETS / f"{pid}.json", {"name": name, "classes": table,
                                          "count": [n for n in count or [] if any(c["name"] == n for c in table)]})
    return {"id": pid, "presets": presets()}


def delete_preset(pid: str) -> dict:
    if not re.fullmatch(r"user-[a-z0-9-]+", pid) or not (USER_PRESETS / f"{pid}.json").exists():
        raise ValueError(T("only presets you saved can be deleted"))
    (USER_PRESETS / f"{pid}.json").unlink()
    return {"presets": presets()}


def colmap_dir(path: str) -> Path:
    """A COLMAP model folder from the folder itself or one of its cameras/images/points3D files."""
    p = Path(path)
    return p.parent if p.name in COLMAP_FILES else p


def mode_of(proj: dict) -> str:
    i = proj["inputs"]
    photos, cams = i.get("photos"), i.get("cameras")
    if photos and cams:
        return "photos_rs" if cams.lower().endswith(".csv") else "photos_colmap"
    if photos:
        return "photos_no_cameras"
    if cams:
        return "campath_rs" if cams.lower().endswith(".csv") else "campath_colmap"
    return "ply"


def plys(proj: dict) -> list[str]:
    return [p for p in proj["inputs"].get("plys", []) if p]


def _same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


# sam3_threshold: how sure SAM 3 must be of a detection before its mask counts (lower: more masked)
# mask_expand_px: pixels every SAM 3 mask is grown by before the lift (run_lift.py --expand-px)
LIFT_DEFAULTS = {"size": 1920, "min_cover": 0.03, "sam3_threshold": 0.4, "mask_expand_px": 0}
MAX_EXPAND_PX = 30


def _complete(proj: dict) -> dict:
    """Fill in defaults, drop what refers to deleted classes, give every splat its output folder."""
    i = proj.setdefault("inputs", {})
    L = proj["lift"] = {**LIFT_DEFAULTS, **(proj.get("lift") or {})}
    try:
        L["sam3_threshold"] = round(min(0.9, max(0.05, float(L["sam3_threshold"]))), 3)
    except (TypeError, ValueError):
        L["sam3_threshold"] = LIFT_DEFAULTS["sam3_threshold"]
    try:
        L["mask_expand_px"] = int(min(MAX_EXPAND_PX, max(0, round(float(L["mask_expand_px"])))))
    except (TypeError, ValueError):
        L["mask_expand_px"] = LIFT_DEFAULTS["mask_expand_px"]
    i["plys"] = list(dict.fromkeys(p for p in i.get("plys", []) if p))
    proj["virtual"] = {**VIRTUAL_DEFAULTS, **proj.get("virtual", {})}
    e = proj["export"] = {"dest": "", "after_run": True, "separate": True, "skip": [], "one": False, "without": [],
                          **proj.get("export", {})}
    names = [c.get("name") for c in proj.get("classes", [])]
    for key in ("skip", "without"):  # a deleted class must not stay in the export or the counting
        e[key] = [n for n in e[key] if n in names or n == "unknown"]
    if "count" in proj:
        proj["count"] = [n for n in proj["count"] if n in names]
    slots = proj.setdefault("slots", {})
    for ply in i["plys"]:
        if ply not in slots:  # a new folder next to the splat
            slot = Path(ply).parent / (Path(ply).stem + OUT_SUFFIX)
            if any(_same_path(str(slot), s) for s in slots.values()):  # scene.ply and scene.sog side by side
                slot = Path(ply).parent / (Path(ply).name.replace(".", "_") + OUT_SUFFIX)
            slots[ply] = str(slot)
    return proj


def out_dir(proj: dict, ply: str) -> Path:
    """Where one splat's outputs go."""
    return Path(proj["slots"][ply])


def label_of(proj: dict, ply: str) -> str:
    """A splat's name in the job steps and in export file names: unique within the project."""
    stem = Path(ply).stem
    twins = [p for p in plys(proj) if Path(p).stem.lower() == stem.lower()]
    return stem if len(twins) < 2 else f"{Path(ply).parent.name}_{stem}"


def is_sog(path) -> bool:
    return str(path).lower().endswith(".sog")


def work_ply(proj: dict, src: str) -> Path:
    """The .ply the scripts read for a splat of the queue: the splat itself, or, for a .sog, its
    unpacked copy in the splat's output folder (scripts/sog_to_ply.py)."""
    return out_dir(proj, src) / "source" / (Path(src).stem + ".ply") if is_sog(src) else Path(src)


def sog_argv(proj: dict, src: str) -> list[str]:
    return [str(PYTHON), "-u", str(REPO / "scripts" / "sog_to_ply.py"), src, str(work_ply(proj, src))]


_UNPACK = threading.Lock()


def ensure_ply(proj: dict, src: str) -> str:
    """The .ply to read right now (the 3D preview, before any run): a .sog is unpacked first, once."""
    dst = work_ply(proj, src)
    if is_sog(src):
        if not Path(src).is_file():
            raise ValueError(T("{path}: file not found", path=src))
        with _UNPACK:  # two requests for the same splat: the second finds it done
            if not (dst.is_file() and dst.stat().st_size and dst.stat().st_mtime >= Path(src).stat().st_mtime):
                r = subprocess.run(sog_argv(proj, src), cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if r.returncode != 0:
                    raise ValueError((r.stderr or r.stdout).strip()[-400:] or T("could not unpack the .sog"))
    return str(dst)


def new_project(ply: str | None = None) -> dict:
    """A new project: nothing is asked. Empty, or with one splat that names it (splats dropped on
    the queue). Splats are added on the page, and each splat's outputs go to a new folder next to it."""
    reg = registry()
    base = time.strftime("p-%Y%m%d-%H%M%S")
    pid, i = base, 2
    while pid in reg:
        pid, i = f"{base}-{i}", i + 1
    home = HOMES / pid
    home.mkdir(parents=True, exist_ok=True)
    proj = {
        "id": pid, "name": Path(ply).stem if ply else T(NEW_NAME), "inputs": {"plys": [ply] if ply else []}, "scene": "aerial",
        "preset": "default", "classes": ClassTable([dict(c) for c in DEFAULT]).classes,
        "lift": dict(LIFT_DEFAULTS),
        "virtual": dict(VIRTUAL_DEFAULTS),
        "export": {"dest": "", "after_run": True, "separate": True, "skip": [], "one": False,
                   "without": [c["name"] for c in DEFAULT if c.get("strip")]},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    reg[pid] = str(home)
    _write(REGISTRY, reg)
    return save_project(proj, home)


def folder_of(pid: str) -> Path:
    reg = registry()
    if pid not in reg:
        raise KeyError(pid)
    return Path(reg[pid])


def load_project(pid: str) -> dict:
    d = _read(folder_of(pid) / "project.json", None)
    if d is None:
        raise KeyError(pid)
    d["folder"] = str(folder_of(pid))
    d = _complete(d)
    d["mode"] = mode_of(d)
    return d


def save_project(proj: dict, folder: Path | None = None) -> dict:
    folder = folder or folder_of(proj["id"])
    proj = _complete({k: v for k, v in proj.items() if k != "folder"})
    proj["classes"] = ClassTable(proj["classes"]).classes  # validates names, prompts, colours
    proj["mode"] = mode_of(proj)
    proj["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write(folder / "project.json", proj)
    return {**proj, "folder": str(folder)}


def forget_project(pid: str) -> None:
    """Remove from the list only; the folder and its files stay."""
    reg = registry(); reg.pop(pid, None); _write(REGISTRY, reg)


# config and steps -----------------------------------------------------------------------

def is_sky(c: dict) -> bool:
    return c["name"].lower() == "sky" or "sky" in [p.lower() for p in c["prompts"]]


def config(proj: dict, ply: str) -> dict:
    """The config of one splat of the queue. Every class is segmented. The class table's flags
    follow from the project: strip = the classes the export removes ("without"), so the viewer's
    Hide button hides the same ones; sky = the class named or prompted "sky"."""
    out = out_dir(proj, ply); i = proj["inputs"]; mode = mode_of(proj)
    without = set(proj["export"].get("without", []))
    title = proj["name"] if len(plys(proj)) == 1 else f"{proj['name']}: {label_of(proj, ply)}"
    cfg = {"title": title, "ply": str(work_ply(proj, ply)), "out": str(out), "sam3_checkpoint": settings()["sam3_checkpoint"],
           "sam3_threshold": float(proj["lift"].get("sam3_threshold", LIFT_DEFAULTS["sam3_threshold"])),
           "classes": [
               {"name": c["name"], "prompts": c["prompts"], "color": c["color"], "strip": c["name"] in without,
                "sky": is_sky(c)} for c in proj["classes"]]}
    if mode == "photos_rs":
        cfg.update(rs_csv=i["cameras"], rs_sparse=i.get("rs_sparse", ""), rs_images=i["photos"],
                   rs_long_side=proj["lift"]["size"], cameras_json=str(out / "rs_import" / "cameras.json"),
                   images=str(out / "images_undist"))
    elif mode == "photos_colmap":
        cfg.update(sparse=str(colmap_dir(i["cameras"])), images=i["photos"])
    elif mode == "campath_colmap":
        cfg.update(sparse=str(colmap_dir(i["cameras"])))
    elif mode == "ply":  # virtual camera positions moved or deleted by hand in the preview
        if moved_of(proj, ply):
            cfg["virtual_moved"] = moved_of(proj, ply)
        if removed_of(proj, ply):
            cfg["virtual_removed"] = removed_of(proj, ply)
    return cfg


def removed_of(proj: dict, ply: str) -> list[int]:
    """The virtual camera positions of this splat deleted by hand, for the project's rig (proj["removed"][splat][rig])."""
    return sorted({int(k) for k in ((proj.get("removed") or {}).get(ply) or {}).get(proj["virtual"]["rig"]) or []})


def moved_of(proj: dict, ply: str) -> dict:
    """{position index: [dx, dy, dz]}: the virtual camera positions of this splat moved by hand
    in the preview, for the project's rig (proj["moved"][splat][rig])."""
    m = ((proj.get("moved") or {}).get(ply) or {}).get(proj["virtual"]["rig"]) or {}
    return {int(k): [float(x) for x in v] for k, v in m.items()}


def write_config(proj: dict, ply: str) -> Path:
    p = out_dir(proj, ply) / "config.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# generated by the pipeline UI from project.json; edits here are overwritten\n"
                 + yaml.safe_dump(config(proj, ply), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p  # the scripts read it as UTF-8 (seg.classes.load_config)


def rig_args(v: dict) -> list:
    """virtual_views.py arguments of the project's virtual camera settings (PLY-only mode)."""
    if v["rig"] == "aerial":
        return ["--rig", "aerial", "--height", v["height"], "--spacing", v["spacing"], "--max-pos", int(v["max_pos"]),
                "--down", v["down"], "--horizon", v["horizon_deg"]]
    return ["--rig", "street", "--eye", v["eye"], "--street-spacing", v["street_spacing"],
            "--max-pos", int(v["street_max_pos"])] + (["--aerial"] if v.get("ring") else [])


def steps_for(proj: dict, ply: str, relift: bool = True) -> list[dict]:
    """[{key, title, argv, ply, group, out}] for a full run of one splat in the project's mode."""
    out = out_dir(proj, ply)
    cfgp = str(out / "config.yaml")
    L = proj["lift"]; size = str(L["size"])
    py = lambda script, *args: [str(PYTHON), "-u", str(REPO / script), cfgp, *map(str, args)]
    decide = ["--min-cover", L["min_cover"], "--expand-px", L["mask_expand_px"]]
    mode = mode_of(proj)
    if mode not in RUNNABLE:
        raise ValueError(T(MODES[mode]))
    s = []
    if is_sog(ply):  # the scripts read a .ply: the .sog is unpacked first (once; skipped when up to date)
        s.append({"key": "unpack", "title": T("Unpack the .sog to a .ply"), "argv": sog_argv(proj, ply)})
    if mode == "photos_rs":
        s.append({"key": "import", "title": T("Import RealityScan cameras, undistort photos"),
                  "argv": py("scripts/import_realityscan.py")})
    if mode in ("photos_rs", "photos_colmap"):
        s.append({"key": "masks", "title": T("SAM 3 on the photos"), "argv": py("scripts/masks_real.py", "--size", size)})
        s.append({"key": "lift", "title": T("Lift labels to the Gaussians"),
                  "argv": py("scripts/run_lift.py", "--source", "real", "--split", "all", "--name", RUN, "--size", size, *decide),
                  "relift": relift})
    else:
        if mode == "campath_colmap":
            views = CAMPATH
            s.append({"key": "virtual", "title": T("Render from the real camera positions, SAM 3 on the renders"),
                      "argv": py("scripts/virtual_views.py", "--name", views, "--real-poses", "all", "--size", size)})
        else:
            views = VIRTUAL
            s.append({"key": "virtual", "title": T("Render virtual views, SAM 3 on the renders"),
                      "argv": py("scripts/virtual_views.py", "--name", views, *rig_args(proj["virtual"]))})
        s.append({"key": "lift", "title": T("Lift labels to the Gaussians"),
                  "argv": py("scripts/run_lift.py", "--source", "virtual", "--views-dir", views, "--name", RUN, *decide),
                  "relift": relift})
    if count_classes(proj):
        s.append({"key": "count", "title": T("Count objects ({names})", names=", ".join(count_classes(proj))),
                  "argv": py("scripts/count_objects.py", RUN, "--classes", *count_classes(proj))})
    s.append({"key": "viewer", "title": T("Build the 3D viewer"), "argv": py("scripts/make_viewer.py", RUN), "fresh_viewer": True})
    return [_tag(proj, ply, x) for x in s]


def _tag(proj: dict, ply: str, step: dict) -> dict:
    return {**step, "ply": ply, "group": label_of(proj, ply), "out": str(out_dir(proj, ply))}


def steps(proj: dict, relift: bool = True, export: bool = False) -> list[dict]:
    """The whole queue: every splat's steps, one splat after the other."""
    if not plys(proj):
        raise ValueError(T("add a splat (.ply or .sog) first"))
    out = []
    for ply in plys(proj):
        out += steps_for(proj, ply, relift)
        if export and export_args(proj):
            out.append(export_step(proj, ply))
    return out


COUNT_WORDS = ("vehicle", "car", "bus", "truck", "van", "building", "house", "tree")


def count_classes(proj: dict) -> list[str]:
    """Classes to count: the project's choice, else every class named like vehicles or buildings."""
    names = [c["name"] for c in proj["classes"]]
    if "count" in proj:
        return [n for n in proj["count"] if n in names]
    return [n for n in names if any(w in n.lower() for w in COUNT_WORDS[:7])]


def export_dest(proj: dict, ply: str) -> tuple[Path, str]:
    """(folder, file prefix) of one splat's export. No export folder set: export/ in the splat's
    output folder. A set folder: straight into it; the prefix keeps the queue's splats apart."""
    dest = proj["export"].get("dest")
    if not dest:
        return out_dir(proj, ply) / "export", Path(ply).stem
    return Path(dest), label_of(proj, ply)


def export_args(proj: dict) -> list[str]:
    """export_run.py arguments of the two export switches; empty when nothing is chosen.
    separate: one .ply per class, all but the classes in "skip". one: one .ply with the class
    ids, all but the classes in "without" (the classes the viewer's Hide button hides)."""
    e = proj["export"]
    names = ["unknown"] + [c["name"] for c in proj["classes"]]
    argv = []
    per_class = [n for n in names if n not in e.get("skip", [])] if e.get("separate") else []
    if per_class:
        argv += ["--classes", *per_class]
    if e.get("one"):
        left_out = [n for n in names if n in e.get("without", [])]
        argv += ["--without", *left_out] if left_out else ["--embedded"]
    return argv


def export_step(proj: dict, ply: str) -> dict:
    dest, prefix = export_dest(proj, ply)
    argv = [str(PYTHON), "-u", str(REPO / "scripts" / "export_run.py"), str(out_dir(proj, ply) / "config.yaml"), RUN,
            "--dest", str(dest), "--prefix", prefix, *export_args(proj)]
    return _tag(proj, ply, {"key": "export", "title": T("Export PLY files"), "argv": argv})


def export_steps(proj: dict) -> list[dict]:
    """Export steps of the splats that have labels."""
    if not export_args(proj):
        raise ValueError(T("nothing is chosen to export: tick Separate .ply or One .ply"))
    done = [ply for ply in plys(proj) if (out_dir(proj, ply) / RUN / "class_id.npy").exists()]
    if not done:
        raise ValueError(T("nothing to export yet: run the pipeline first"))
    out = []
    for ply in done:
        if cover_changed(proj, ply):  # decide the labels again from the run's votes (no SAM 3), count, viewer
            out += [s for s in steps_for(proj, ply, relift=False) if s["key"] in ("lift", "count", "viewer")]
        out.append(export_step(proj, ply))
    return out


def cover_changed(proj: dict, ply: str) -> bool:
    """The minimum masked cover was changed since the splat's last run (stats.json keeps the run's)."""
    stats = _read(out_dir(proj, ply) / RUN / "stats.json", None)
    run = ((stats or {}).get("args") or {}).get("min_cover")
    return run is not None and abs(float(run) - float(proj["lift"]["min_cover"])) > 1e-9


def open_folder(proj: dict, ply: str | None, what: str = "export") -> str:
    """Show a folder of the project in File Explorer: a splat's export folder or its output folder
    (the nearest folder that exists, when the run has not made it yet)."""
    if ply is None:
        target = Path(proj["export"].get("dest") or proj["folder"])
    else:
        target = export_dest(proj, ply)[0] if what == "export" else out_dir(proj, ply)
    while not target.is_dir() and target.parent != target:
        target = target.parent
    if not target.is_dir():
        raise ValueError(T("{path} is not there", path=target))
    os.startfile(str(target))
    return str(target)


def already_done(step: dict) -> str | None:
    """Reason to skip a step whose output is complete; the other steps resume on their own."""
    out = Path(step["out"])
    if step["key"] == "import":
        cams = out / "rs_import" / "cameras.json"
        if cams.exists():
            n = len(json.loads(cams.read_text(encoding="utf-8")))
            if sum(1 for _ in (out / "images_undist").glob("*.jpg")) >= n:
                return T("cameras and {n} undistorted photos already imported (delete rs_import/ to redo)", n=n)
    return None


def before_step(step: dict) -> None:
    """File housekeeping a step needs before it starts."""
    out = Path(step["out"])
    if step.get("relift"):
        (out / RUN / "votes_raw.npy").unlink(missing_ok=True)  # new scores: lift again, do not reuse votes
    if step["key"] == "lift":
        (out / RUN / "counts.json").unlink(missing_ok=True)  # counts of old labels must not reach the viewer
    if step.get("fresh_viewer") and (out / f"viewer_{RUN}" / "data").exists():
        shutil.rmtree(out / f"viewer_{RUN}" / "data")  # make_viewer skips existing .sog files


# inputs ---------------------------------------------------------------------------------

def _sog_count(path: Path) -> int | None:
    """Gaussians in a .sog: a zip with the splat's textures and a meta.json that holds the count."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            return int(json.loads(z.read("meta.json"))["count"])
    except Exception:
        return None


def _ply_count(path: Path) -> int | None:
    with open(path, "rb") as f:
        head = f.read(4096).decode("ascii", "replace")
    m = re.search(r"element vertex (\d+)", head)
    return int(m.group(1)) if m else None


def check(proj: dict) -> list[dict]:
    """[{field, ok, msg}] for the project's inputs."""
    i, res = proj["inputs"], []

    def add(field, ok, msg, **extra):
        res.append({"field": field, "ok": bool(ok), "msg": msg, **extra})

    def need_file(field, label):
        p = Path(i.get(field) or "")
        if not i.get(field) or not p.is_file():
            add(field, False, T("{label}: file not found", label=T(label))); return None
        return p

    def need_dir(field, label):
        p = Path(i.get(field) or "")
        if not i.get(field) or not p.is_dir():
            add(field, False, T("{label}: folder not found", label=T(label))); return None
        return p

    mode = mode_of(proj)
    gb = lambda p: lang.decimal(language(), p.stat().st_size / 1e9)
    add("mode", mode in RUNNABLE, T(MODES[mode]))
    if not plys(proj):
        add("plys", False, T("add a splat (.ply or .sog)"))
    for k, ply in enumerate(plys(proj)):
        p = Path(ply)
        if not p.is_file():
            add("ply", False, T("file not found"), index=k); continue
        if is_sog(p):
            n = _sog_count(p)
            add("ply", n, T("{n} Gaussians, {gb} GB .sog (unpacked to a .ply to work on)", n=N(n), gb=gb(p)) if n
                else T("not a .sog splat (no meta.json with a count in it)"), index=k)
            continue
        n = _ply_count(p)
        add("ply", n, T("{n} Gaussians, {gb} GB", n=N(n), gb=gb(p)) if n else T("not a .ply with vertices"), index=k)
    if i.get("photos"):
        d = need_dir("photos", "Photo folder")
        if d:
            n = sum(1 for f in d.rglob("*") if f.suffix.lower() in IMAGE_EXT)
            add("photos", n > 0, T("{n} photos (must be the undistorted images the COLMAP model refers to)" if mode == "photos_colmap"
                                   else "{n} photos", n=N(n)))
    if (i.get("cameras") or "").lower().endswith(".csv"):
        c = need_file("cameras", "RealityScan camera CSV")
        if c:
            rows = max(0, sum(1 for line in open(c, encoding="utf-8", errors="replace") if line.strip()) - 1)
            add("cameras", rows > 0, T("RealityScan CSV, {n} cameras", n=N(rows)))
        s = need_file("rs_sparse", "RealityScan sparse point cloud (.ply)")
        if s:
            add("rs_sparse", _ply_count(s), T("{n} points", n=N(_ply_count(s) or 0)))
    elif i.get("cameras"):
        d = colmap_dir(i["cameras"])
        ok = d.is_dir() and any((d / f"cameras.{e}").exists() and (d / f"images.{e}").exists() for e in ("bin", "txt"))
        add("cameras", ok, T("COLMAP model in {path}", path=d) if ok else T("not a COLMAP model: need cameras and images .bin or .txt"))
    if len(plys(proj)) > 1 and i.get("cameras"):
        add("mode", True, T("the camera path and photos are used for all {n} splats: they must be the same scene in the same coordinates"
                            if i.get("photos") else
                            "the camera path is used for all {n} splats: they must be the same scene in the same coordinates", n=len(plys(proj))))
    ck = settings()["sam3_checkpoint"]
    if not ck:
        add("sam3_checkpoint", False, T("SAM 3 checkpoint not set: choose the sam3.pt file in the settings (the gear button)"))
    else:
        found = Path(ck).is_file()
        add("sam3_checkpoint", found, T("SAM 3 checkpoint found: {path}" if found else "SAM 3 checkpoint missing: {path}", path=ck))
    outs = [out_dir(proj, ply) for ply in plys(proj)] or [Path(proj["folder"])]
    for drive in dict.fromkeys(o.anchor for o in outs if o.anchor):  # the drives the outputs go to
        try:
            free = shutil.disk_usage(drive).free / 1e9
        except OSError:
            add("folder", False, T("{drive} is not there: the outputs cannot be written", drive=drive)); continue
        add("folder", free > 20, T("{gb} GB free on {drive}" if free > 20 else "{gb} GB free on {drive} (a run needs ~5-20 GB per splat)",
                                   gb=f"{free:.0f}", drive=drive))
    return res


# Dropped files: a browser hands over a dropped file's name, size and date, never its place on
# disk. This server runs on the same PC, so it finds the place itself: the items selected in the
# open File Explorer windows (a file dragged from Explorer is selected there), then the folders
# those windows show, the desktop, Downloads, and the folders of the project's other inputs.
EXPLORER = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$shell = New-Object -ComObject Shell.Application
foreach ($w in $shell.Windows()) {
  foreach ($i in $w.Document.SelectedItems()) { 'S|' + $i.Path }
  'F|' + $w.Document.Folder.Self.Path
}
"""


def _explorer() -> tuple[list[str], list[str]]:
    """(selected items, shown folders) of the open File Explorer windows."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", EXPLORER], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return [], []
    lines = [l.strip() for l in r.stdout.splitlines() if "|" in l]
    return [l[2:] for l in lines if l.startswith("S|")], [l[2:] for l in lines if l.startswith("F|")]


def _is_dropped(path: Path, item: dict) -> bool:
    """Is path the dropped item? A file: same size and date. A folder: holds the sampled files at their sizes."""
    try:
        if item.get("dir"):
            files = [(path / Path(str(s["rel"])).name, s["size"]) for s in item.get("sample", [])]
            return path.is_dir() and all(f.is_file() and f.stat().st_size == size for f, size in files)
        st = path.stat()
        return path.is_file() and st.st_size == item["size"] and abs(st.st_mtime * 1000 - item["mtime"]) < 3000
    except OSError:
        return False


def locate(items: list[dict], near: list[str] = ()) -> list[str | None]:
    """The paths of dropped files or folders ([{name, dir, size, mtime, sample}]); None where not found."""
    selected, shown = _explorer()
    home = Path.home()
    folders = shown + [str(home / "Desktop"), str(home / "OneDrive" / "Desktop"), str(home / "Downloads")]
    for n in near:
        if n:
            folders += [n, str(Path(n).parent), str(Path(n).parent.parent)]  # a folder input, and around it
    out = []
    for it in items:
        name = Path(str(it.get("name", ""))).name
        cands = [Path(s) for s in selected if Path(s).name.lower() == name.lower()] + [Path(f) / name for f in folders if f]
        out.append(next((str(c) for c in cands if name and _is_dropped(c, it)), None))
    return out


PICKER = r"""
import json, sys, tkinter as tk
from tkinter import filedialog
kind, title, start, ext = sys.argv[1:5]
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True); root.update()
types = [(e.strip(".").upper() + " files", "*" + e) for e in ext.split(",") if e] + [("All files", "*.*")]
if kind == "dir":
    p = [filedialog.askdirectory(parent=root, title=title, initialdir=start or None, mustexist=False)]
elif kind == "files":
    p = list(filedialog.askopenfilenames(parent=root, title=title, initialdir=start or None, filetypes=types))
else:
    p = [filedialog.askopenfilename(parent=root, title=title, initialdir=start or None, filetypes=types)]
sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps([x for x in p if x]))
"""


def pick(kind: str, title: str, start: str = "", ext: str = "") -> str | list[str] | None:
    """Open the Windows file or folder dialog on this PC (a separate process: Tk wants its own main thread).
    kind: file, dir, or files (several files: a list of paths)."""
    start_dir = Path(start) if start else None
    if start_dir and not start_dir.is_dir():
        start_dir = start_dir.parent if start_dir.parent.is_dir() else None
    r = subprocess.run([str(PYTHON), "-c", PICKER, kind, title, str(start_dir or ""), ext],
                       capture_output=True, text=True, encoding="utf-8")
    got = [str(Path(x)) for x in json.loads(r.stdout.strip() or "[]")]
    return got if kind == "files" else (got[0] if got else None)


def results(proj: dict, ply: str) -> dict:
    out = out_dir(proj, ply)
    run = out / RUN
    stats = _read(run / "stats.json", None)
    exp_dir, prefix = export_dest(proj, ply)
    exported = _read(exp_dir / f"{prefix}_export.json", None)
    counts = _read(run / "counts.json", None)
    if counts:
        counts = {n: {"count": c["count"], "groups": c["groups"]} for n, c in counts["classes"].items()}
    return {"stats": stats, "viewer": (out / f"viewer_{RUN}" / "index.html").exists(),
            "export": exported, "export_dir": str(exp_dir), "counts": counts,
            "count_classes": count_classes(proj), "times": _read(out / RUN_TIMES, None)}
