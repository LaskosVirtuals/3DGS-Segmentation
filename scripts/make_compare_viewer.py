"""Build one viewer that switches between several outputs of the same splat (keys 1..n).

usage: python scripts/make_compare_viewer.py configs/example_aerial.yaml --out viewer_compare \
           --run cmp_ply "PLY only" "82 % right, 24 min" --run cmp_photos "Photos + cameras" "..."
Each run gets its own viewer first (scripts/make_viewer.py, skipped when viewer_<run> exists);
its SOG files are hard-linked (copied on another drive) into <out>/<run>/data/, and
<out>/data/layers.json lists the runs. The start view is the first run's.
Each run also gets the cameras it was labelled from (frusta, and the flight route for real
poses in name order), shown with "Show cameras". By default they come from the run's
stats.json (source, split, views dir); --cameras RUN SPEC,... overrides that, SPEC being
virtual:<views dir> or real:<all|even|odd> (e.g. an aerial grid + horizon ring lifted apart).
"""
import argparse
import json
import re
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg import views as V
from seg.classes import load_config

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("--out", default="viewer_compare")
ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("RUN", "LABEL", "INFO"))
ap.add_argument("--title", default=None)
ap.add_argument("--subtitle", default="The same splat labelled from different inputs")
ap.add_argument("--lang", default="en", help="panel language: en or fi")
ap.add_argument("--cameras", nargs=2, action="append", default=[], metavar=("RUN", "SPEC"))
ap.add_argument("--frustum", type=float, default=4.0, help="frustum depth in scene units (m)")
a = ap.parse_args()
cfg, _ = load_config(a.config)
root = Path(cfg["out"])
repo = Path(__file__).resolve().parents[1]
out = root / a.out
(out / "data").mkdir(parents=True, exist_ok=True)

def run_cameras(run):
    """[(label, cameras, route?)] the run was labelled from."""
    specs = dict(a.cameras).get(run)
    if specs is None:
        args = json.loads((root / run / "stats.json").read_text())["args"]
        specs = f"real:{args['split']}" if args["source"] == "real" else f"virtual:{args['views_dir']}"
    out = []
    for spec in specs.split(","):
        kind, arg = spec.split(":", 1)
        if kind == "real":
            out.append((f"photos ({arg})", V.real_cameras(cfg, arg), True))
        else:
            out.append((arg, V.load_virtual_cameras(root / arg / "cameras.json"), False))
    return out


def frusta(cams, depth):
    """Per camera: centre + the 4 image corners at `depth`, flat [x, y, z] * 5, splat frame."""
    flat = []
    for c in cams:
        R, t = c.viewmat[:3, :3], c.viewmat[:3, 3]
        Ki = np.linalg.inv(c.K)
        uv = np.array([[0, 0, 1], [c.width, 0, 1], [c.width, c.height, 1], [0, c.height, 1]], float)
        corners = (R.T @ ((Ki @ uv.T) * depth - t[:, None])).T
        flat += np.round(np.vstack([c.center, corners]), 2).ravel().tolist()
    return flat


def routes(cams):
    """Camera centres in name order, split where the flight (name prefix) changes."""
    groups = {}
    for c in sorted(cams, key=lambda c: c.name):
        groups.setdefault(re.sub(r"_?\d+$", "", c.name), []).append(np.round(c.center, 2).tolist())
    return [sum(g, []) for g in groups.values() if len(g) > 1]


runs, start = [], None
for run, label, info in a.run:
    src = root / f"viewer_{run}" / "data"
    if not (src / "layers.json").exists():
        subprocess.run([sys.executable, str(repo / "scripts" / "make_viewer.py"), a.config, run], check=True)
    meta = json.loads((src / "layers.json").read_text())
    dst = out / run / "data"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.sog"):
        t = dst / f.name
        if t.exists():
            t.unlink()
        try:
            os.link(f, t)
        except OSError:
            shutil.copy2(f, t)
    start = start or meta["start"]
    sets = run_cameras(run)
    cameras = {"depth": a.frustum, "sets": [{"name": n, "frusta": frusta(cs, a.frustum), "routes": routes(cs) if route else []}
                        for n, cs, route in sets]}
    runs.append({"id": run, "label": label, "info": info, "dir": f"{run}/", "layers": meta["layers"],
                 "counts": meta.get("counts", {}), "cameras": cameras})
    print(f"{label}: {run}, {len(meta['layers'])} layers, cameras: " + ", ".join(f"{n} {len(cs)}" for n, cs, _ in sets))

(out / "data" / "layers.json").write_text(json.dumps({
    "title": a.title or f"{cfg.get('title') or Path(a.config).stem}: comparison",
    "subtitle": a.subtitle, "lang": a.lang,
    "start": start, "runs": runs}, indent=1))
shutil.copytree(repo / "viewer", out, dirs_exist_ok=True)
venv_py = repo / ".venv" / "Scripts" / "python.exe"
(out / "serve.bat").write_text(
    f"@echo off\r\ncd /d %~dp0\r\nif exist \"{venv_py}\" (\"{venv_py}\" serve.py --port 8766) else (python serve.py --port 8766)\r\n")
print("viewer:", out, "(serve.bat: http://localhost:8766/)")
