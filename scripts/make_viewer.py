"""Build a local PlayCanvas class-layer viewer for one run.

usage: python scripts/make_viewer.py configs/example_street.yaml t2_all
Needs <out>/<run>/class_id.npy (run_lift.py) and the config's source PLY: each class's Gaussians
are written to a temporary .ply and removed after conversion. Converts every layer to SOG twice
(real colours, and class colours at SH degree 0) with PlayCanvas splat-transform (MIT, Node;
tools/splat-transform), copies the viewer template next to the data and writes serve.bat. Open it with serve.bat: browsers do not load modules from file://.
Object counts and boxes come from <out>/<run>/counts.json when scripts/count_objects.py ran.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import for_run, load_config
from seg.io_ply import read_raw, write_recolored, write_with_properties
from seg.splat_transform import command
from seg.views import real_cameras

cfg, _ = load_config(sys.argv[1])
run = sys.argv[2]
start_image = sys.argv[3] if len(sys.argv) > 3 else None
root = Path(cfg["out"])
out = root / f"viewer_{run}"
data = out / "data"
data.mkdir(parents=True, exist_ok=True)
splat_transform = command()


def to_sog(src: Path, dst: Path, sh_degree: int = -1) -> None:
    if dst.exists():
        return
    cmd = splat_transform + ["-q", "-w", str(src)] + (["-H", str(sh_degree)] if sh_degree >= 0 else []) + [str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        raise RuntimeError(f"SOG conversion failed: {src}\n{r.stderr[-2000:]}")


table = for_run(root / run)
names, colors = table.names, table.colors
strip = set(table.ids("strip"))
if not (root / run / "class_id.npy").exists():
    sys.exit(f"{root / run}: no class_id.npy: run scripts/run_lift.py first")
cls = np.load(root / run / "class_id.npy")
if len(cls) != len(read_raw(cfg["ply"])[0]):
    sys.exit(f"{cfg['ply']} has other Gaussians than the run's labels ({len(cls):,}): the splat changed since the run")
meta_layers = []
for i, name in enumerate(names):
    n = int((cls == i).sum())
    if n == 0:
        continue
    sog, color_sog = data / f"{i}_{name}.sog", data / f"{i}_{name}_color.sog"
    if not (sog.exists() and color_sog.exists()):
        src, tmp = data / f"_tmp_{i}_{name}.ply", data / f"_tmp_{i}_{name}_color.ply"
        try:
            write_with_properties(cfg["ply"], src, {}, mask=cls == i)  # this class's rows of the source PLY
            to_sog(src, sog)
            if not color_sog.exists():
                write_recolored(src, tmp, np.tile(np.array(colors[i], np.float32), (n, 1)))
                to_sog(tmp, color_sog, sh_degree=0)
        finally:
            src.unlink(missing_ok=True); tmp.unlink(missing_ok=True)
    r, g, b = (int(255 * c) for c in colors[i])
    meta_layers.append({"id": i, "name": name, "count": n, "color": f"rgb({r},{g},{b})",
                        "file": f"{i}_{name}.sog", "color_file": f"{i}_{name}_color.sog", "strip": i in strip})
    print(f"{name}: {n:,} Gaussians, {sog.stat().st_size / 1e6:.1f} MB")

# start view: a real camera if known (street level, looking along the walk), else the origin
cams = real_cameras(cfg) if (cfg.get("sparse") or cfg.get("cameras_json")) else []
if cams:
    cam = next((c for c in cams if start_image in (c.name, Path(c.name).stem)), cams[len(cams) // 2])
    pos = cam.center
    fwd = cam.viewmat[2, :3]
    # orbit point: where the view ray meets the ground (y down frame; ground = median surface y)
    v_all, _ = read_raw(cfg["ply"])
    ys = np.asarray(v_all["y"][:: max(1, len(v_all) // 200000)], np.float64)
    height = float(np.median(ys) - pos[1])
    dist = float(np.clip(height / max(fwd[1], 0.2), 8, 300)) if height > 0 else 8.0
    start = {"position": pos.tolist(), "focus": (pos + dist * fwd).tolist()}
elif (root / "virtual" / "cameras.json").exists():  # PLY-only project: a virtual view, looking at its focus
    vc = json.loads((root / "virtual" / "cameras.json").read_text(encoding="utf-8"))
    vm = np.array(vc[len(vc) // 2]["viewmat"]); Rv, tv = vm[:3, :3], vm[:3, 3]
    pos = -Rv.T @ tv; fwd = Rv[2]
    start = {"position": pos.tolist(), "focus": (pos + 60 * fwd).tolist()}
else:
    start = {"position": [0, -1.7, -10], "focus": [0, 0, 0]}
# object counts (scripts/count_objects.py): count per class and one box per counted group
counts = {}
if (root / run / "counts.json").exists():
    for name, c in json.loads((root / run / "counts.json").read_text())["classes"].items():
        counts[name] = {"count": c["count"], "groups": c["groups"],
                        "boxes": [i["center"] + i["size"] + [i["estimate"]] for i in c["instances"]]}
(data / "layers.json").write_text(json.dumps({
    "title": cfg.get("title") or f"{Path(sys.argv[1]).stem} - {run}",
    "subtitle": "SAM 3 classes lifted to the Gaussians",
    "start": start, "layers": meta_layers, "counts": counts}, indent=1), encoding="utf-8")

tpl = Path(__file__).resolve().parents[1] / "viewer"
shutil.copytree(tpl, out, dirs_exist_ok=True)
venv_py = Path(__file__).resolve().parents[1] / ".venv" / "Scripts" / "python.exe"
(out / "serve.bat").write_text(
    f"@echo off\r\ncd /d %~dp0\r\nif exist \"{venv_py}\" (\"{venv_py}\" serve.py) else (python serve.py)\r\n")
print("viewer:", out)
