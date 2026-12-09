"""Export a lift run's labels as the files a user picks (the pipeline UI's export step).

usage: python scripts/export_run.py configs/example_aerial.yaml t2_all_m3 --dest D:/exports/my_area
         [--embedded] [--classes vehicle building] [--without vegetation vehicle] [--prefix maunula]
--embedded  <prefix>_labels.ply: every Gaussian, with class_id and class_conf appended
--classes   <prefix>_<class>.ply: one file per listed class
--without   <prefix>_without_<a>_<b>.ply: every Gaussian except the listed classes
Every file is the config's source PLY (rows unchanged) with class_id and class_conf appended, from
<out>/<run>/class_id.npy and class_conf.npy (scripts/run_lift.py).
Writes <dest>/<prefix>_export.json with what was written (several splats can share a folder).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import for_run, load_config
from seg.io_ply import read_raw, write_with_properties

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("run"); ap.add_argument("--dest", required=True)
ap.add_argument("--embedded", action="store_true"); ap.add_argument("--classes", nargs="*", default=[])
ap.add_argument("--without", nargs="*", default=[]); ap.add_argument("--prefix")
a = ap.parse_args()
cfg, _ = load_config(a.config)
run = Path(cfg["out"]) / a.run
src = cfg["ply"]
if not (run / "class_id.npy").exists() or not (run / "class_conf.npy").exists():
    sys.exit(f"{run}: no class_id.npy and class_conf.npy: run scripts/run_lift.py first")
cls, conf = np.load(run / "class_id.npy"), np.load(run / "class_conf.npy")
if len(cls) != len(read_raw(src)[0]):
    sys.exit(f"{src} has other Gaussians than the run's labels ({len(cls):,}): the splat changed since the run")
extra = {"class_id": cls.astype(np.uint8), "class_conf": conf.astype(np.float32)}
table = for_run(run); names = table.names
bad = [c for c in a.classes + a.without if c not in names]
if bad:
    sys.exit(f"unknown classes {bad}; this run has {names}")
if not (a.embedded or a.classes or a.without):
    sys.exit("nothing to export: give --embedded, --classes or --without")
dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
prefix = a.prefix or a.run
written = []


def done(path, n):
    written.append({"file": path.name, "gaussians": int(n), "mb": round(path.stat().st_size / 1e6, 1)})
    print(f"{path.name}: {n:,} Gaussians", flush=True)


if a.embedded:
    p = dest / f"{prefix}_labels.ply"; write_with_properties(src, p, extra); done(p, len(cls))
for c in a.classes:
    m = cls == names.index(c)
    p = dest / f"{prefix}_{c}.ply"; write_with_properties(src, p, extra, mask=m); done(p, m.sum())
if a.without:
    m = ~np.isin(cls, [names.index(c) for c in a.without])
    p = dest / f"{prefix}_without_{'_'.join(a.without)}.ply"; write_with_properties(src, p, extra, mask=m); done(p, m.sum())
(dest / f"{prefix}_export.json").write_text(json.dumps({"run": str(run), "classes": table.names, "files": written}, indent=1))
print("exported to", dest)
