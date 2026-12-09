"""Count objects of countable classes (cars, buildings, trees, ...) in a lift run.

usage: python scripts/count_objects.py configs/example_aerial.yaml t2_all_m3 [--classes vehicle building]
Instances = connected groups of a class's Gaussians: centres of the opaque, not-huge Gaussians
are binned into voxels, voxels touching (26-neighbourhood) form one object, and objects too
small to be real are dropped. Touching objects (cars parked bumper to bumper, terraced houses)
merge into one group; for vehicles a car-height group (<= 2.5 m) is split into an estimate from
its shape: the footprint's min-area rectangle holds rows x columns of cars (2.3 x 4.7 m each, as
measured on single cars here, voxel padding included), in the orientation that fits the
rectangle's sides best, and at most footprint area / 8 m2 (an L-shaped or diagonal group does not
fill its rectangle). Two cars side by side (about 4.6 x 4.8 m, 13 m2) count as 2; the earlier
area-only rule (9 m2 per car, from 14.4 m2) counted them as 1. Hand-checked on top-down crops of
the 15 largest Maunula groups. Tall machines are never split. Sizes are in scene units, assumed
metres (RealityScan exports are).
Frame: COLMAP style, -Y up, ground plane = X-Z.
Writes <out>/<run>/counts.json (an instance_id.npy from an earlier version is deleted: nothing read it).
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import for_run, load_config
from seg.io_ply import read_gaussians

# per class kind: voxel size, min Gaussians, min footprint (m2), max height (m), one-object footprint (m2)
KINDS = {
    "vehicle": {"voxel": 0.3, "min_gaussians": 40, "min_area": 1.5, "max_height": 5.0, "unit_area": 8.0, "split_max_height": 2.5,
                "unit_size": (2.3, 4.7)},
    "building": {"voxel": 1.0, "min_gaussians": 300, "min_area": 15.0, "max_height": None, "unit_area": None},
    "tree": {"voxel": 0.5, "min_gaussians": 150, "min_area": 2.0, "max_height": None, "unit_area": None},
    "other": {"voxel": 0.5, "min_gaussians": 50, "min_area": 0.5, "max_height": None, "unit_area": None},
}
WORDS = {"vehicle": ("vehicle", "car", "bus", "truck", "van"), "building": ("building", "house"), "tree": ("tree",)}


def kind_of(name: str) -> str:
    n = name.lower()
    return next((k for k, words in WORDS.items() if any(w in n for w in words)), "other")


def shape_estimate(cells_xz: np.ndarray, voxel: float, area: float, unit_size: tuple, unit_area: float) -> tuple[int, list]:
    """Objects in a group from its footprint: rows x columns in the min-area rectangle, capped by area."""
    (_, _), (w, h), _ = cv2.minAreaRect(((cells_xz + 0.5) * voxel).astype(np.float32))
    a, b = sorted((w + voxel, h + voxel))
    W, L = unit_size
    best = None
    for ua, ub in ((W, L), (L, W)):  # cars across the short side, or along it
        na, nb = max(1, round(a / ua)), max(1, round(b / ub))
        miss = abs(a - na * ua) + abs(b - nb * ub)
        if best is None or miss < best[0]:
            best = (miss, na * nb)
    return max(1, min(best[1], round(area / unit_area))), [round(float(a), 2), round(float(b), 2)]


def voxel_components(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique voxels and their component label; voxels sharing a face, edge or corner connect."""
    uniq, inv = np.unique(cells, axis=0, return_inverse=True)
    lo = uniq.min(0)
    u = (uniq - lo).astype(np.int64)
    dims = u.max(0) + 3
    key = lambda a: (a[:, 0] * dims[1] + a[:, 1]) * dims[2] + a[:, 2]
    k = key(u + 1)
    order = np.argsort(k); ks = k[order]
    rows, cols = [], []
    for d in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3):
        if (d == 0).all():
            continue
        nk = key(u + 1 + d)
        pos = np.searchsorted(ks, nk); pos[pos >= len(ks)] = 0
        hit = ks[pos] == nk
        rows.append(np.flatnonzero(hit)); cols.append(order[pos[hit]])
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(len(uniq), len(uniq)))
    _, lab = connected_components(g, directed=False)
    return lab, inv.ravel()


ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("run"); ap.add_argument("--classes", nargs="*")
ap.add_argument("--min-opacity", type=float, default=0.3)
a = ap.parse_args()
cfg, _ = load_config(a.config)
run = Path(cfg["out"]) / a.run
table = for_run(run); names = table.names
want = a.classes if a.classes is not None else [n for n in names[1:] if kind_of(n) != "other" and kind_of(n) != "tree"]
bad = [c for c in want if c not in names]
if bad:
    sys.exit(f"unknown classes {bad}; this run has {names[1:]}")
cls = np.load(run / "class_id.npy")
g = read_gaussians(cfg["ply"])
means, op, size = g["means"], g["opacities"].ravel(), g["scales"].max(1)
out, next_id = {}, 0
for name in want:
    k = kind_of(name); P = KINDS[k]
    sel = np.flatnonzero((cls == names.index(name)) & (op >= a.min_opacity) & (size < 4 * P["voxel"]))
    res = {"kind": k, "params": P, "count": 0, "groups": 0, "instances": []}
    if len(sel):
        lab_v, inv = voxel_components(np.floor(means[sel] / P["voxel"]).astype(np.int64))
        lab = lab_v[inv]
        # visit groups in map order (50 m bands along Z, then X) so the viewer's next/previous moves across the map
        comps = np.unique(lab)
        c_xz = np.array([means[sel[lab == comp]][:, [0, 2]].mean(0) for comp in comps]) if len(comps) else np.zeros((0, 2))
        for comp in comps[np.lexsort((c_xz[:, 0], np.floor(c_xz[:, 1] / 50)))]:
            idx = sel[lab == comp]
            if len(idx) < P["min_gaussians"]:
                continue
            X = means[idx]
            lo, hi = np.percentile(X, 2, 0), np.percentile(X, 98, 0)  # robust box: ignore stray Gaussians
            height = float(hi[1] - lo[1])
            inside = X[((X >= lo) & (X <= hi)).all(1)]
            cells_xz = np.unique(np.floor(inside[:, [0, 2]] / P["voxel"]).astype(np.int64), axis=0)
            area = len(np.unique(np.floor(X[:, [0, 2]] / P["voxel"]).astype(np.int64), axis=0)) * P["voxel"] ** 2
            if area < P["min_area"] or (P["max_height"] and height > P["max_height"]):
                continue
            # only car-height groups are split: a truck, bus or excavator arm is one large vehicle
            n, rect = 1, None
            if P["unit_area"] and height <= P.get("split_max_height", np.inf) and len(cells_xz) >= 3:
                n, rect = shape_estimate(cells_xz, P["voxel"], area, P["unit_size"], P["unit_area"])
            res["instances"].append({"id": next_id, "estimate": n, "gaussians": int(len(idx)),
                                     "center": ((lo + hi) / 2).round(3).tolist(), "size": (hi - lo).round(3).tolist(),
                                     "footprint_m2": round(float(area), 1), "rect_m": rect})
            next_id += 1
        res["groups"] = len(res["instances"]); res["count"] = int(sum(i["estimate"] for i in res["instances"]))
    out[name] = res
    merged = sum(1 for i in res["instances"] if i["estimate"] > 1)
    print(f"{name}: {res['count']} ({res['groups']} groups" + (f", {merged} split by shape" if merged else "") + ")", flush=True)
(run / "instance_id.npy").unlink(missing_ok=True)
(run / "counts.json").write_text(json.dumps({"min_opacity": a.min_opacity, "classes": out}, indent=1))
