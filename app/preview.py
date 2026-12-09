"""3D preview of the setup page: a thinned point cloud of a splat and the cameras a run would use.

Virtual cameras come from the pipeline's own placement code (seg/virtual_cameras.py) on the whole
splat, so the preview shows exactly the positions virtual_views.py will render from. Real cameras
are the run's own (seg.views.real_cameras on the splat's config), with the photo each one took;
RealityScan cameras before their import are placed by the sparse-cloud fit alone (rs_cameras). Reading a
splat is the slow part (seconds to a minute for a large file); what the preview needs from it
(thinned points, the aerial terrain grid, the street free-ground grid) is cached in
app_data/preview_cache/ under the file's path, size and date, and the last few stay in memory.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pipeline import T  # noqa: E402  (the message texts in the language of the settings)
from seg import virtual_cameras as VC  # noqa: E402
from seg.io_ply import read_raw  # noqa: E402

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

CACHE = REPO / "app_data" / "preview_cache"
POINTS = 250_000        # points shown
SH_C0 = 0.28209479177387814
_LOCK = threading.Lock()
_MEM: dict[str, dict] = {}
AERIAL = ("lo", "cell", "core", "ground", "count")
STREET = ("ground", "free", "lo", "cell", "g0", "dense", "blocked")


GRIDS = 2  # version of the cached grids: raise it when aerial_grid or free_ground change


def _key(ply: Path) -> str:
    st = ply.stat()
    return hashlib.sha1(f"{ply.resolve()}|{st.st_size}|{st.st_mtime_ns}|{GRIDS}".encode()).hexdigest()[:20]


def _compute(ply: Path) -> dict:
    v, _ = read_raw(ply)
    names = v.dtype.names
    need = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2"]
    if any(n not in names for n in need):
        raise ValueError(T("{name} is not a Gaussian splat PLY (no opacity or scale properties)", name=ply.name))
    n = len(v)
    means = np.empty((n, 3), np.float32)
    opac = np.empty(n, np.float32)
    smax = np.empty((n, 1), np.float32)
    step = max(1, n // POINTS)
    has_dc = all(f"f_dc_{i}" in names for i in range(3))
    rgb = np.full((len(range(0, n, step)), 3), 0.6, np.float32)
    chunk = 1_000_000
    for s in range(0, n, chunk):  # whole rows in file order: one sequential pass over the file
        b = np.array(v[s:s + chunk])
        e = s + len(b)
        for k, name in enumerate("xyz"):
            means[s:e, k] = b[name]
        opac[s:e] = 1.0 / (1.0 + np.exp(-b["opacity"].astype(np.float32)))
        smax[s:e, 0] = np.exp(np.maximum(np.maximum(b["scale_0"], b["scale_1"]), b["scale_2"]).astype(np.float32))
        if has_dc:
            first = (-s) % step  # rows of this chunk that are on the global stride
            sub = b[first::step]
            j = (s + first) // step
            for k in range(3):
                rgb[j:j + len(sub), k] = 0.5 + SH_C0 * sub[f"f_dc_{k}"]
    keep = opac[::step] > 0.3
    d = {"xyz": means[::step][keep], "rgb": (np.clip(rgb[keep], 0, 1) * 255).astype(np.uint8), "n": np.int64(n),
         "idx": np.arange(0, n, step, dtype=np.int64)[keep]}
    for prefix, keys, fn in (("aerial", AERIAL, VC.aerial_grid), ("street", STREET, VC.free_ground)):
        try:  # a splat may suit only one of the rigs (no dense ground layer: no street rig)
            g = fn(means, opac, smax)
            d.update({f"{prefix}_{k}": np.asarray(g[k]) for k in keys})
        except Exception as e:
            d[f"{prefix}_error"] = np.array(str(e) or type(e).__name__)
    return d


def load(ply: str | Path) -> dict:
    ply = Path(ply)
    if not ply.is_file():
        raise ValueError(T("{path}: file not found", path=ply))
    key = _key(ply)
    with _LOCK:
        if key not in _MEM:
            f = CACHE / f"{key}.npz"
            if f.exists():
                with np.load(f) as z:
                    d = {k: z[k] for k in z.files}
            else:
                d = _compute(ply)
                CACHE.mkdir(parents=True, exist_ok=True)
                tmp = CACHE / f"{key}.part.npz"
                np.savez(tmp, **d)
                tmp.replace(f)
            while len(_MEM) >= 3:
                _MEM.pop(next(iter(_MEM)))
            _MEM[key] = d
        return _MEM[key]


def indices(ply: str | Path) -> np.ndarray:
    """The row in the splat of every point points() sends. A cache made before the rows were
    kept gets them from the opacities in the file (the same thinning as _compute), once."""
    d = load(ply)
    if "idx" not in d:
        v, _ = read_raw(ply)
        n = len(v)
        step = max(1, n // POINTS)
        op = np.asarray(v["opacity"][::step], np.float32)
        idx = np.arange(0, n, step, dtype=np.int64)[1.0 / (1.0 + np.exp(-op)) > 0.3]
        if len(idx) != len(d["xyz"]):
            raise ValueError(T("{name}: the preview cache does not match the file", name=Path(ply).name))
        with _LOCK:
            d["idx"] = idx
            f = CACHE / f"{_key(Path(ply))}.npz"
            tmp = CACHE / f"{_key(Path(ply))}.part.npz"
            np.savez(tmp, **d)
            tmp.replace(f)
    return d["idx"]


def points(ply: str | Path) -> bytes:
    """uint32 count, float32 xyz per point, uint8 rgb per point (little endian)."""
    d = load(ply)
    xyz = np.ascontiguousarray(d["xyz"], "<f4")
    return np.uint32(len(xyz)).tobytes() + xyz.tobytes() + np.ascontiguousarray(d["rgb"], np.uint8).tobytes()


def _grid(d: dict, prefix: str, keys) -> dict:
    if f"{prefix}_error" in d:
        raise ValueError(T("no aerial cameras for this splat: {why}" if prefix == "aerial" else "no street cameras for this splat: {why}",
                           why=d[f"{prefix}_error"]))
    g = {k: d[f"{prefix}_{k}"] for k in keys}
    return {k: (float(a) if a.ndim == 0 else a) for k, a in g.items()}


def virtual_cameras(ply: str | Path, v: dict, moved: dict | None = None, removed=None) -> list:
    """The cameras of the rig settings v, as scripts/virtual_views.py places them.
    moved: {position index: [dx, dy, dz]} and removed: {position index}, the changes made by hand."""
    d = load(ply)
    if v.get("rig") == "aerial":
        return VC.aerial_from_grid(_grid(d, "aerial", AERIAL), height=float(v["height"]), spacing=float(v["spacing"]),
                                   max_pos=int(v["max_pos"]), down_deg=float(v["down"]), moved=moved, removed=removed,
                                   horizon_deg=float(v.get("horizon_deg", 5.0)))[0]
    G = _grid(d, "street", STREET)
    cams = VC.street_from_ground(G, eye=float(v["eye"]), spacing=float(v["street_spacing"]),
                                 max_pos=int(v["street_max_pos"]), moved=moved, removed=removed)[0]
    if v.get("ring"):
        cams = cams + VC.aerial_ring(G)
    return cams


POSITION = re.compile(r"^(?:air|st)(\d+)_")  # a rig view's position index, from its name (the raised ring has none)
FRAME = re.compile(r"^(.*frame_\d+)")  # a real view's frame, from its name


def describe(cams: list, kind: str = "virtual", rig: bool = False, moved=(), removed=()) -> dict:
    """Cameras for the page: flat [cx, cy, cz, fx, fy, fz] per view, and the positions they stand at.

    rig (virtual cameras): the positions that can be dragged or deleted on the page are "pos"
    ([x, y, z] each) with their position index in "pos_id"; "cam_pos" = the entry of "pos" each
    view belongs to (-1: none, the raised ring), "moved" = the entries of "pos" shifted by hand,
    "removed" = how many positions are deleted. "centers" are the positions that stay put.
    Real cameras: every place a photo was taken from is an entry of "pos" (the cube faces of one
    frame share one), in the order of the run, and "locked": they can be picked, not moved."""
    cen = np.array([c.center for c in cams]) if cams else np.zeros((0, 3))
    fwd = np.array([c.viewmat[2, :3] for c in cams]) if cams else np.zeros((0, 3))
    d = {"kind": kind, "views": len(cams), "cams": np.round(np.hstack([cen, fwd]), 3).ravel().tolist(),
         "names": [c.name for c in cams] if rig or kind == "real" else []}
    rest, n_pos = cen, 0
    if rig:
        ids = [int(m[1]) if (m := POSITION.match(c.name)) else -1 for c in cams]
        order = list(dict.fromkeys(k for k in ids if k >= 0))
        at = {k: i for i, k in enumerate(order)}
        first = {}
        for j, k in enumerate(ids):
            first.setdefault(k, cen[j])
        pos = np.array([first[k] for k in order]) if order else np.zeros((0, 3))
        rest = cen[[k < 0 for k in ids]] if len(cen) else cen
        n_pos = len(order)
        d.update(pos=np.round(pos, 3).ravel().tolist(), pos_id=order, cam_pos=[at.get(k, -1) for k in ids],
                 moved=sorted(at[int(k)] for k in moved if int(k) in at), removed=len(set(int(k) for k in removed)))
    elif kind == "real":
        # one position per frame (the cube faces of a 360 frame, named up to "frame_<n>" alike,
        # as seg.views splits them), else per centre to the cm; in the order first met
        frame = [m[1] if (m := FRAME.match(c.name)) else None for c in cams]
        keys = frame if all(frame) else [tuple(np.round(c, 2)) for c in cen]
        at: dict = {}
        cam_pos = [at.setdefault(k, len(at)) for k in keys]
        pos = np.zeros((len(at), 3))
        if len(at):
            np.add.at(pos, cam_pos, cen)
            pos /= np.bincount(cam_pos, minlength=len(at))[:, None]
        rest, n_pos = np.zeros((0, 3)), len(at)
        d.update(pos=np.round(pos, 3).ravel().tolist(), pos_id=list(range(n_pos)), cam_pos=cam_pos,
                 moved=[], removed=0, locked=True)
    fixed = np.unique(np.round(rest, 2), axis=0) if len(rest) else np.zeros((0, 3))
    d.update(centers=np.round(fixed, 3).ravel().tolist(), positions=int(len(fixed)) + n_pos)
    return d


# ---------------------------------------------------------------------------------- real cameras

def _stamp(path) -> str:
    """Path, size and date of a file or folder (empty: not there): what a cached result was made from."""
    p = Path(path) if path else None
    if not p or not p.exists():
        return f"{path}|-"
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def rs_fit(cfg: dict) -> dict:
    """The sparse-cloud fit of a RealityScan import (seg.realityscan.fit_frame, as
    scripts/import_realityscan.py makes it) and the photos' size, cached in preview_cache/.
    Never written under rs_import/: a cameras.json there means the import was made."""
    from seg import realityscan as RS
    from seg.images import imread
    import cv2

    for k in ("rs_csv", "rs_sparse", "rs_images"):
        if not cfg.get(k) or not Path(cfg[k]).exists():
            raise ValueError(T("the RealityScan cameras need the camera CSV, the sparse point cloud and the photos"))
    key = hashlib.sha1("|".join([_key(Path(cfg["ply"])), _stamp(cfg["rs_csv"]), _stamp(cfg["rs_sparse"])]).encode()).hexdigest()[:20]
    f = CACHE / f"rs_{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    cams = RS.read_csv(cfg["rs_csv"])
    if not cams:
        raise ValueError(T("{path}: no cameras in the CSV", path=Path(cfg["rs_csv"]).name))
    first = next((Path(cfg["rs_images"]) / c.name for c in cams if (Path(cfg["rs_images"]) / c.name).is_file()), None)
    if first is None:
        raise ValueError(T("none of the photos of the camera CSV are in {path}", path=cfg["rs_images"]))
    probe = imread(first, cv2.IMREAD_REDUCED_GRAYSCALE_2)
    s, _ = read_raw(cfg["rs_sparse"])
    fit = RS.fit_frame(np.stack([s["x"], s["y"], s["z"]], 1), read_raw(cfg["ply"])[0], np.array([c.C for c in cams]),
                       np.random.default_rng(0))  # the import's own seed: the same fit
    d = {"R": fit["R"].tolist(), "t": np.asarray(fit["t"]).tolist(), "scale": fit["scale"],
         "size0": [probe.shape[1] * 2, probe.shape[0] * 2]}
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d), encoding="utf-8")
    return d


def rs_cameras(cfg: dict) -> tuple[list, list]:
    """(cameras, photo paths) of a RealityScan CSV before its import: placed by the sparse-cloud fit
    alone, so they lack the camera offset the import calibrates (Maunula: about 20 m)."""
    from seg import realityscan as RS

    fit = rs_fit(cfg)
    W0, H0 = fit["size0"]
    k = int(cfg.get("rs_long_side", 1920)) / max(W0, H0)
    R, t = np.array(fit["R"]), np.array(fit["t"])
    rs = sorted(RS.read_csv(cfg["rs_csv"]), key=lambda c: Path(c.name).stem)  # the import's names: the stems
    cams = [RS.camera(c, R, t, fit["scale"], (W0, H0), (round(W0 * k), round(H0 * k)))[0] for c in rs]
    return cams, [Path(cfg["rs_images"]) / c.name for c in rs]


_REAL: dict[str, dict] = {}


def real_set(cfg: dict, mode: str) -> dict:
    """The real cameras of a splat's run: {cams, photos (path per camera, or None: a camera path
    without photos), approx (RealityScan cameras not imported yet)}. In the order of the run
    (seg.views.real_cameras: by name), so the preview's positions follow the route.
    Kept in memory while the files they come from stay the same."""
    from seg.views import image_path, real_cameras

    imported = bool(cfg.get("cameras_json")) and Path(cfg["cameras_json"]).is_file()
    sparse = Path(cfg["sparse"]) if cfg.get("sparse") else None
    key = "|".join([mode, str(cfg.get("rs_long_side", "")), _stamp(cfg.get("cameras_json")), _stamp(cfg.get("rs_csv")),
                    _stamp(cfg.get("rs_sparse")), *(_stamp(sparse / f"images.{e}") for e in ("bin", "txt") if sparse),
                    str(cfg.get("images")), _stamp(cfg["ply"])])
    with _LOCK:
        if key in _REAL:
            return _REAL[key]
    if mode == "photos_rs" and not imported:
        cams, photos = rs_cameras(cfg)
        d = {"cams": cams, "photos": photos, "approx": True}
    else:
        cams = real_cameras(cfg)
        photos = [image_path(cfg, c) for c in cams] if mode in ("photos_rs", "photos_colmap") else None
        d = {"cams": cams, "photos": photos, "approx": False}
        if mode == "photos_rs":  # the photo taken, while the import has not undistorted it yet
            orig = {Path(n).stem: Path(cfg["rs_images"]) / n for n in _csv_names(cfg["rs_csv"])}
            d["taken"] = [orig.get(c.name) for c in cams]
    with _LOCK:
        while len(_REAL) >= 4:
            _REAL.pop(next(iter(_REAL)))
        _REAL[key] = d
    return d


def photo(rs: dict, k: int):
    """The photo of camera k of a real_set (None: a camera path without photos). An imported
    RealityScan camera whose undistorted photo is not written yet (the import is still running)
    shows the photo taken; looked at on every request, so the undistorted one follows."""
    if rs["photos"] is None:
        return None
    p = rs["photos"][k]
    if rs.get("taken") and rs["taken"][k] is not None and not Path(p).is_file():
        return rs["taken"][k]
    return p


def _csv_names(path) -> list[str]:
    from seg import realityscan as RS
    return [c.name for c in RS.read_csv(path)] if path and Path(path).is_file() else []


def photo_jpeg(path, long_side: int) -> bytes:
    """A camera's photo as a JPEG with the long side at most long_side px."""
    import cv2
    from seg.images import imread

    if not Path(path).is_file():
        raise ValueError(T("{path}: file not found", path=path))
    img = imread(path)
    s = long_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise ValueError(T("the image could not be encoded"))
    return jpg.tobytes()
