"""RealityScan / RealityCapture camera CSV import.

CSV columns: name, x, y, alt, heading, pitch, roll, f, px, py, k1, k2, k3, k4, t1, t2
- x, y, alt: camera centre in the RealityScan local frame (z = alt up)
- heading/pitch/roll in degrees; pitch 0 = looking straight down
- f: focal length in 35 mm equivalent (36 mm = the image's longer side)
- px, py: principal point offset as a fraction of the longer side
- k1..k3 radial, t1, t2 tangential (Brown)

The conventions below are not stated in the file; they were determined on Maunula (render
vs photo correlation, then PnP relocalisation against the splat) and are re-checked by
scripts/import_realityscan.py on every import.
"""
from __future__ import annotations

import csv
from pathlib import Path
from dataclasses import dataclass

import numpy as np


@dataclass
class RSCamera:
    name: str
    C: np.ndarray       # centre, RS frame
    hpr: np.ndarray     # heading, pitch, roll (deg)
    f35: float
    pp: np.ndarray      # px, py
    dist: np.ndarray    # k1, k2, k3, t1, t2


def read_csv(path) -> list[RSCamera]:
    out = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:  # not the system encoding: names may have ä, ö
        for r in csv.reader(fh):
            if not r or r[0].startswith("#"):
                continue
            v = [float(x) for x in r[1:16]]
            out.append(RSCamera(r[0], np.array(v[0:3]), np.array(v[3:6]), v[6], np.array(v[7:9]),
                                np.array([v[9], v[10], v[11], v[13], v[14]])))
    return out


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Nadir camera, image up = +y (north): cam-to-world columns = right (+x), down (-y), forward (-z)
_BASE = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotation(hpr) -> np.ndarray:
    """cam-to-world rotation (OpenCV camera: x right, y down, z forward).

    R = Rz(-heading) * NADIR * Rx(pitch) * Ry(-roll): heading clockwise from +y, pitch tilts the
    nadir camera up about its x axis, roll about its y axis. Chosen by render-vs-photo correlation
    and confirmed by PnP relocalisation on Maunula (0.55 px, rotation change 0.03 deg).
    """
    h, p, r = np.deg2rad(hpr)
    return _rz(-h) @ _BASE @ _rx(p) @ _ry(-r)


def intrinsics(cam: RSCamera, w: int, h: int) -> np.ndarray:
    L = max(w, h)
    fpx = cam.f35 / 36.0 * L
    cx = w / 2 + cam.pp[0] * L
    cy = h / 2 + cam.pp[1] * L
    return np.array([[fpx, 0, cx], [0, fpx, cy], [0, 0, 1]])


def fit_frame(Xs: np.ndarray, splat, centres: np.ndarray, rng) -> dict:
    """x_ply = scale * R @ x_rs + t from RealityScan's sparse cloud Xs [N, 3] to a splat's surface
    Gaussians (splat: the vertex array of seg.io_ply.read_raw; centres: the CSV camera centres).

    Proper axis-permutation search, then trimmed Umeyama ICP with scale; R is snapped to the
    permutation when it is within 1 deg (exporters swap axes rather than rotate). The CSV cameras
    and the sparse cloud need not share an origin, so t places the sparse cloud only: the camera
    offset is calibrated afterwards (scripts/import_realityscan.py). CPU only, seconds.
    Returns {R, t, scale, dev_deg, residual_m}."""
    import itertools

    from scipy.spatial import cKDTree

    Xs = np.asarray(Xs, np.float64)
    gi = np.sort(rng.choice(len(splat), min(1500000, len(splat)), replace=False))
    g = splat[gi]
    op = 1 / (1 + np.exp(-g["opacity"].astype(np.float64)))
    gs = np.exp(np.stack([g["scale_0"], g["scale_1"], g["scale_2"]], 1).astype(np.float64)).max(1)
    G = np.stack([g["x"], g["y"], g["z"]], 1)[(op > 0.5) & (gs < 0.5)].astype(np.float64)
    dxy, _ = cKDTree(np.asarray(centres)[:, :2]).query(Xs[:, :2], workers=-1)
    P = Xs[dxy < 150]
    P = P[rng.choice(len(P), min(60000, len(P)), replace=False)]
    treeG = cKDTree(G)
    cand = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (p, sgn) in enumerate(zip(perm, sg)):
                M[i, p] = sgn
            if np.linalg.det(M) < 0:
                continue
            Q = P @ M.T
            t0 = np.median(G, 0) - np.median(Q, 0)
            cand.append((np.median(treeG.query(Q + t0, workers=-1)[0]), M, t0))
    _, R, t = min(cand, key=lambda c: c[0])
    M0, sc = R.copy(), 1.0

    def umeyama(A, B):  # B ~ s R A + t
        ma, mb = A.mean(0), B.mean(0)
        U, D, Vt = np.linalg.svd((A - ma).T @ (B - mb) / len(A))
        S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        Rr = Vt.T @ S @ U.T
        ss = np.trace(np.diag(D) @ S) / (((A - ma) ** 2).sum() / len(A))
        return ss, Rr, mb - ss * Rr @ ma

    for thr in [5.0] * 5 + [2.0] * 5 + [1.0] * 10:
        d, j = treeG.query(sc * P @ R.T + t, distance_upper_bound=thr, workers=-1)
        ok = np.isfinite(d)
        sc, R, t = umeyama(P[ok], G[j[ok]])
    dev = np.degrees(np.arccos(np.clip((np.trace(M0.T @ R) - 1) / 2, -1, 1)))
    if dev < 1.0 and abs(sc - 1) < 0.005:  # exporter axis swap: keep it exact, refit t only
        R, sc = M0, 1.0
        for thr in (3, 1.5, 1, 0.7, 0.5, 0.5):
            Q = P @ R.T + t
            d, j = treeG.query(Q, distance_upper_bound=thr, workers=-1)
            ok = np.isfinite(d)
            t = t + np.median(G[j[ok]] - Q[ok], 0)
    d = treeG.query(sc * P @ R.T + t, workers=-1)[0]
    return {"R": R, "t": t, "scale": float(sc), "dev_deg": float(dev), "residual_m": float(np.median(d))}


def camera(c: RSCamera, R, t, sc: float, size0: tuple[int, int], size: tuple[int, int]):
    """(seg.cameras.Camera in the splat's frame, undistorted pinhole at size = (W, H) with the
    principal point at the centre; K0, the photo's own intrinsics at size0 = (W0, H0))."""
    from seg.cameras import Camera

    (W0, H0), (W, H) = size0, size
    K0 = intrinsics(c, W0, H0)
    f = K0[0, 0] * max(W, H) / max(W0, H0)  # the long side scaled to the working long side
    Rc = R @ rotation(c.hpr)
    Cp = sc * R @ c.C + t
    Vm = np.eye(4)
    Vm[:3, :3] = Rc.T
    Vm[:3, 3] = -Rc.T @ Cp
    return Camera(Path(c.name).stem, Vm, np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]), W, H), K0
