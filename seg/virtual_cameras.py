"""Virtual cameras from the splat alone (test 1 / route A).

Assumes the COLMAP-style frame of a 3DGS training run: -Y is up (verified per scene by the
ground peak). Street-level rigs are placed on free ground cells of a 1 m grid (up to 3 m for
sparse aerial reconstructions, see free_ground):
ground  = a dense, thin layer of surface Gaussians at the cell's densest height near the terrain,
blocked = Gaussians 0.5..2.5 m above that ground (walls, trunks, cars, benches).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from seg.cameras import Camera

UP = np.array([0.0, -1.0, 0.0])


def look(center: np.ndarray, forward: np.ndarray, name: str, size: int, fov_deg: float,
         ref_right: np.ndarray | None = None) -> Camera:
    f = forward / np.linalg.norm(forward)
    r = np.cross(f, UP)
    if np.linalg.norm(r) < 1e-6:  # looking straight up or down
        r = ref_right
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    Vm = np.eye(4)
    Vm[:3, :3] = R
    Vm[:3, 3] = -R @ center
    fpx = size / 2 / np.tan(np.deg2rad(fov_deg) / 2)
    K = np.array([[fpx, 0, size / 2], [0, fpx, size / 2], [0, 0, 1]])
    return Camera(name, Vm, K, size, size)


def rig(center: np.ndarray, prefix: str, size: int = 960, fov: float = 90.0,
        yaws=range(0, 360, 45), pitches=(-10, 25)) -> list[Camera]:
    cams = []
    for yaw in yaws:
        h = np.array([np.cos(np.deg2rad(yaw)), 0.0, np.sin(np.deg2rad(yaw))])
        for p in pitches:
            fwd = np.cos(np.deg2rad(p)) * h + np.sin(np.deg2rad(p)) * UP
            cams.append(look(center, fwd, f"{prefix}_y{yaw:03d}_p{p:+03d}", size, fov))
    x = np.array([1.0, 0, 0])
    cams.append(look(center, UP, f"{prefix}_up", size, fov, ref_right=x))
    cams.append(look(center, -UP, f"{prefix}_down", size, fov, ref_right=-x))
    return cams


def free_ground(means, opacities, scales, cell=None, min_count=None):
    """Ground height per cell, free mask and grid geometry.

    The grid follows the splat, so coarse aerial reconstructions get a street rig too (Maunula:
    ~0.4 surface Gaussians per m2, median size 0.4 m, terrain over 25 m of height):
    - surface Gaussians: opaque and smaller than 0.3 m, or than twice the median size when larger;
    - terrain reference: aerial_grid on 8 m cells (10th percentile height, median-filtered), so the
      +-2 m ground window follows slopes instead of one global ground height;
    - cell (default) = 1 m, larger (up to 3 m) when the core has under 40 Gaussians per m2;
      min_count (default) = 20 per cell, lower (down to 4) when the core is sparser than that.
    Dense street captures (hundreds of surface Gaussians per m2) keep 1 m and 20.
    """
    size = scales.max(1)
    opaque = opacities > 0.5
    smax = max(0.3, 2.0 * float(np.median(size[opaque]))) if opaque.any() else 0.3
    surf = opaque & (size < smax)
    P = means[surf].astype(np.float64)
    h = -P[:, 1]  # height (up = -Y)
    T = aerial_grid(means, opacities, scales, cell=8.0)
    dens = float(np.median(T["count"][T["core"]])) / T["cell"] ** 2  # surface Gaussians per m2 in the core
    if cell is None:
        cell = float(np.clip(np.ceil(2 * np.sqrt(40.0 / max(dens, 1e-6))) / 2, 1.0, 3.0))
    if min_count is None:
        min_count = int(np.clip(round(dens * cell ** 2), 4, 20))

    def terrain(xz):  # local ground reference at horizontal positions xz
        tij = np.clip(np.floor((xz - T["lo"]) / T["cell"]).astype(int), 0, np.array(T["ground"].shape) - 1)
        return T["ground"][tij[:, 0], tij[:, 1]]

    lo = np.percentile(P[:, [0, 2]], 1, axis=0) - cell
    hi = np.percentile(P[:, [0, 2]], 99, axis=0) + cell
    shape = np.ceil((hi - lo) / cell).astype(int)
    ij = np.floor((P[:, [0, 2]] - lo) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij < shape).all(1)
    ij, h = ij[ok], h[ok]
    cid = ij[:, 0] * shape[1] + ij[:, 1]
    # global ground (the raised ring's height): densest 0.1 m height bin
    hist, edges = np.histogram(h, bins=np.arange(h.min(), h.max() + 0.1, 0.1))
    g0 = edges[hist.argmax()] + 0.05
    # per-cell ground: densest 0.2 m bin within +-2 m of the terrain at the cell's centre
    centres = lo + (np.stack(np.unravel_index(np.arange(shape[0] * shape[1]), shape), 1) + 0.5) * cell
    ref = terrain(centres)
    r = ref[cid]
    near = np.abs(h - r) < 2.0
    hb = np.clip(np.floor((h[near] - (r[near] - 2.0)) / 0.2).astype(int), 0, 19)
    counts = np.zeros((shape[0] * shape[1], 20), np.int32)
    np.add.at(counts, (cid[near], hb), 1)
    best = counts.argmax(1)
    dense = counts.max(1) >= min_count
    ground = np.full(shape[0] * shape[1], np.nan)
    ground[dense] = ref[dense] - 2.0 + (best[dense] + 0.5) * 0.2
    # blocked: Gaussians 0.5..2.5 m above the cell ground
    rel = h - ground[cid]
    blk = np.zeros(shape[0] * shape[1], np.int32)
    np.add.at(blk, cid[(rel > 0.5) & (rel < 2.5)], 1)
    free = dense & (blk < min_count)
    free = ndimage.binary_erosion(free.reshape(shape), iterations=1)
    return {"ground": ground.reshape(shape), "free": free, "lo": lo, "cell": cell, "g0": g0,
            "dense": dense.reshape(shape), "blocked": (blk >= min_count).reshape(shape), "min_count": min_count}


def farthest_points(xy: np.ndarray, min_dist: float, max_n: int, seed: int = 0) -> np.ndarray:
    if len(xy) == 0:  # no free ground, no core: no positions
        return np.zeros(0, int)
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(xy)))]
    d = np.linalg.norm(xy - xy[idx[0]], axis=1)
    while len(idx) < max_n:
        j = int(d.argmax())
        if d[j] < min_dist:
            break
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(xy - xy[j], axis=1))
    return np.array(idx)


def street_from_ground(G, eye=1.7, spacing=4.0, max_pos=60, size=960, moved=None, removed=None):
    """Street rigs on the free ground of `free_ground` (cheap: the UI preview moves cameras with it).

    moved: {position index: [dx, dy, dz]} shifts single positions (set by hand in the UI preview).
    The order of the positions depends on the splat alone, so an index keeps meaning the same
    spot when eye, spacing or max_pos change.
    removed: position indices left out (deleted by hand); the others keep their index and names."""
    ii, jj = np.nonzero(G["free"])
    xz = G["lo"] + (np.stack([ii, jj], 1) + 0.5) * G["cell"]
    pick = farthest_points(xz, spacing, max_pos)
    cams, centers = [], []
    for k, p in enumerate(pick):
        if removed and k in removed:
            continue
        gh = G["ground"][ii[p], jj[p]]
        c = np.array([xz[p, 0], -(gh + eye), xz[p, 1]])
        if moved and k in moved:
            c = c + np.asarray(moved[k], float)
        centers.append(c)
        cams += rig(c, f"st{k:03d}", size)
    return cams, np.array(centers)


def street_cameras(means, opacities, scales, eye=1.7, spacing=4.0, max_pos=60, size=960, moved=None, removed=None):
    G = free_ground(means, opacities, scales)
    cams, centers = street_from_ground(G, eye, spacing, max_pos, size, moved, removed)
    return cams, centers, G


def aerial_ring(G, n=16, height=25.0, down_deg=40.0, size=960, fov=60.0):
    ii, jj = np.nonzero(G["free"] | G["blocked"])
    xz = G["lo"] + (np.stack([ii, jj], 1) + 0.5) * G["cell"]
    c0 = xz.mean(0)
    radius = height / np.tan(np.deg2rad(down_deg))
    cams = []
    for k in range(n):
        a = 2 * np.pi * k / n
        pos = c0 + radius * np.array([np.cos(a), np.sin(a)])
        c = np.array([pos[0], -(G["g0"] + height), pos[1]])
        target = np.array([c0[0], -G["g0"], c0[1]])
        cams.append(look(c, target - c, f"air{k:02d}", size, fov))
    return cams


def scene_frame(means, opacities, scales):
    """Ground-level centre and horizontal extent (m) of the dense surface, for overview cameras.

    Centre = middle of the 5..95 percentile box of the surface Gaussians, ground = their 10th
    percentile height; works for street and aerial captures alike.
    """
    surf = (opacities > 0.5) & (scales.max(1) < 0.5)
    P = means[surf][:: max(1, int(surf.sum()) // 500000)].astype(np.float64)
    lo, hi = np.percentile(P[:, [0, 2]], [5, 95], axis=0)
    c = (lo + hi) / 2
    return np.array([c[0], -np.percentile(-P[:, 1], 10), c[1]]), float((hi - lo).max())


def overview_cameras(means, opacities, scales, size=1280, fov=70.0):
    """Top-down camera framing the whole scene, and an oblique from the -x/-z corner."""
    ground, extent = scene_frame(means, opacities, scales)
    d = max(30.0, 0.55 * extent / np.tan(np.deg2rad(fov) / 2))
    top = look(ground + d * UP, -UP, "top", size, fov, ref_right=np.array([1.0, 0, 0]))
    e = np.deg2rad(35)
    pos = ground + d * (np.cos(e) * np.array([-0.7071, 0.0, -0.7071]) + np.sin(e) * UP)
    return {"top": top, "oblique": look(pos, ground - pos, "oblique", size, fov)}


def aerial_grid(means, opacities, scales, cell=10.0):
    """Terrain and the densely reconstructed core on a `cell` m grid (the slow part of aerial_cameras).

    Ground per cell = 10th percentile height of the surface Gaussians in that cell (terrain
    follows, unlike free_ground's single ground level), median-filtered. Core = cells with
    >= 30 % of the median occupied-cell count, largest connected area.
    """
    surf = (opacities > 0.5) & (scales.max(1) < 0.5)
    P = means[surf].astype(np.float64)
    h = -P[:, 1]
    lo = np.percentile(P[:, [0, 2]], 0.5, axis=0)
    hi = np.percentile(P[:, [0, 2]], 99.5, axis=0)
    shape = np.ceil((hi - lo) / cell).astype(int) + 1
    ij = np.floor((P[:, [0, 2]] - lo) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij < shape).all(1)
    ij, h = ij[ok], h[ok]
    cid = ij[:, 0] * shape[1] + ij[:, 1]
    count = np.bincount(cid, minlength=shape[0] * shape[1]).reshape(shape)
    order = np.argsort(cid, kind="stable")
    cs, hs = cid[order], h[order]
    starts = np.searchsorted(cs, np.arange(shape[0] * shape[1]))
    ends = np.searchsorted(cs, np.arange(shape[0] * shape[1]), side="right")
    ground = np.full(shape[0] * shape[1], np.nan)
    for c in np.flatnonzero(ends - starts >= 10):
        ground[c] = np.percentile(hs[starts[c]:ends[c]], 10)
    ground = ground.reshape(shape)
    core = count >= 0.3 * np.median(count[count > 0])
    lab, n = ndimage.label(core)
    if n > 1:
        core = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    gfill = np.where(np.isnan(ground), np.nanmedian(ground), ground)
    ground = ndimage.median_filter(gfill, size=3)
    return {"lo": lo, "cell": cell, "core": core, "ground": ground, "count": count}


def aerial_from_grid(grid, height=70.0, spacing=40.0, max_pos=120, size=1440, fov=70.0, down_deg=40.0,
                     headings=8, moved=None, removed=None, horizon_deg=None):
    """Drone-like rig on the core of `aerial_grid` (cheap: the UI preview moves cameras with it).

    Positions: farthest-point samples over the core, `height` m above ground. Views per position:
    `headings` obliques `down_deg` below the horizon + one nadir (names get a _d<deg> suffix
    for an angle other than 40).
    moved: {position index: [dx, dy, dz]} shifts single positions, removed: indices left out,
    as in street_from_ground.
    horizon_deg: also `headings` views that far below the horizon (5: almost level) at every
    position. The obliques at 40 degrees with a 70 degree lens end 5 degrees below the horizon:
    they never show the sky or the trees beyond the core, which the horizon ring sees.
    Names get the _d<deg> suffix; left out when the angle is the obliques' (same names).
    """
    lo, cell, ground = grid["lo"], grid["cell"], grid["ground"]
    ii, jj = np.nonzero(grid["core"])
    xz = lo + (np.stack([ii, jj], 1) + 0.5) * cell
    pick = farthest_points(xz, spacing, max_pos)
    cams, centers = [], []
    x = np.array([1.0, 0, 0])
    rings = [(float(down_deg), "" if down_deg == 40 else f"_d{int(round(down_deg)):02d}")]
    if horizon_deg is not None and int(round(horizon_deg)) != int(round(down_deg)):
        rings.append((float(horizon_deg), f"_d{int(round(horizon_deg)):02d}"))
    for k, p in enumerate(pick):
        if removed and k in removed:
            continue
        c = np.array([xz[p, 0], -(ground[ii[p], jj[p]] + height), xz[p, 1]])
        if moved and k in moved:
            c = c + np.asarray(moved[k], float)
        centers.append(c)
        for n, (down, tag) in enumerate(rings):
            for yaw in np.arange(0, 360, 360 / headings):
                hdir = np.array([np.cos(np.deg2rad(yaw)), 0.0, np.sin(np.deg2rad(yaw))])
                fwd = np.cos(np.deg2rad(down)) * hdir - np.sin(np.deg2rad(down)) * UP
                cams.append(look(c, fwd, f"air{k:03d}_y{int(yaw):03d}{tag}", size, fov))
            if n == 0:  # the order of the views is kept: obliques, nadir, horizon views
                cams.append(look(c, -UP, f"air{k:03d}_nadir", size, fov, ref_right=x))
    return cams, np.array(centers)


def aerial_cameras(means, opacities, scales, cell=10.0, height=70.0, spacing=40.0, max_pos=120,
                   size=1440, fov=70.0, down_deg=40.0, headings=8, moved=None, removed=None, horizon_deg=None):
    """Drone-like virtual rig from the splat alone (route A for aerial captures):
    aerial_grid (terrain, core) + aerial_from_grid (positions and views)."""
    grid = aerial_grid(means, opacities, scales, cell)
    cams, centers = aerial_from_grid(grid, height, spacing, max_pos, size, fov, down_deg, headings, moved, removed, horizon_deg)
    return cams, centers, grid
