"""Feature-based camera relocalisation against the splat.

For cameras whose delivered poses are only close to the splat's training poses: render RGB +
depth from the current pose, match SIFT between the (undistorted) photo and the render, lift
the render's matched pixels to 3D with the rendered depth, and solve the photo's pose with
PnP + RANSAC. Repeat a few times. Intrinsics are kept.
"""
from __future__ import annotations

import cv2
import numpy as np

from seg.cameras import Camera
from seg.render import Splat, render_rgb

_sift = None


def _features(gray):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(6000)
    return _sift.detectAndCompute(gray, None)


def ncc(a_gray, b_gray, mask=None) -> float:
    a, b = a_gray.astype(np.float64), b_gray.astype(np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def relocalize(splat: Splat, cam: Camera, photo_bgr: np.ndarray, iters: int = 3, ratio: float = 0.75,
               reproj: float = 2.0) -> tuple[Camera, dict]:
    """photo_bgr: undistorted to cam (same size and K). Returns refined camera and stats."""
    ph_gray = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY)
    kp1, d1 = _features(ph_gray)
    K = cam.K.astype(np.float64)
    Kinv = np.linalg.inv(K)
    cur = cam
    stats = {"inliers": 0, "matches": 0, "err_px": None}
    for it in range(iters):
        rgb, alpha, depth = render_rgb(splat, cur)
        rg = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if it == 0:
            stats["ncc_before"] = ncc(ph_gray, rg, alpha > 0.9)
        kp2, d2 = _features(rg)
        if d1 is None or d2 is None or len(kp2) < 20:
            break
        m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
        good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < ratio * b.distance]
        if len(good) < 30:
            break
        A = np.float64([kp1[g.queryIdx].pt for g in good])
        B = np.float64([kp2[g.trainIdx].pt for g in good])
        u, v = np.clip(B[:, 0].astype(int), 0, cur.width - 1), np.clip(B[:, 1].astype(int), 0, cur.height - 1)
        z = depth[v, u]
        ok = (alpha[v, u] > 0.95) & np.isfinite(z) & (z > 0)
        if ok.sum() < 30:
            break
        Xc = (np.c_[B[ok], np.ones(ok.sum())] @ Kinv.T) * z[ok, None]
        Rw = cur.viewmat[:3, :3].T
        Xw = Xc @ Rw.T + cur.center  # camera -> world
        rvec, _ = cv2.Rodrigues(cur.viewmat[:3, :3])
        tvec = cur.viewmat[:3, 3].copy()
        okp, rvec, tvec, inl = cv2.solvePnPRansac(Xw, A[ok], K, None, rvec, tvec, useExtrinsicGuess=True,
                                                  iterationsCount=3000, reprojectionError=reproj,
                                                  flags=cv2.SOLVEPNP_ITERATIVE)
        if not okp or inl is None or len(inl) < 25:
            break
        Vm = np.eye(4)
        Vm[:3, :3] = cv2.Rodrigues(rvec)[0]
        Vm[:3, 3] = tvec.ravel()
        cur = Camera(cam.name, Vm, cam.K, cam.width, cam.height)
        proj, _ = cv2.projectPoints(Xw[inl.ravel()], rvec, tvec, K, None)
        stats.update(inliers=int(len(inl)), matches=int(ok.sum()),
                     err_px=float(np.median(np.linalg.norm(proj[:, 0] - A[ok][inl.ravel()], axis=1))))
    rgb, alpha, _ = render_rgb(splat, cur)
    stats["ncc_after"] = ncc(ph_gray, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), alpha > 0.9)
    stats["moved_m"] = float(np.linalg.norm(cur.center - cam.center))
    dR = cur.viewmat[:3, :3] @ cam.viewmat[:3, :3].T
    stats["rotated_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    return cur, stats
