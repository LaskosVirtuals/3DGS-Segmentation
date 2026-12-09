"""Import RealityScan cameras for a splat: frame fit, offset calibration, undistorted images.

usage: python scripts/import_realityscan.py configs/example_aerial.yaml [--check-only]
Config keys: ply, rs_csv, rs_sparse, rs_images, out, rs_long_side (default 1920).
Writes <out>/rs_import/{cameras.json, transform.json, calibration.json, check.jpg} and
<out>/images_undist/<stem>.jpg (pinhole, principal point at the centre).

1. Frame: x_ply = R x_rs + t from RealityScan's sparse cloud to the splat's surface Gaussians
   (proper axis-permutation search, then trimmed Umeyama ICP with scale; R is snapped to the
   permutation when it is within 1 deg, as exporters swap axes rather than rotate).
2. Offset: the CSV cameras and sparse.ply need not share an origin (Maunula: 20 m apart).
   A sample of cameras is relocalised against the splat (seg/relocalize.py, SIFT + PnP on
   render depth); the median camera shift is applied to all cameras, and its spread is reported.
3. Images: undistorted with RealityScan's Brown model (focal-normalised; verified on Maunula:
   0.55 px PnP error with it, 1.15 px without).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg import realityscan as RS
from seg.cameras import Camera
from seg.classes import load_config
from seg.images import imread, imwrite
from seg.io_ply import read_gaussians, read_raw
from seg.relocalize import ncc, relocalize
from seg.render import Splat, render_rgb
from seg.views import save_virtual_cameras

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--check-only", action="store_true", help="calibrate and check, do not write undistorted images")
ap.add_argument("--calib-cams", type=int, default=24)
a = ap.parse_args()
cfg, _ = load_config(a.config)
out = Path(cfg["out"]) / "rs_import"
out.mkdir(parents=True, exist_ok=True)
img_dir = Path(cfg["rs_images"])
rs_cams = RS.read_csv(cfg["rs_csv"])
if not rs_cams:
    sys.exit(f"{cfg['rs_csv']}: no cameras in the CSV")
lost = [c.name for c in rs_cams if not (img_dir / c.name).is_file()]
if lost:  # before the calibration, not at the first missing photo while undistorting
    sys.exit(f"{len(lost)} of {len(rs_cams)} photos of the CSV are not in {img_dir}, e.g. {lost[0]}")
probe = imread(img_dir / rs_cams[0].name, cv2.IMREAD_REDUCED_GRAYSCALE_2)
W0, H0 = probe.shape[1] * 2, probe.shape[0] * 2
L = int(cfg.get("rs_long_side", 1920))
k = L / max(W0, H0)
W, H = round(W0 * k), round(H0 * k)
print(f"{len(rs_cams)} cameras, images {W0}x{H0} -> working size {W}x{H}")
rng = np.random.default_rng(0)

# 1. frame fit RS -> PLY ---------------------------------------------------------------
s, _ = read_raw(cfg["rs_sparse"])
Xs = np.stack([s["x"], s["y"], s["z"]], 1).astype(np.float64)
fit = RS.fit_frame(Xs, read_raw(cfg["ply"])[0], np.array([c.C for c in rs_cams]), rng)
R, t, sc = fit["R"], fit["t"], fit["scale"]
print(f"sparse->splat fit: scale {sc:.5f}, rotation {fit['dev_deg']:.2f} deg off an axis swap, residual median {fit['residual_m']:.3f} m")


def make_cam(c: RS.RSCamera, R, t, sc) -> tuple[Camera, np.ndarray]:
    return RS.camera(c, R, t, sc, (W0, H0), (W, H))


def undistort(c: RS.RSCamera, K0, cam: Camera):
    img = imread(img_dir / c.name)
    k1, k2, k3, t1, t2 = c.dist
    m1, m2 = cv2.initUndistortRectifyMap(K0, np.array([k1, k2, t1, t2, k3]), None, cam.K, (cam.width, cam.height), cv2.CV_32FC1)
    return cv2.remap(img, m1, m2, cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


# 2. offset calibration by relocalisation ----------------------------------------------
splat = Splat(read_gaussians(cfg["ply"]))
sample = [rs_cams[i] for i in np.linspace(0, len(rs_cams) - 1, a.calib_cams).astype(int)]
deltas, rots, errs = [], [], []
for c in sample:
    cam, K0 = make_cam(c, R, t, sc)
    new, st = relocalize(splat, cam, undistort(c, K0, cam))
    if st["err_px"] is not None and st["err_px"] < 1.5 and st["inliers"] >= 100:
        deltas.append(new.center - cam.center); rots.append(st["rotated_deg"]); errs.append(st["err_px"])
    print(f"  {c.name}: inliers {st['inliers']}, err {st['err_px']}, moved {st['moved_m']:.2f} m", flush=True)
if len(deltas) < 5:
    sys.exit("offset calibration failed: fewer than 5 cameras relocalised; check the frame fit")
deltas = np.array(deltas)
offset = np.median(deltas, 0)
spread = float(np.median(np.linalg.norm(deltas - offset, axis=1)))
print(f"camera offset {offset.round(3)} m (splat frame) from {len(deltas)} cameras, spread {spread:.3f} m, "
      f"median rotation change {np.median(rots):.3f} deg, PnP error {np.median(errs):.2f} px")
t_cam = t + offset
(out / "transform.json").write_text(json.dumps({
    "note": "camera centres: x_ply = scale * R @ x_rs + t_cameras; sparse cloud: t_sparse",
    "scale": sc, "R": R.tolist(), "t_sparse": t.tolist(), "t_cameras": t_cam.tolist(),
    "rotation_convention": "R_c2w = Rz(-heading) * NADIR * Rx(pitch) * Ry(-roll)",
    "distortion": "Brown k1 k2 k3 t1 t2 on focal-normalised coordinates"}, indent=1))
(out / "calibration.json").write_text(json.dumps({
    "cameras_used": len(deltas), "offset": offset.tolist(), "spread_m": spread,
    "median_rotation_change_deg": float(np.median(rots)), "pnp_err_px": float(np.median(errs))}, indent=1))

cams = [make_cam(c, R, t_cam, sc) for c in rs_cams]
save_virtual_cameras(out / "cameras.json", [cm for cm, _ in cams])

# check image: photo | render | blend for three cameras -----------------------------------
rows, nc = [], []
for i in (len(cams) // 5, len(cams) // 2, int(np.argmax([abs(c.hpr[2]) for c in rs_cams]))):
    cam, K0 = cams[i]
    photo = undistort(rs_cams[i], K0, cam)
    rgb, alpha, _ = render_rgb(splat, cam)
    ren = np.ascontiguousarray(rgb[..., ::-1])
    nc.append(ncc(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ren, cv2.COLOR_BGR2GRAY), alpha > 0.9))
    sm = lambda x: cv2.resize(x, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    rows.append(np.hstack([sm(photo), sm(ren), sm(cv2.addWeighted(photo, 0.5, ren, 0.5, 0))]))
imwrite(out / "check.jpg", np.hstack(rows), 80)
print("render vs photo NCC:", [round(x, 3) for x in nc])
if a.check_only:
    sys.exit(0)

udir = Path(cfg["out"]) / "images_undist"
udir.mkdir(exist_ok=True)
for i, (c, (cam, K0)) in enumerate(zip(rs_cams, cams)):
    p = udir / (cam.name + ".jpg")
    if not p.exists():
        imwrite(p, undistort(c, K0, cam), 95)
    if i % 100 == 0:
        print(f"undistort {i}/{len(cams)}", flush=True)
print("done:", udir)
