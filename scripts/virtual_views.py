"""Views of the splat for SAM 3: generate virtual cameras, render the splat, run SAM 3 on the renders.

usage: python scripts/virtual_views.py configs/example_street.yaml --name virtual [--aerial]
       python scripts/virtual_views.py configs/example_aerial.yaml --name virtual_aerial --rig aerial --horizon 5
       python scripts/virtual_views.py configs/example_street.yaml --name campath --real-poses all --size 1920
--rig street (default): rigs on free ground cells; --aerial adds a raised ring around the scene.
--rig aerial: a drone-like grid; --horizon 5 adds 8 almost level views per position (sky, the
trees beyond the scene), in the same set (what the pipeline UI runs).
--real-poses even|odd|all renders at the real cameras themselves (position, direction, lens) at
--size long side: the "splat + camera path, no photos" case. --dry-run writes the cameras, the
map and a few renders only.
Config keys virtual_moved: {position index: [dx, dy, dz]} and virtual_removed: [position index]
shift and leave out single positions of the street or aerial rig (cameras dragged or deleted in
the pipeline UI's preview).
Score maps per prompt (seg.score_maps) in <name>/sam3/; incremental like masks_real.py: rerunning
with new prompts in the class table renders and scores only those prompts. Renders and maps of
cameras that moved since the last run are redone, and all of them when the splat is another one
than last time (<name>/splat.key).
--preview also writes render | class overlay of every 25th view to <name>/preview/: a check by
eye of what the prompts hit; no later step reads it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg import score_maps
from seg import views as V
from seg import virtual_cameras as VC
from seg.classes import load_config
from seg.images import imwrite
from seg.io_ply import read_gaussians, splat_key
from seg.preview import label_image, overlay
from seg.progress import Progress
from seg.render import Splat, render_rgb
from seg.sam3_masks import Sam3Scorer

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--name", default="virtual")
ap.add_argument("--aerial", action="store_true", help="street rig + elevated ring (ground-level captures)")
ap.add_argument("--rig", choices=["street", "aerial"], default="street", help="aerial = drone-like grid (aerial captures)")
ap.add_argument("--height", type=float, default=70.0)
ap.add_argument("--spacing", type=float, default=40.0)
ap.add_argument("--real-poses", choices=["all", "even", "odd"], help="render at the real camera poses (split as in run_lift)")
ap.add_argument("--size", type=int, default=960)
ap.add_argument("--max-pos", type=int, help="most camera positions (default: street 60, aerial 120)")
ap.add_argument("--eye", type=float, default=1.7, help="street rig: camera height above the ground (m)")
ap.add_argument("--street-spacing", type=float, default=4.0, help="street rig: least distance between positions (m)")
ap.add_argument("--down", type=float, default=40.0, help="aerial rig: oblique angle below the horizon")
ap.add_argument("--horizon", type=float, help="aerial rig: also 8 views this far below the horizon (5: almost level; sky, distant trees)")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--preview", action="store_true", help="also write render | class overlay of every 25th view to <name>/preview/")
a = ap.parse_args()
cfg, table = load_config(a.config)
vdir = Path(cfg["out"]) / a.name
for d in ("sam3", "render") + (("preview",) if a.preview else ()):
    (vdir / d).mkdir(parents=True, exist_ok=True)
g = read_gaussians(cfg["ply"])
moved = {int(k): v for k, v in (cfg.get("virtual_moved") or {}).items()}
removed = {int(k) for k in cfg.get("virtual_removed") or []}


def save_map(img: np.ndarray, grid: dict, centers: np.ndarray) -> None:
    """camera_map.png: the grid image with the camera positions in white, 6 px per cell."""
    for c in centers:
        i, j = ((c[[0, 2]] - grid["lo"]) / grid["cell"]).astype(int)
        if 0 <= i < img.shape[0] and 0 <= j < img.shape[1]:  # a position moved by hand may lie outside the map
            img[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2] = 255
    imwrite(vdir / "camera_map.png", cv2.resize(img, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))


if a.real_poses:
    cams = [c.resized(*V.work_size(c, a.size)) for c in V.real_cameras(cfg, a.real_poses)]
    cen = np.array([c.center for c in cams])
elif a.rig == "aerial":
    cams, cen, AG = VC.aerial_cameras(g["means"], g["opacities"], g["scales"], height=a.height, spacing=a.spacing,
                                      max_pos=a.max_pos or 120, size=a.size if a.size != 960 else 1440,
                                      down_deg=a.down, moved=moved, removed=removed, horizon_deg=a.horizon)
    img = np.zeros(AG["core"].shape + (3,), np.uint8)  # map: occupied cells grey, the core green
    img[AG["count"] > 0] = (90, 90, 90)
    img[AG["core"]] = (40, 160, 40)
    save_map(img, AG, cen)
    print(f"aerial rig: {int(AG['core'].sum())} core cells of {AG['cell']} m, {a.height} m above ground")
else:
    cams, cen, G = VC.street_cameras(g["means"], g["opacities"], g["scales"], eye=a.eye, spacing=a.street_spacing,
                                     max_pos=a.max_pos or 60, size=a.size, moved=moved, removed=removed)
    if a.aerial:
        cams += VC.aerial_ring(G, size=a.size)
    img = np.zeros(G["free"].shape + (3,), np.uint8)  # map: dense ground grey, blocked red, free green
    img[G["dense"]] = (90, 90, 90)
    img[G["blocked"]] = (30, 30, 140)
    img[G["free"]] = (40, 160, 40)
    save_map(img, G, cen)
    print(f"ground at height {G['g0']:.2f} (y = {-G['g0']:.2f}), free cells {int(G['free'].sum())} of {G['cell']:g} m"
          f" (ground: >= {G['min_count']} Gaussians per cell)")
if not cams:
    sys.exit("no cameras: " + ("the camera path is empty" if a.real_poses else "no place for the rig was found in this splat"))

# Renders and score maps of an earlier run are reused, except the stale ones: all of them when the
# splat is another one than last time, else those of the cameras that moved (other rig settings).
key, key_path = splat_key(g["means"]), vdir / "splat.key"
files_of = lambda name: (vdir / "sam3" / (name + ".npz"), vdir / "render" / (name + ".jpg"), vdir / "preview" / (name + ".jpg"))
if key_path.exists() and key_path.read_text() != key:
    for f in [f for d in ("sam3", "render", "preview") for f in (vdir / d).glob("*.*")]:
        f.unlink()
    print("the splat is another one than at the last run: all renders and score maps are redone")
elif (vdir / "cameras.json").exists():
    old = {c.name: c for c in V.load_virtual_cameras(vdir / "cameras.json")}
    stale = [c.name for c in cams if c.name in old and not (
        (old[c.name].width, old[c.name].height) == (c.width, c.height)
        and np.allclose(old[c.name].viewmat, c.viewmat, atol=1e-6) and np.allclose(old[c.name].K, c.K, atol=1e-6))]
    for name in stale:
        for f in files_of(name):
            f.unlink(missing_ok=True)
    if stale:
        print(f"{len(stale)} cameras moved since the last run: their renders and score maps are redone")
key_path.write_text(key)  # a folder from before the key was kept is taken to be of this splat
V.save_virtual_cameras(vdir / "cameras.json", cams)
by_hand = f" ({len(moved)} moved, {len(removed)} deleted by hand)" if (moved or removed) and not a.real_poses else ""
print(f"{len(cams)} virtual cameras at {len(cen)} positions{by_hand}")

splat = Splat(g)
del g
if a.dry_run:
    for cam in cams[:: max(1, len(cams) // 12)]:
        rgb, alpha, _ = render_rgb(splat, cam)
        imwrite(vdir / "render" / (cam.name + ".jpg"), rgb[..., ::-1], 85)
    sys.exit(0)

thr = float(cfg.get("sam3_threshold", score_maps.DEFAULT_THRESHOLD))  # maps made with another threshold are redone
todo = {}
for cam in cams:
    t = score_maps.todo(score_maps.peek(vdir / "sam3" / (cam.name + ".npz")), table.prompts, (cam.height, cam.width), thr)
    if t:
        todo[cam.name] = t
print(f"{len(todo)} of {len(cams)} views to score ({sum(len(t) for t in todo.values())} prompt runs)")
scorer = Sam3Scorer(cfg["sam3_checkpoint"], confidence=thr, tiles=cfg.get("sam3_tiles", 0), batch=cfg.get("sam3_batch", 0)) if todo else None
if scorer:
    print(f"SAM 3: {scorer.batch} prompts per pass, detection threshold {thr:g}")
t0 = time.time()
tr = 0.0
progress = Progress(len(todo), "view")
with score_maps.Writer() as writer:  # the maps are compressed and written on worker threads
    for i, cam in enumerate(c for c in cams if c.name in todo):
        t = time.time()
        rgb, alpha, _ = render_rgb(splat, cam)
        tr += time.time() - t
        path = vdir / "sam3" / (cam.name + ".npz")
        scores, _ = scorer.score(rgb, (cam.height, cam.width), todo[cam.name])
        valid = alpha >= 0.5
        prompts, scores, thrs = score_maps.merge(score_maps.load(path), todo[cam.name], scores, thr)
        writer.save(path, prompts, scores, thrs, valid=valid)
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        imwrite(vdir / "render" / (cam.name + ".jpg"), bgr, 85)
        if a.preview and i % 25 == 0:
            lab = label_image(table.class_scores({"prompts": prompts, "scores": scores}))
            lab[~valid] = 0
            imwrite(vdir / "preview" / (cam.name + ".jpg"), np.hstack([bgr, overlay(bgr, lab, table.colors)]), 80)
        progress.step()
        if i % 10 == 0 or i == len(todo) - 1:
            print(progress.line(i + 1), flush=True)
(vdir / "timing.json").write_text(json.dumps({"views": len(todo), "total_s": time.time() - t0, "render_s": tr,
                                              "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9}))
