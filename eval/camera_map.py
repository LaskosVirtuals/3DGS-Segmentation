"""Top-down label render with the camera positions of each view set drawn on it.

usage: python eval/camera_map.py configs/example_street.yaml t2_all --sets virtual
       python eval/camera_map.py configs/example_aerial.yaml t2_all --sets virtual_aerial
Red = real cameras (test 2; a path for video frames, dots for photos), then one colour per
virtual view set (white, cyan, ...). Positions outside the frame are drawn as rings at the edge;
a small "air*" set (Kuuro's elevated ring) is yellow.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg import views as V
from seg import virtual_cameras as VC
from seg.classes import for_run, load_config
from seg.images import imwrite
from seg.io_ply import read_gaussians
from seg.render import Splat, render_features

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("run")
ap.add_argument("--sets", nargs="*", default=["virtual"])
a = ap.parse_args()
cfg, _ = load_config(a.config); root = Path(cfg["out"])
T = for_run(root / a.run)
g = read_gaussians(cfg["ply"])
size = 1600
cam = VC.overview_cameras(g["means"], g["opacities"], g["scales"], size=size)["top"]
splat = Splat(g)
cls = torch.from_numpy(np.load(root / a.run / "class_id.npy").astype(np.int64)).cuda()
splat.opacities = torch.where(torch.isin(cls, torch.tensor(T.ids("sky"), dtype=torch.int64, device="cuda")), 0.0, splat.opacities)
img, _ = render_features(splat, cam, torch.tensor(T.colors, dtype=torch.float32, device="cuda")[cls])
img = np.ascontiguousarray((img.clamp(0, 1).cpu().numpy()[..., ::-1] * 255 * 0.6).astype(np.uint8))


def px(P):
    Xc = P @ cam.viewmat[:3, :3].T + cam.viewmat[:3, 3]
    uv = Xc[:, :2] / Xc[:, 2:3] * cam.K[0, 0] + cam.K[:2, 2]
    return uv.round().astype(int)


legend = []
real = V.real_cameras(cfg, "all")
red = (40, 40, 230)
if all("frame_" in c.name for c in real):  # video: one path through the frame centres
    first = {}
    for c in real:
        first.setdefault(V.frame_number(c.name), c.center)
    cv2.polylines(img, [px(np.array([first[k] for k in sorted(first)])).reshape(-1, 1, 2)], False, red, 3)
    legend.append(("real camera path (test 2)", red))
else:
    for u, v in px(np.array([c.center for c in real])):
        cv2.circle(img, (int(u), int(v)), 4, red, -1)
    legend.append((f"real cameras (test 2), {len(real)}", red))
palette = [(255, 255, 255), (255, 220, 0), (200, 120, 255), (120, 255, 120)]
for si, name in enumerate(a.sets):
    col = palette[si % len(palette)]
    pos = {}
    for c in V.load_virtual_cameras(root / name / "cameras.json"):
        pos.setdefault(c.name.split("_")[0], c.center)
    out_n = 0
    for k, p in pos.items():
        u, v = px(p[None])[0]
        inside = 0 <= u < size and 0 <= v < size
        out_n += not inside
        cv2.circle(img, (int(np.clip(u, 8, size - 8)), int(np.clip(v, 8, size - 8))), 9,
                   (0, 230, 255) if k.startswith("air") and len(pos) <= 32 else col, 2 if si or not inside else -1)
    legend.append((f"{name}: {len(pos)} positions" + (f", {out_n} outside (ring at edge)" if out_n else ""), col))
for i, (t, col) in enumerate(legend):
    cv2.circle(img, (30, 40 + 40 * i), 10, col, -1)
    cv2.putText(img, t, (50, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
(root / "overview").mkdir(exist_ok=True)
imwrite(root / "overview" / "camera_positions.jpg", img, 85)
print("written", root / "overview" / "camera_positions.jpg")
