"""Qualitative overview renders: RGB, label colours per run, and the scene without the
classes marked `strip` (default vegetation and vehicles), from a top-down and an oblique
virtual camera. Classes marked `sky` are hidden in every render (they would cover the scene).

usage: python eval/overview.py configs/example_street.yaml t2_all t1_virtual
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg import virtual_cameras as VC
from seg.classes import for_run, load_config
from seg.images import imwrite
from seg.io_ply import read_gaussians
from seg.render import Splat, render_features, render_rgb

cfg, _ = load_config(sys.argv[1])
runs = sys.argv[2:]
root = Path(cfg["out"])
out = root / "overview"
out.mkdir(exist_ok=True)
g = read_gaussians(cfg["ply"])
cams = VC.overview_cameras(g["means"], g["opacities"], g["scales"])
splat = Splat(g)
tables = {r: for_run(root / r) for r in runs}
base_opac = splat.opacities.clone()
for view, cam in cams.items():
    tiles, labels = [], ["RGB (sky hidden)"]
    sky0 = torch.from_numpy(np.isin(np.load(root / runs[0] / "class_id.npy"), tables[runs[0]].ids("sky"))).cuda()
    splat.opacities = torch.where(sky0, 0.0, base_opac)  # sky by the first run's labels
    rgb, _, _ = render_rgb(splat, cam)
    splat.opacities = base_opac
    tiles.append(rgb[..., ::-1])
    for r in runs:
        T = tables[r]
        cls = torch.from_numpy(np.load(root / r / "class_id.npy").astype(np.int64)).cuda()
        sky = torch.isin(cls, torch.tensor(T.ids("sky"), dtype=torch.int64, device="cuda"))
        splat.opacities = torch.where(sky, 0.0, base_opac)  # sky Gaussians would hide the scene from above
        img, _ = render_features(splat, cam, torch.tensor(T.colors, dtype=torch.float32, device="cuda")[cls])
        tiles.append((img.clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8))
        labels.append(f"{r} labels")
        if T.ids("strip"):
            strip = torch.isin(cls, torch.tensor(T.ids("strip"), dtype=torch.int64, device="cuda"))
            splat.opacities = torch.where(strip | sky, 0.0, base_opac)
            img, _, _ = render_rgb(splat, cam)
            tiles.append(img[..., ::-1])
            labels.append(f"{r} " + T.strip_name().replace("_", " "))
        splat.opacities = base_opac
    tiles = [np.ascontiguousarray(t) for t in tiles]
    for t, l in zip(tiles, labels):
        cv2.putText(t, l, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    imwrite(out / f"{view}_{'_vs_'.join(runs)}.jpg", np.hstack([cv2.resize(t, (640, 640)) for t in tiles]), 85)
T = tables[runs[0]]
cw = max(200, 70 + max(cv2.getTextSize(n, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] for n in T.names))  # cell width
legend = np.full((60, cw * len(T.colors), 3), 255, np.uint8)
for i, (c, n) in enumerate(zip(T.colors, T.names)):
    legend[:, cw * i:cw * i + 40] = (np.array(c[::-1]) * 255).astype(np.uint8)
    cv2.putText(legend, n, (cw * i + 48, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
imwrite(out / "legend.png", legend)
print("written", out)
