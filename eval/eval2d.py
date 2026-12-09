"""2D evaluation on held-out real views, same reference for every run.

Reference = SAM 3 label of the photo (argmax class, only pixels whose best score >= --ref-min,
person-mask pixels ignored). Prediction = argmax of the rendered one-hot labels of the
Gaussians (pixels with render alpha < 0.5 ignored; 'unknown' counts as a miss).

usage: python eval/eval2d.py configs/example_street.yaml --runs t2_even t1_virtual --split odd
The reference uses the config's class table; every run must have the same class names.
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import for_run, load_config
from seg.images import imread, imwrite
from seg.io_ply import read_gaussians
from seg.render import Splat, render_features
from seg.preview import label_image, overlay
from seg import views as V

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--split", default="odd"); ap.add_argument("--every", type=int, default=2)
ap.add_argument("--size", type=int, default=960); ap.add_argument("--ref-min", type=int, default=128)
ap.add_argument("--out-name", default="eval2d")
a = ap.parse_args()
cfg, table = load_config(a.config); root = Path(cfg["out"])
names = table.names
for r in a.runs:
    if for_run(root / r).names != names:
        sys.exit(f"run {r} has classes {for_run(root / r).names[1:]}, the config {names[1:]}")
out = root / a.out_name; (out / "examples").mkdir(parents=True, exist_ok=True)
splat = Splat(read_gaussians(cfg["ply"]))
cams = V.real_cameras(cfg, a.split)[:: a.every]
onehots = {}
for r in a.runs:
    cls = torch.from_numpy(np.load(root / r / "class_id.npy").astype(np.int64)).cuda()
    onehots[r] = torch.nn.functional.one_hot(cls, len(names)).float()
K = len(names)
conf = {r: np.zeros((K, K), np.int64) for r in a.runs}  # [reference, prediction]
lut = None
for i, (cam, scores, valid) in enumerate(V.real_views(cfg, cams, a.size, table)):
    ref = label_image(scores, a.ref_min)
    keep = ref > 0
    if valid is not None:
        keep &= valid
    row = []
    for r in a.runs:
        img, alpha = render_features(splat, cam, onehots[r])
        pred = img.argmax(-1).cpu().numpy()
        m = keep & (alpha.cpu().numpy() >= 0.5)
        conf[r] += np.bincount(ref[m] * K + pred[m], minlength=K * K).reshape(K, K)
        if i % 40 == 0:
            row.append(pred)
    if i % 40 == 0:
        photo = cv2.resize(imread(V.image_path(cfg, cam)), (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        tiles = [photo, overlay(photo, ref, table.colors, 0.7)] + [overlay(photo, p, table.colors, 0.7) for p in row]
        imwrite(out / "examples" / (Path(cam.name).stem + ".jpg"),
                cv2.resize(np.hstack(tiles), (round(480 * cam.width / cam.height) * len(tiles), 480)), 80)

res = {"views": len(cams), "split": a.split, "ref_min": a.ref_min, "columns": "photo | SAM 3 reference | " + " | ".join(a.runs), "runs": {}}
for r in a.runs:
    c = conf[r]; iou = {}
    for k in range(1, K):
        tp = c[k, k]; fn = c[k].sum() - tp; fp = c[1:, k].sum() - tp
        iou[names[k]] = float(tp / max(tp + fn + fp, 1))
    res["runs"][r] = {"iou": iou, "miou": float(np.mean(list(iou.values()))),
                      "pixel_acc": float(np.trace(c[1:, 1:]) / max(c[1:].sum(), 1)),
                      "unknown_rate": float(c[1:, 0].sum() / max(c[1:].sum(), 1)),
                      "confusion_ref_x_pred": c.tolist()}
print(json.dumps({r: {k: v for k, v in d.items() if k != "confusion_ref_x_pred"} for r, d in res["runs"].items()}, indent=1))
(out / "results.json").write_text(json.dumps(res, indent=1))
