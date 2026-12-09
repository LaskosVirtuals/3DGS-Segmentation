"""SAM 3 per-prompt score maps for the real training images (test 2 and the evaluation reference).

usage: python scripts/masks_real.py configs/example_street.yaml [--limit N] [--size 960]  (size = long side)
Writes <out>/sam3_real/<image stem>.npz (seg.score_maps) and counts.json.
Resumable and incremental: an image is scored only for the prompts of the class table that its
file does not hold yet, so adding a prompt to a config costs one SAM 3 prompt per image.
--preview also writes photo | class overlay of every 50th image (with --limit: of every image) to
sam3_real/preview/: a check by eye of what the prompts hit; no later step reads it.
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg import score_maps
from seg.classes import load_config
from seg.images import imread, imwrite
from seg.views import image_path, real_cameras, work_size
from seg.sam3_masks import Sam3Scorer
from seg.preview import label_image, overlay
from seg.progress import Progress

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("--limit", type=int); ap.add_argument("--size", type=int, default=960)
ap.add_argument("--preview", action="store_true", help="also write photo | class overlay of every 50th image to sam3_real/preview/")
a = ap.parse_args()
cfg, table = load_config(a.config)
out = Path(cfg["out"]) / "sam3_real"; (out / "preview" if a.preview else out).mkdir(parents=True, exist_ok=True)
cams = {c.name: c for c in real_cameras(cfg)}
names = sorted(cams)
if not names:
    sys.exit("the camera path has no cameras")
lost = [n for n in names if not image_path(cfg, cams[n]).is_file()]
if lost:  # before SAM 3 is loaded, not at the first missing photo in the middle of the run
    sys.exit(f"{len(lost)} of {len(names)} photos of the camera path are not in {cfg['images']}, e.g. {lost[0]}")
if a.limit:
    names = names[:: max(1, len(names) // a.limit)][: a.limit]
counts_path = out / "counts.json"
counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
wanted = table.prompts
thr = float(cfg.get("sam3_threshold", score_maps.DEFAULT_THRESHOLD))  # maps made with another threshold are redone
todo = {}
for n in names:
    t = score_maps.todo(score_maps.peek(out / (Path(n).stem + ".npz")), wanted, work_size(cams[n], a.size)[::-1], thr)
    if t:
        todo[n] = t
n_prompts = sum(len(t) for t in todo.values())
print(f"{len(names)} images, {len(todo)} to do ({n_prompts} prompt runs; table: {len(wanted)} prompts, "
      f"{len(table.names) - 1} classes)")
if not todo:
    sys.exit(0)
t0 = time.time(); scorer = Sam3Scorer(cfg["sam3_checkpoint"], confidence=thr, tiles=cfg.get("sam3_tiles", 0), batch=cfg.get("sam3_batch", 0))
print(f"SAM 3 loaded in {time.time()-t0:.0f} s, {scorer.batch} prompts per pass, detection threshold {thr:g}")
progress = Progress(len(todo), "image")
with score_maps.Writer() as writer:  # the maps are compressed and written on worker threads
    for i, (name, prompts) in enumerate(todo.items()):
        path = out / (Path(name).stem + ".npz")
        bgr = imread(image_path(cfg, cams[name]))
        w, h = work_size(cams[name], a.size)
        scores, c = scorer.score(bgr[..., ::-1].copy(), (h, w), prompts)
        all_prompts, all_scores, all_thr = score_maps.merge(score_maps.load(path), prompts, scores, thr)
        writer.save(path, all_prompts, all_scores, all_thr)
        counts[name] = {**counts.get(name, {}), **c}
        if a.preview and (i % 50 == 0 or a.limit):
            small = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            lab = label_image(table.class_scores({"prompts": all_prompts, "scores": all_scores}))
            imwrite(out / "preview" / (Path(name).stem + ".jpg"), np.hstack([small, overlay(small, lab, table.colors)]), 80)
        progress.step()
        if i % 10 == 0 or i == len(todo) - 1:
            print(f"{progress.line(i + 1)}  VRAM {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
            counts_path.write_text(json.dumps(counts))
counts_path.write_text(json.dumps(counts))
