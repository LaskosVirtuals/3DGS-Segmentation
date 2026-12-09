"""Sample pixels for a blind human check of two runs, mostly where they disagree (eval/judge_server.py).

usage: python eval/judge_sample.py configs/example_aerial.yaml --runs t2_even_m t1_aerial_m [--n 300] [--agree 60]
Strata = (label of run A, label of run B) per pixel of the held-out photos (render alpha >= 0.5,
ignore masks excluded). `--agree` points go to the strata where both runs agree, the rest to the
disagreement strata; inside each group ~ sqrt(stratum size), at least 4 per stratum (strata under
--min-share of the pixels get none; judge_score.py reports that share as not estimated). --classes
limits the round to pixels where either run says one of those classes. Every point
keeps its stratum's pixel share, so eval/judge_score.py can weight the answers into unbiased
estimates for any run, not only these two.
Writes <out>/<out-name>/points.json and crops/<id>_{zoom,mid,full}.jpg.
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import for_run, load_config
from seg.images import imread, imwrite
from seg.io_ply import read_gaussians
from seg.render import Splat, render_features
from seg import views as V

ZOOM, ZOOM_X, MID = 81, 5, 405  # zoom window 81 px shown 5x; mid window 405 px at 1x; both odd: centre pixel exact

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("--runs", nargs=2, required=True)
ap.add_argument("--split", default="odd"); ap.add_argument("--every", type=int, default=2)
ap.add_argument("--size", type=int, default=1920); ap.add_argument("--n", type=int, default=300)
ap.add_argument("--agree", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--min-share", type=float, default=1e-4, help="strata below this pixel share get no points")
ap.add_argument("--classes", nargs="+", help="only strata where a run says one of these classes (a focused round)")
ap.add_argument("--out-name", default="judge"); ap.add_argument("--force", action="store_true")
a = ap.parse_args()
cfg, table = load_config(a.config); root = Path(cfg["out"])
names = table.names; K = len(names)
for r in a.runs:
    if for_run(root / r).names != names:
        sys.exit(f"run {r} has classes {for_run(root / r).names[1:]}, the config {names[1:]}")
out = root / a.out_name
if (out / "answers.json").exists() and not a.force:
    sys.exit(f"{out / 'answers.json'} exists; new points would not match it (use --force or another --out-name)")
(out / "crops").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)
splat = Splat(read_gaussians(cfg["ply"]))
cams = V.real_cameras(cfg, a.split)[:: a.every]
onehots = {r: torch.nn.functional.one_hot(torch.from_numpy(np.load(root / r / "class_id.npy").astype(np.int64)).cuda(),
                                          K).float() for r in a.runs}

# one pass: pixel count per (view, stratum) and a pool of random pixels per (view, stratum)
counts = np.zeros((len(cams), K * K), np.int64); pools = {}; sizes = []
for i, (cam, _, valid) in enumerate(V.real_views(cfg, cams, a.size, table)):
    labs = []; ok = None
    for r in a.runs:
        img, alpha = render_features(splat, cam, onehots[r])
        labs.append(img.argmax(-1).cpu().numpy().ravel())
        m = alpha.cpu().numpy().ravel() >= 0.5
        ok = m if ok is None else ok & m
    if valid is not None:
        ok &= valid.ravel()
    idx = np.flatnonzero(ok); st = (labs[0] * K + labs[1])[idx]
    counts[i] = np.bincount(st, minlength=K * K)
    perm = rng.permutation(len(idx)); st_p = st[perm]
    for s in np.flatnonzero(counts[i]):
        pools[i, s] = list(idx[perm[np.flatnonzero(st_p == s)[:60]]])
    sizes.append((cam.width, cam.height))
    if i % 20 == 0:
        print(f"{i+1}/{len(cams)} views", flush=True)

total = counts.sum(); per = counts.sum(0)
diag = [k * K + k for k in range(K)]


focus = [names.index(c) for c in a.classes] if a.classes else range(K)


def alloc(strata, n):
    strata = [s for s in strata if per[s] > a.min_share * total and (s // K in focus or s % K in focus)]
    sq = np.sqrt(per[strata].astype(float))
    return {s: max(4, round(n * q / sq.sum())) for s, q in zip(strata, sq)}


plan = {**alloc(diag, a.agree), **alloc([s for s in range(K * K) if s not in diag], a.n - a.agree)}
points = []
for s, n in plan.items():
    p = counts[:, s] / per[s]; got = []
    for _ in range(50 * n):
        if len(got) == n:
            break
        i = int(rng.choice(len(cams), p=p))
        if pools.get((i, s)):
            got.append((i, int(pools[i, s].pop())))
    for i, flat in got:
        w, h = sizes[i]
        points.append({"view": cams[i].name, "x": flat % w, "y": flat // w, "w": w, "h": h,
                       "stratum": [names[s // K], names[s % K]], "share": float(per[s] / total), "n_stratum": len(got)})
rng.shuffle(points)
for j, p in enumerate(points):
    p["id"] = j

by_view = {}
for p in points:
    by_view.setdefault(p["view"], []).append(p)
cam_of = {c.name: c for c in cams}
pad = MID
for view, ps in by_view.items():
    w, h = ps[0]["w"], ps[0]["h"]
    photo = cv2.resize(imread(V.image_path(cfg, cam_of[view])), (w, h), interpolation=cv2.INTER_AREA)
    big = cv2.copyMakeBorder(photo, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    full = cv2.resize(photo, (round(MID * w / h), MID), interpolation=cv2.INTER_AREA)
    for p in ps:
        x, y = p["x"] + pad, p["y"] + pad
        z = big[y - ZOOM // 2: y + ZOOM // 2 + 1, x - ZOOM // 2: x + ZOOM // 2 + 1]
        m = big[y - MID // 2: y + MID // 2 + 1, x - MID // 2: x + MID // 2 + 1]
        imwrite(out / "crops" / f"{p['id']}_zoom.jpg", cv2.resize(z, (ZOOM * ZOOM_X,) * 2, interpolation=cv2.INTER_CUBIC), 92)
        imwrite(out / "crops" / f"{p['id']}_mid.jpg", m, 92)
        imwrite(out / "crops" / f"{p['id']}_full.jpg", full, 92)

meta = {"config": str(Path(a.config).resolve()), "runs": a.runs, "split": a.split, "every": a.every, "size": a.size,
        "seed": a.seed, "views": len(cams), "pixels": int(total), "zoom": [ZOOM, ZOOM_X], "mid": MID,
        "share_unsampled": float(sum(per[s] for s in range(K * K) if s not in plan) / total),
        "classes": [{"name": c["name"], "prompts": c["prompts"]} for c in table.classes],
        "strata": {f"{names[s // K]}|{names[s % K]}": {"share": float(per[s] / total), "points": n} for s, n in plan.items()}}
(out / "points.json").write_text(json.dumps({"meta": meta, "points": points}, indent=1))
dis = sum(per[s] for s in range(K * K) if s not in diag) / total
print(f"{len(points)} points in {len(plan)} strata from {len(by_view)} views; the runs disagree on {dis:.1%} of pixels -> {out}")
