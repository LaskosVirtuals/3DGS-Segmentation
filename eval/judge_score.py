"""Score runs and 2D score maps against the human answers of eval/judge_server.py.

usage: python eval/judge_score.py configs/example_aerial.yaml --runs t2_even_m t2_even_m3 [--maps sam3_real]
Truth = the answer at each point ("other" = none of the classes, so 'unknown' is right there;
"unsure" points are dropped). Every point stands for its stratum's pixel share, so pixel accuracy
and IoU are unbiased estimates over all held-out pixels for any run, with 95 % bootstrap intervals
(resampled inside each stratum). Runs: rendered class_id; maps: <out>/<folder> score files,
argmax with --ref-min like eval2d's reference. Writes <out>/<out-name>/results.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import for_run, load_config
from seg.io_ply import read_gaussians
from seg.render import Splat, render_features
from seg.preview import label_image
from seg import views as V

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("--runs", nargs="*", default=[]); ap.add_argument("--maps", nargs="*", default=[])
ap.add_argument("--out-name", default="judge"); ap.add_argument("--ref-min", type=int, default=128)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--results", default="results.json")
a = ap.parse_args()
cfg, table = load_config(a.config); root = Path(cfg["out"])
names = table.names; K = len(names)
out = root / a.out_name
data = json.loads((out / "points.json").read_text()); meta = data["meta"]
answers = json.loads((out / "answers.json").read_text())
truth_of = {n: i for i, n in enumerate(names)}; truth_of["other"] = 0
pts = [p for p in data["points"] if answers.get(str(p["id"]), "unsure") != "unsure"]
skipped = len(data["points"]) - len(pts)
truth = np.array([truth_of[answers[str(p["id"])]] for p in pts])
strata = sorted({tuple(p["stratum"]) for p in data["points"]})
st = np.array([strata.index(tuple(p["stratum"])) for p in pts])
share_of = {tuple(p["stratum"]): p["share"] for p in data["points"]}
share = np.array([share_of[s] for s in strata])
judged = np.bincount(st, minlength=len(strata))
lost = float(share[judged == 0].sum()) + meta.get("share_unsampled", 0)  # pixels of strata without a judged point
share = np.where(judged > 0, share, 0); share /= share.sum()

cams = {c.name: c for c in V.real_cameras(cfg, meta["split"])}
views = sorted({p["view"] for p in pts})
preds = {}
if a.runs:
    splat = Splat(read_gaussians(cfg["ply"]))
    for r in a.runs:
        if for_run(root / r).names != names:
            sys.exit(f"run {r} has classes {for_run(root / r).names[1:]}, the config {names[1:]}")
        oh = torch.nn.functional.one_hot(torch.from_numpy(np.load(root / r / "class_id.npy").astype(np.int64)).cuda(), K).float()
        lab = {}
        for v in views:
            w, h = V.work_size(cams[v], meta["size"])
            lab[v] = render_features(splat, cams[v].resized(w, h), oh)[0].argmax(-1).cpu().numpy()
        preds[r] = np.array([lab[p["view"]][p["y"], p["x"]] for p in pts])
for m in a.maps:
    lab = {cam.name: label_image(s, a.ref_min)
           for cam, s, _ in V.real_views(cfg, [cams[v] for v in views], meta["size"], table, scores_dir=m)}
    preds["2d:" + m] = np.array([lab[p["view"]][p["y"], p["x"]] for p in pts])


def stats(pred, idx):
    w = share[st[idx]] / judged[st[idx]]  # point weight = its stratum's pixel share / its judged points
    ok = pred[idx] == truth[idx]
    c = np.zeros((K, K)); np.add.at(c, (truth[idx], pred[idx]), w)  # [truth, prediction]
    iou = {}
    for k in range(1, K):
        tp = c[k, k]; den = c[k].sum() + c[:, k].sum() - tp
        iou[names[k]] = float(tp / den) if den > 0 else float("nan")
    return float((w * ok).sum()), iou, c


def boot_idx(rng):
    return np.concatenate([rng.choice(np.flatnonzero(st == s), judged[s]) for s in range(len(strata)) if judged[s]])


rng = np.random.default_rng(0)
samples = [boot_idx(rng) for _ in range(a.boot)]
full = np.arange(len(pts))
res = {"points": len(pts), "unsure": skipped, "share_not_estimated": lost, "ref_min": a.ref_min,
       "truth_counts": {n: int((truth == i).sum()) for i, n in enumerate(["other"] + names[1:])}, "methods": {}}
base = next(iter(preds), None)
for name, pred in preds.items():
    acc, iou, c = stats(pred, full)
    accs = np.array([stats(pred, s)[0] for s in samples])
    mious = np.array([np.nanmean(list(stats(pred, s)[1].values())) for s in samples])
    d = {"pixel_acc": acc, "pixel_acc_ci": np.percentile(accs, [2.5, 97.5]).tolist(),
         "miou": float(np.nanmean(list(iou.values()))), "miou_ci": np.nanpercentile(mious, [2.5, 97.5]).tolist(),
         "iou": iou, "confusion_truth_x_pred": c.tolist()}
    if name != base:
        diff = accs - np.array([stats(preds[base], s)[0] for s in samples])
        d["acc_minus_" + base] = acc - stats(preds[base], full)[0]
        d["acc_minus_" + base + "_ci"] = np.percentile(diff, [2.5, 97.5]).tolist()
    res["methods"][name] = d

# head to head on the points where the two sampling runs disagree (raw counts, not weighted)
ra, rb = meta["runs"]
if ra in preds and rb in preds:
    dis = np.array([p["stratum"][0] != p["stratum"][1] for p in pts])
    A, B = preds[ra][dis] == truth[dis], preds[rb][dis] == truth[dis]
    res["disagreements"] = {"points": int(dis.sum()), ra + "_right": int((A & ~B).sum()), rb + "_right": int((B & ~A).sum()),
                            "both_wrong": int((~A & ~B).sum())}
    pair = {}
    for p, ok_a, ok_b in zip([p for p, d in zip(pts, dis) if d], A, B):
        k = " | ".join(p["stratum"]); e = pair.setdefault(k, [0, 0, 0])
        e[0 if ok_a else 1 if ok_b else 2] += 1
    res["disagreements"]["by_stratum_" + ra + "|" + rb + "_[a_right,b_right,neither]"] = dict(sorted(pair.items()))

pct = lambda x: f"{100 * x:5.1f}"
print(f"{len(pts)} judged points ({skipped} unsure), truth: {res['truth_counts']}")
print(f"{'method':22s} {'acc':>5s} {'95% CI':>13s}  {'mIoU':>5s} {'95% CI':>13s}  " + " ".join(f"{n[:8]:>8s}" for n in names[1:]))
for name, d in res["methods"].items():
    print(f"{name:22s} {pct(d['pixel_acc'])} [{pct(d['pixel_acc_ci'][0])},{pct(d['pixel_acc_ci'][1])}]  {pct(d['miou'])} "
          f"[{pct(d['miou_ci'][0])},{pct(d['miou_ci'][1])}]  " + " ".join(f"{pct(d['iou'][n]):>8s}" for n in names[1:]))
if "disagreements" in res:
    print(json.dumps(res["disagreements"], indent=1))
(out / a.results).write_text(json.dumps(res, indent=1))
