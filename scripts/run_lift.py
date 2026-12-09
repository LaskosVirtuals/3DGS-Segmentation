"""Lift SAM 3 class scores to the Gaussians, smooth, decide.

usage:
  python scripts/run_lift.py configs/example_street.yaml --source real --split even --name t2_even
  python scripts/run_lift.py configs/example_street.yaml --source virtual --name t1_virtual
Writes <out>/<name>/{classes.json, votes_raw.npy, class_id.npy, class_conf.npy, stats.json}: the
labels are arrays in the order of the source PLY. No .ply is written here: scripts/export_run.py
writes the labelled .ply files and scripts/make_viewer.py the viewer, from the source PLY and
the two label arrays.
The smoothed votes are not kept (every run smooths votes_raw.npy again); a votes_smooth.npy
from an earlier version is deleted, since it would not match the new labels.
Classes and prompts from the config (seg/classes.py). Votes in the run folder are reused only
when they were made with the same classes and prompts from the same splat; otherwise the run
is re-lifted. The kNN graph <out>/knn16.npy is reused the same way. A .key file beside each of
the two holds the key of the splat it was made from (seg.io_ply.splat_key); the votes' key also
holds --expand-px when it is not 0 (votes of another mask expansion are lifted again).
--expand-px N grows every class's SAM 3 mask by N pixels of the score maps before the lift
(seg.score_maps.expand); the maps on disk stay as SAM 3 made them, so no SAM 3 step is redone.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import for_run, load_config
from seg.io_ply import read_gaussians, splat_key
from seg.render import Splat
from seg.lift import accumulate, decide
from seg.smooth import knn, diffuse
from seg import views as V

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("--source", choices=["real", "virtual"], required=True)
ap.add_argument("--split", default="all", choices=["all", "even", "odd"]); ap.add_argument("--name", required=True)
ap.add_argument("--size", type=int, default=960); ap.add_argument("--smooth-iters", type=int, default=3)
ap.add_argument("--min-seen", type=float, default=0.5); ap.add_argument("--min-p", type=float, default=0.5, help="least share of the masked votes for the winning class")
ap.add_argument("--min-cover", type=float, default=0.1, help="least share of a Gaussian's seen weight that must be inside a mask (see seg/lift.decide)")
ap.add_argument("--votes-from", help="reuse votes_raw.npy of another run (re-decide only)")
ap.add_argument("--views-dir", default="virtual")
ap.add_argument("--expand-px", type=int, default=0, help="grow every SAM 3 mask by this many pixels before the lift")
a = ap.parse_args()
a.expand_px = max(0, a.expand_px)
cfg, table = load_config(a.config)
root = Path(cfg["out"]); out = root / a.name; out.mkdir(parents=True, exist_ok=True)
timing = {}
t = time.time(); g = read_gaussians(cfg["ply"]); means, opac = g["means"], g["opacities"]
key = splat_key(means); timing["load_s"] = time.time() - t
votes_key = key + (f";expand_px={a.expand_px}" if a.expand_px else "")  # 0: the key of earlier runs


def cached(path: Path, k: str = key):
    """The array saved at path when it was made with key k (its .key file says so), else None."""
    kf = path.with_suffix(".key")
    return np.load(path) if path.exists() and kf.exists() and kf.read_text() == k else None


def cache(path: Path, arr: np.ndarray, k: str = key) -> None:
    np.save(path, arr); path.with_suffix(".key").write_text(k)


def votes_of(run: Path):
    """A run's raw votes when they are of this splat, this config's classes and prompts and this
    mask expansion, else None."""
    same = (run / "classes.json").exists() and for_run(run).signature() == table.signature()
    return cached(run / "votes_raw.npy", votes_key) if same else None


Vraw = votes_of(out)
if Vraw is None and (out / "votes_raw.npy").exists():
    print("the classes, the prompts, the mask expansion or the splat changed since this run's votes: re-lifting")
if Vraw is None and a.votes_from:
    Vraw = votes_of(root / a.votes_from)
    if Vraw is None:
        sys.exit(f"--votes-from {a.votes_from}: no votes there for this splat with this config's classes, prompts "
                 "and mask expansion (a run lifted before 2026-11-16 has no votes_raw.key: lift it again)")
    cache(out / "votes_raw.npy", Vraw, votes_key)
if Vraw is not None:
    print("reusing votes_raw.npy")
else:
    if a.source == "real":
        cams = V.real_cameras(cfg, a.split); views = V.real_views(cfg, cams, a.size, table, expand_px=a.expand_px)
    else:
        vdir = root / a.views_dir
        if not (vdir / "cameras.json").exists():
            sys.exit(f"no {vdir / 'cameras.json'}: run scripts/virtual_views.py --name {a.views_dir} first")
        cams = V.load_virtual_cameras(vdir / "cameras.json"); views = V.virtual_views(vdir, cams, table, a.expand_px)
    if not cams:
        sys.exit("no cameras to lift from: the camera list is empty")
    splat = Splat(g)
    print(f"lifting {len(cams)} views" + (f", masks grown by {a.expand_px} px" if a.expand_px else ""))
    torch.cuda.reset_peak_memory_stats()
    t = time.time(); Vraw = accumulate(splat, views); timing["lift_s"] = time.time() - t
    timing["lift_views"] = len(cams); timing["lift_peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    cache(out / "votes_raw.npy", Vraw, votes_key)
    del splat; torch.cuda.empty_cache()
del g
table.save(out / "classes.json")

t = time.time()
nbr = cached(root / "knn16.npy")
if nbr is None:
    nbr = knn(means); cache(root / "knn16.npy", nbr)
timing["knn_s"] = time.time() - t
t = time.time(); Vs = diffuse(Vraw, nbr, a.smooth_iters); timing["smooth_s"] = time.time() - t
(out / "votes_smooth.npy").unlink(missing_ok=True)
cls, conf = decide(Vs, a.min_seen, a.min_p, a.min_cover)
np.save(out / "class_id.npy", cls); np.save(out / "class_conf.npy", conf.astype(np.float32))

names = table.names
cls_raw, _ = decide(Vraw, a.min_seen, a.min_p, a.min_cover)
stats = {"args": vars(a), "timing": timing, "n": int(len(cls)), "classes": {}}
for i, n in enumerate(names):
    stats["classes"][n] = {"count": int((cls == i).sum()), "share": float((cls == i).mean()),
                           "opacity_share": float(opac[cls == i].sum() / opac.sum()),
                           "count_before_smoothing": int((cls_raw == i).sum())}
stats["seen_fraction"] = float((Vraw[:, -1] >= a.min_seen).mean())
print(json.dumps(stats, indent=1))
(out / "stats.json").write_text(json.dumps(stats, indent=1))
