"""Minimum masked cover tried on a finished run, for the Process tab's 3D preview.

A run keeps the raw votes of every Gaussian (<out>/seg/votes_raw.npy) and the kNN graph they are
smoothed over (<out>/knn16.npy). Smoothed once here as scripts/run_lift.py smooths them, the
labels of any minimum masked cover follow at once (seg/lift.decide), with no SAM 3: the votes
say how much of each Gaussian was seen and how much of that was inside a mask. What does not
depend on the cover (the winning class, the min_seen and min_p rules) is kept in memory per run,
so moving the value only redoes one comparison per Gaussian.
"""
from __future__ import annotations

import base64
import json
import sys
import threading
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import pipeline as P  # noqa: E402
import preview  # noqa: E402
from seg.classes import for_run  # noqa: E402
from seg.smooth import diffuse  # noqa: E402

_LOCK = threading.Lock()
_MEM: dict[str, dict] = {}  # run folder -> what decide needs, without the cover


def _state(run: Path) -> dict:
    votes, stats, nbrp = run / "votes_raw.npy", run / "stats.json", run.parent / "knn16.npy"
    if not votes.exists() or not stats.exists():
        raise ValueError(P.T("No run of this splat yet: the preview shows after the first run, from the votes it saves."))
    if not nbrp.exists():
        raise ValueError(P.T("The run has no kNN graph (knn16.npy): run the pipeline again."))
    stamp = (votes.stat().st_mtime_ns, stats.stat().st_mtime_ns, nbrp.stat().st_mtime_ns)
    with _LOCK:
        s = _MEM.get(str(run))
        if s and s["stamp"] == stamp:
            return s
        args = json.loads(stats.read_text(encoding="utf-8")).get("args", {})
        V = np.load(votes)
        nbr = np.load(nbrp)
        if len(nbr) != len(V):
            raise ValueError(P.T("The run's votes and its kNN graph are of different splats: run the pipeline again."))
        Vs = diffuse(V, nbr, int(args.get("smooth_iters", 3)))  # as run_lift.py does before deciding
        del V, nbr
        C = Vs.shape[1] - 1
        seen = Vs[:, C].copy()
        masked = Vs[:, :C].sum(1)
        p = Vs[:, :C] / np.maximum(masked, 1e-12)[:, None]
        cls = (p.argmax(1) + 1).astype(np.uint8)
        cls[(seen < float(args.get("min_seen", 0.5))) | (p.max(1) < float(args.get("min_p", 0.5)))] = 0
        del Vs, p
        table = for_run(run)
        s = {"stamp": stamp, "cls": cls, "seen": seen, "masked": masked, "names": table.names,
             "colors": table.colors, "run_cover": args.get("min_cover")}
        _MEM.clear()  # one run at a time: the arrays are 9 bytes per Gaussian
        _MEM[str(run)] = s
        return s


def labels(proj: dict, ply: str, min_cover: float) -> dict:
    """The class of every preview point at this minimum masked cover, and the share of each class
    over the whole splat. labels: base64 of one uint8 class id per point of /preview/points."""
    s = _state(P.out_dir(proj, ply) / P.RUN)
    cls = s["cls"].copy()
    cls[s["masked"] < float(min_cover) * s["seen"]] = 0
    idx = preview.indices(P.ensure_ply(proj, ply))
    if len(cls) != int(preview.load(P.ensure_ply(proj, ply))["n"]) or (len(idx) and idx[-1] >= len(cls)):
        raise ValueError(P.T("The splat has changed since the last run: run the pipeline again."))
    counts = np.bincount(cls, minlength=len(s["names"]))
    n = max(1, len(cls))
    return {"labels": base64.b64encode(np.ascontiguousarray(cls[idx]).tobytes()).decode("ascii"),
            "classes": [{"name": name, "color": [round(255 * float(x)) for x in color], "count": int(c), "share": float(c / n)}
                        for name, color, c in zip(s["names"], s["colors"], counts)],
            "cover": float(min_cover), "run_cover": s["run_cover"]}
