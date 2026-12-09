"""View sets for lifting and evaluation: real training images or generated virtual views."""
from __future__ import annotations

import json
import os
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from seg import score_maps
from seg.cameras import Camera, from_colmap
from seg.classes import ClassTable
from seg.images import imread


def frame_number(name: str) -> int:
    m = re.search(r"frame_(\d+)", name)
    return int(m.group(1)) if m else 0


def real_cameras(cfg: dict, split: str = "all") -> list[Camera]:
    """The splat's real cameras: a COLMAP model (cfg sparse) or an imported cameras.json.

    split even/odd: by frame number when names carry one (cube-face tiles of one frame stay
    together), else by position in the name-sorted list.
    """
    if cfg.get("cameras_json"):
        cams = sorted(load_virtual_cameras(Path(cfg["cameras_json"])), key=lambda c: c.name)
    else:
        cams = from_colmap(cfg["sparse"])
    if split == "all":
        return cams
    if all("frame_" in c.name for c in cams):
        keep = [frame_number(c.name) % 2 == (0 if split == "even" else 1) for c in cams]
    else:
        keep = [i % 2 == (0 if split == "even" else 1) for i in range(len(cams))]
    return [c for c, k in zip(cams, keep) if k]


def image_path(cfg: dict, cam: Camera) -> Path:
    p = Path(cfg["images"]) / cam.name
    return p if p.suffix else p.with_name(p.name + ".jpg")


def work_size(cam: Camera, long_side: int) -> tuple[int, int]:
    s = long_side / max(cam.width, cam.height)
    return round(cam.width * s), round(cam.height * s)


def _ahead(jobs, workers: int = 0, ahead: int = 0):
    """The results of the zero-argument `jobs`, in order, computed on worker threads a few ahead of
    the consumer. Reading and unpacking a view's score maps takes ~0.1 s (1440 px, 25 prompts),
    several times the GPU time of lifting it, so the lift would otherwise wait for it. Measured
    with 4 / 8 / 12 threads: 42 / 30 / 28 ms per view (not linear: part of the unpacking holds
    Python's lock), so up to 12 are used."""
    workers = workers or min(12, os.cpu_count() or 4)
    ahead = ahead or 2 * workers
    with ThreadPoolExecutor(workers) as ex:
        q: deque = deque()
        for job in jobs:
            q.append(ex.submit(job))
            if len(q) >= ahead:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


def real_views(cfg: dict, cams: list[Camera], size: int, table: ClassTable, scores_dir: str = "sam3_real",
               expand_px: int = 0):
    """(camera at long side = size, class scores, valid) for real images; valid excludes the ignore masks.

    Scores from <out>/<scores_dir> (scripts/masks_real.py writes sam3_real), combined from
    per-prompt maps into the classes of `table` and grown by expand_px (score_maps.expand).
    Read a few views ahead (_ahead)."""
    sdir = Path(cfg["out"]) / scores_dir
    mdir = Path(cfg["ignore_masks"]) if cfg.get("ignore_masks") else None

    def view(cam: Camera):
        w, h = work_size(cam, size)
        scores = table.class_scores(score_maps.load(sdir / (Path(cam.name).stem + ".npz"), why="run scripts/masks_real.py first"))
        if scores.shape[1:] != (h, w):
            raise ValueError(f"{cam.name}: score map {scores.shape[1:]} != lift size {(h, w)}; rerun masks_real.py with --size {size}")
        scores = score_maps.expand(scores, expand_px)
        valid = None
        if mdir is not None and (mdir / (Path(cam.name).stem + ".png")).exists():
            m = imread(mdir / (Path(cam.name).stem + ".png"), cv2.IMREAD_GRAYSCALE)
            valid = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        return cam.resized(w, h), scores, valid

    yield from _ahead((lambda cam=cam: view(cam)) for cam in cams)


def save_virtual_cameras(path: Path, cams: list[Camera]) -> None:
    path.write_text(json.dumps([{"name": c.name, "viewmat": c.viewmat.tolist(), "K": c.K.tolist(),
                                 "width": c.width, "height": c.height} for c in cams], indent=0), encoding="utf-8")


def load_virtual_cameras(path: Path) -> list[Camera]:
    return [Camera(d["name"], np.array(d["viewmat"]), np.array(d["K"]), d["width"], d["height"])
            for d in json.loads(path.read_text(encoding="utf-8"))]


def virtual_views(vdir: Path, cams: list[Camera], table: ClassTable, expand_px: int = 0):
    """(camera, class scores, valid) for the views scripts/virtual_views.py rendered and scored
    (<vdir>/sam3), the scores grown by expand_px (score_maps.expand). Read a few views ahead (_ahead)."""
    def view(cam: Camera):
        z = score_maps.load(vdir / "sam3" / (cam.name + ".npz"), why="run scripts/virtual_views.py first")
        return cam, score_maps.expand(table.class_scores(z), expand_px), z["valid"]

    yield from _ahead((lambda cam=cam: view(cam)) for cam in cams)
