"""Per-prompt SAM 3 score maps on disk.

<stem>.npz: prompts [P] str, scores uint8 [P, H, W] (0..255), threshold float32 [P], and for
virtual views valid bool [H, W]. A class's map is made from its prompts' maps at lift time
(seg.classes.ClassTable.class_scores: the best of its prompts), so regrouping prompts into
classes needs no new masks. SAM 3 scores each prompt on its own, so a new prompt adds one map
to the file and the others stay.

threshold: the detection threshold each prompt's map was made with (config `sam3_threshold`).
A map made with another threshold than the one asked for is redone. Files from before it was
recorded (2026-11-16) were made with DEFAULT_THRESHOLD.
"""
from __future__ import annotations

import os
import queue
import threading
import zipfile
from pathlib import Path

import numpy as np


DEFAULT_THRESHOLD = 0.4  # SAM 3's detection threshold when the config names none


def expand(scores: np.ndarray, px: int) -> np.ndarray:
    """Class score maps uint8 [C, H, W] grown outward by px pixels of the map: each class's map
    on its own, a grey dilation with a disc (every pixel takes the best score within px), so a
    mask also covers the soft edges and thin parts SAM 3 leaves out. px 0: the maps unchanged."""
    px = int(px)
    if px <= 0:
        return scores
    import cv2
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return np.stack([cv2.dilate(np.ascontiguousarray(s), disc) for s in scores])


def load(path: Path, why: str = "") -> dict | None:
    """The maps of one image, or None when there is no file. why: what to tell the user when the
    file must be there (the script that makes it); a missing file is then an error."""
    if not path.exists():
        if why:
            raise FileNotFoundError(f"no score map {path}: {why}")
        return None
    z = np.load(path)
    if "prompts" not in z.files:
        raise ValueError(f"{path}: a score map in the old format (class maps, October 2026); run the mask script again, it redoes such files")
    d = {k: z[k] for k in z.files}
    d["prompts"] = [str(p) for p in d["prompts"]]
    d["threshold"] = [float(t) for t in d["threshold"]] if "threshold" in d else [DEFAULT_THRESHOLD] * len(d["prompts"])
    return d


def peek(path: Path) -> dict | None:
    """{"prompts", "threshold", "shape": (H, W)} without decompressing the maps; None for no file or
    one that cannot be read (it is then scored again)."""
    if not path.exists():
        return None
    try:
        with zipfile.ZipFile(path) as zf:
            with zf.open("scores.npy") as f:
                v = np.lib.format.read_magic(f)
                shape = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)[0]
            with zf.open("prompts.npy") as f:
                prompts = [str(p) for p in np.load(f)]
            threshold = [DEFAULT_THRESHOLD] * len(prompts)
            if "threshold.npy" in zf.namelist():
                with zf.open("threshold.npy") as f:
                    threshold = [float(t) for t in np.load(f)]
    except (zipfile.BadZipFile, KeyError, ValueError, OSError):
        return None
    return {"shape": tuple(shape[1:]), "prompts": prompts, "threshold": threshold}


def save(path: Path, prompts: list[str], scores: np.ndarray, threshold: list[float],
         valid: np.ndarray | None = None) -> None:
    """Written to a .tmp file and renamed, so a stopped run leaves no half-written map.
    threshold: per prompt, the detection threshold its map was made with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if valid is None else {"valid": valid}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, prompts=np.array(prompts), scores=scores, threshold=np.asarray(threshold, np.float32), **extra)
    os.replace(tmp, path)


class Writer:
    """save() on worker threads: compressing a view's maps takes ~0.3 s (1440 px, 30 prompts), which
    the GPU would otherwise wait for. Use as a context manager; leaving it waits for the files."""

    def __init__(self, threads: int = 2):
        self.q: queue.Queue = queue.Queue(maxsize=2 * threads)  # bounded: a few views' maps in memory at most
        self.err: Exception | None = None
        self.threads = [threading.Thread(target=self._run, daemon=True) for _ in range(threads)]
        for t in self.threads:
            t.start()

    def _run(self) -> None:
        while (job := self.q.get()) is not None:
            try:
                save(*job[0], **job[1])
            except Exception as e:  # reported by the next save() or by close()
                self.err = self.err or e

    def save(self, *args, **kwargs) -> None:
        if self.err:
            raise self.err
        self.q.put((args, kwargs))

    def close(self) -> None:
        for _ in self.threads:
            self.q.put(None)
        for t in self.threads:
            t.join()
        self.threads = []
        if self.err:
            raise self.err

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()


def todo(z: dict | None, wanted: list[str], hw: tuple[int, int], threshold: float) -> list[str]:
    """Prompts still to score for one image (empty = up to date). z from peek() or load();
    hw: required map size (a file of another size is redone); threshold: the detection threshold
    asked for (a prompt's map made with another one is redone)."""
    if z is None or _hw(z) != tuple(hw):
        return list(wanted)
    have = dict(zip(z["prompts"], z["threshold"]))
    return [p for p in wanted if p not in have or abs(have[p] - threshold) > 1e-4]


def merge(z: dict | None, prompts: list[str], scores: np.ndarray,
          threshold: float) -> tuple[list[str], np.ndarray, list[float]]:
    """New maps added to a file's existing ones (maps of the same prompts, and maps of another
    size, are replaced). threshold: what the new maps were made with; returned per prompt for save()."""
    new = [float(threshold)] * len(prompts)
    if z is None or _hw(z) != scores.shape[1:]:
        return prompts, scores, new
    keep = [i for i, p in enumerate(z["prompts"]) if p not in prompts]
    return ([z["prompts"][i] for i in keep] + prompts, np.concatenate([z["scores"][keep], scores]),
            [z["threshold"][i] for i in keep] + new)


def _hw(z: dict) -> tuple:
    return tuple(z["shape"]) if "shape" in z else tuple(z["scores"].shape[1:])
