"""Accumulate per-Gaussian class votes over many views, then decide labels.

votes[:, c] = sum over views and pixels of (blending weight x class score c)
votes[:, C] = sum of blending weights over valid pixels (how much the Gaussian was seen)
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import torch

from seg.cameras import Camera
from seg.render import Splat, votes


def accumulate(splat: Splat, views: Iterable[tuple[Camera, np.ndarray, np.ndarray | None]],
               log: Callable[[str], None] = print) -> np.ndarray:
    """views yields (camera at score-map size, uint8 scores [C,H,W], valid bool [H,W] or None)."""
    V = None
    for i, (cam, scores, valid) in enumerate(views):
        s = torch.from_numpy(scores).to(splat.device).permute(1, 2, 0).float() / 255.0  # [H,W,C]
        w = torch.ones(s.shape[:2], device=splat.device) if valid is None else \
            torch.from_numpy(valid).to(splat.device).float()
        target = torch.cat([s * w[..., None], w[..., None]], -1)
        v = votes(splat, cam, target)
        V = v if V is None else V + v
        if i % 100 == 0:
            log(f"  lift view {i}")
    if V is None:
        raise ValueError("no views to lift: the camera list is empty")
    return V.cpu().numpy()


def decide(V: np.ndarray, min_seen: float = 0.5, min_p: float = 0.5, min_cover: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """class_id (0 = unknown, 1..C) and confidence (winning class share) per Gaussian.

    The share is taken of the weight that fell inside some mask, so views where SAM 3 masked
    nothing at the Gaussian do not count against its class (SAM 3 finds instances with gaps
    between them: single trees, an unmasked square). Unknown when the class share is below
    `min_p`, when less than `min_cover` of the seen weight was masked at all (raise it for
    fewer labels on thin evidence), or when the Gaussian was hardly seen (`min_seen`).

    An older rule "seen" (share of all the seen weight, >= 0.35) was removed on 2026-11-16: it
    labels the same classes and only leaves more unknown (48-81 % of an aerial splat).
    """
    C = V.shape[1] - 1
    seen = V[:, C]
    masked = V[:, :C].sum(1)
    p = V[:, :C] / np.maximum(masked, 1e-12)[:, None]
    conf = p.max(1)
    cls = (p.argmax(1) + 1).astype(np.uint8)
    cls[(seen < min_seen) | (conf < min_p) | (masked < min_cover * seen)] = 0
    return cls, conf.astype(np.float32)
