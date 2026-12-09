"""gsplat (Apache 2.0) rendering and per-Gaussian vote accumulation.

Lifting uses the gradient trick: render an N x C "colour" that is zero everywhere with
requires_grad, multiply the image with the per-pixel target and back-propagate.
d(sum_p img[p] . target[p]) / d colour[i, c] = sum_p w_i(p) * target[p, c], where w_i(p) is
Gaussian i's alpha-blending weight (alpha x transmittance) at pixel p. One forward + backward
pass gives every Gaussian's exact weighted vote for every class in that view.
"""
from __future__ import annotations

import numpy as np
import torch
from gsplat import rasterization

from seg.cameras import Camera


class Splat:
    """The Gaussians on the GPU, activated."""

    def __init__(self, g: dict, device: str = "cuda"):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        self.means = t(g["means"])
        self.quats = t(g["quats"])
        self.scales = t(g["scales"])
        self.opacities = t(g["opacities"])
        self.sh = t(g["sh"])
        self.sh_degree = g["sh_degree"]
        self.device = device

    def __len__(self) -> int:
        return self.means.shape[0]


def _cam_tensors(cam: Camera, device):
    V = torch.tensor(cam.viewmat, dtype=torch.float32, device=device)[None]
    K = torch.tensor(cam.K, dtype=torch.float32, device=device)[None]
    return V, K


@torch.no_grad()
def render_rgb(splat: Splat, cam: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """uint8 RGB [H,W,3], alpha [H,W] and expected depth [H,W] (float32)."""
    V, K = _cam_tensors(cam, splat.device)
    img, alpha, _ = rasterization(
        splat.means, splat.quats, splat.scales, splat.opacities, splat.sh, V, K,
        cam.width, cam.height, sh_degree=splat.sh_degree, render_mode="RGB+ED")
    rgb = (img[0, ..., :3].clamp(0, 1) * 255).byte().cpu().numpy()
    return rgb, alpha[0, ..., 0].cpu().numpy(), img[0, ..., 3].cpu().numpy()


def votes(splat: Splat, cam: Camera, target: torch.Tensor) -> torch.Tensor:
    """Per-Gaussian weighted votes [N, C] for a per-pixel target [H, W, C] (float32, on GPU)."""
    V, K = _cam_tensors(cam, splat.device)
    C = target.shape[-1]
    colors = torch.zeros(len(splat), C, device=splat.device, requires_grad=True)
    img, _, _ = rasterization(
        splat.means, splat.quats, splat.scales, splat.opacities, colors, V, K,
        cam.width, cam.height, sh_degree=None, render_mode="RGB")
    (img[0] * target).sum().backward()
    return colors.grad


@torch.no_grad()
def render_features(splat: Splat, cam: Camera, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Render per-Gaussian features [N, C] to an image [H, W, C] plus alpha [H, W]."""
    V, K = _cam_tensors(cam, splat.device)
    img, alpha, _ = rasterization(
        splat.means, splat.quats, splat.scales, splat.opacities, feats, V, K,
        cam.width, cam.height, sh_degree=None, render_mode="RGB")
    return img[0], alpha[0, ..., 0]
