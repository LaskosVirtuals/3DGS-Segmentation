"""Cameras as (name, world-to-camera 4x4, K 3x3, width, height), OpenCV convention.

Two sources produce the same format: the COLMAP model the splat was trained from
(test 2) and generated virtual cameras (test 1, seg/virtual_cameras.py).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Camera:
    name: str
    viewmat: np.ndarray  # [4,4] world -> camera (x right, y down, z forward)
    K: np.ndarray        # [3,3]
    width: int
    height: int

    def resized(self, width: int, height: int) -> "Camera":
        K = self.K.copy()
        K[0] *= width / self.width
        K[1] *= height / self.height
        return replace(self, K=K, width=width, height=height)

    @property
    def center(self) -> np.ndarray:
        R, t = self.viewmat[:3, :3], self.viewmat[:3, 3]
        return -R.T @ t


def from_colmap(sparse_dir) -> list[Camera]:
    """Registered images of a COLMAP model. Only undistorted pinhole cameras are accepted."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(sparse_dir))
    cams = []
    for im in rec.images.values():
        if not im.has_pose:
            continue
        c = rec.cameras[im.camera_id]
        model = c.model.name
        if model == "PINHOLE":
            fx, fy, cx, cy = c.params
        elif model == "SIMPLE_PINHOLE":
            fx, cx, cy = c.params
            fy = fx
        else:
            raise ValueError(f"{im.name}: camera model {model} is not undistorted; undistort first")
        V = np.eye(4)
        V[:3, :4] = im.cam_from_world().matrix()
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        cams.append(Camera(im.name, V, K, c.width, c.height))
    return sorted(cams, key=lambda c: c.name)
