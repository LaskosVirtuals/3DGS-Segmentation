"""Colour previews of class score maps and label images."""
import cv2
import numpy as np


def label_image(scores: np.ndarray, min_score: int = 64) -> np.ndarray:
    """uint8 [C,H,W] class scores -> int labels [H,W], 0 where no class reaches min_score."""
    lab = scores.argmax(0) + 1
    lab[scores.max(0) < min_score] = 0
    return lab


def overlay(bgr: np.ndarray, labels: np.ndarray, colors: list, alpha: float = 0.5) -> np.ndarray:
    """colors: RGB 0..1 per class_id (seg.classes.ClassTable.colors)."""
    lut = (np.array(colors)[:, ::-1] * 255).astype(np.uint8)  # RGB -> BGR
    col = lut[labels]
    if col.shape[:2] != bgr.shape[:2]:
        col = cv2.resize(col, bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    out = bgr.copy()
    m = cv2.resize((labels > 0).astype(np.uint8), bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    out[m] = (bgr[m] * (1 - alpha) + col[m] * alpha).astype(np.uint8)
    return out
