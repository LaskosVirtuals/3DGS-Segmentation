"""Read and write image files at any path.

cv2.imread and cv2.imwrite fail without an error on Windows when the path has letters outside
ASCII (ä, ö): imread returns None and imwrite writes nothing (tested with OpenCV 4.11). Here
Python opens the file and OpenCV only decodes or encodes, and a failure is an error that names
the file.
"""
from pathlib import Path

import cv2
import numpy as np


def imread(path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, np.uint8), flags)  # a missing file: FileNotFoundError with its path
    if img is None:
        raise ValueError(f"{path}: not an image file that can be read")
    return img


def imwrite(path, img: np.ndarray, quality: int | None = None) -> None:
    """The format follows from the file extension; quality: JPEG quality (OpenCV's default: 95)."""
    ok, buf = cv2.imencode(Path(path).suffix, img, [] if quality is None else [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"{path}: the image could not be encoded")
    buf.tofile(path)
