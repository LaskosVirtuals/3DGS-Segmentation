"""3D kNN diffusion of the vote vectors (graph-diffusion idea, reimplemented).

Diffusing the raw vote mass (not the normalised probabilities) lets unseen Gaussians take
their neighbours' votes while well-observed Gaussians keep their own.
"""
import numpy as np
from scipy.spatial import cKDTree


def knn(means: np.ndarray, k: int = 16) -> np.ndarray:
    _, idx = cKDTree(means).query(means, k=k + 1, workers=-1)
    return idx[:, 1:].astype(np.int32)


def diffuse(V: np.ndarray, nbr: np.ndarray, iters: int = 3, a: float = 0.5, chunk: int = 2_000_000) -> np.ndarray:
    """V = (1 - a) V + a mean(V[neighbours]), `iters` times. On the GPU when there is one, in
    chunks of rows: gathering the neighbours makes an array 16x the votes (12 GB for 30 M
    Gaussians), which took 36 s in numpy against about 2 s here. When the GPU has too little
    free memory (another program is using it), the same is done on the CPU, slower."""
    V = np.ascontiguousarray(V, np.float32)
    try:
        import torch
        if torch.cuda.is_available():
            try:
                return _diffuse_gpu(torch, V, nbr, iters, a, chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("smoothing: not enough free GPU memory, using the CPU (slower)", flush=True)
    except ImportError:
        pass
    for _ in range(iters):
        out = np.empty_like(V)
        for s in range(0, len(V), chunk):  # in chunks here too: V[nbr] at once is 16x the votes in RAM
            out[s:s + chunk] = (1 - a) * V[s:s + chunk] + a * V[nbr[s:s + chunk]].mean(1)
        V = out
    return V


def _diffuse_gpu(torch, V: np.ndarray, nbr: np.ndarray, iters: int, a: float, chunk: int) -> np.ndarray:
    v = torch.from_numpy(V).cuda()
    for _ in range(iters):
        out = torch.empty_like(v)
        for s in range(0, len(v), chunk):
            idx = torch.from_numpy(nbr[s:s + chunk]).cuda().long()  # the graph stays in RAM, one chunk at a time on the GPU
            out[s:s + chunk] = (1 - a) * v[s:s + chunk] + a * v[idx].mean(1)
        v = out
    return v.cpu().numpy()
