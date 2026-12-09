"""Read / write standard 3DGS PLY files (binary little endian, float32 vertex properties).

The original vertex block is never modified: label output appends properties, subsets copy
whole rows, so every exported PLY still opens in LichtFeld / SuperSplat / Postshot.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

_PLY_TYPES = {"float": "<f4", "float32": "<f4", "uchar": "u1", "uint8": "u1", "int": "<i4",
              "uint": "<u4", "double": "<f8", "short": "<i2", "ushort": "<u2"}
_NP_TO_PLY = {"<f4": "float", "|u1": "uchar", "<i4": "int", "<u4": "uint"}


def read_raw(path: str | Path) -> tuple[np.memmap, list[str]]:
    """Memory-mapped vertex array plus the header comment lines."""
    with open(path, "rb") as f:
        lines = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            lines.append(line)
            if line == "end_header":
                break
        offset = f.tell()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"{path}: only binary little endian PLY is supported")
    n = None
    fields = []
    for line in lines:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            n = int(parts[2])
        elif parts and parts[0] == "element" and n is not None:
            raise ValueError(f"{path}: extra elements after vertex are not supported")
        elif parts and parts[0] == "property" and n is not None:
            fields.append((parts[2], _PLY_TYPES[parts[1]]))
    comments = [l for l in lines if l.startswith("comment")]
    return np.memmap(path, dtype=np.dtype(fields), mode="r", offset=offset, shape=(n,)), comments


def read_gaussians(path: str | Path) -> dict[str, np.ndarray]:
    """Activated Gaussian parameters as float32 arrays (means, quats wxyz, scales, opacities, sh)."""
    v, _ = read_raw(path)
    names = v.dtype.names
    n = len(v)
    g = {
        "means": np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32),
        "quats": np.stack([v[f"rot_{i}"] for i in range(4)], 1).astype(np.float32),
        "scales": np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], 1)).astype(np.float32),
        "opacities": (1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))),
    }
    dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32)[:, None, :]  # [N,1,3]
    n_rest = sum(1 for k in names if k.startswith("f_rest_"))
    if n_rest:
        rest = np.stack([v[f"f_rest_{i}"] for i in range(n_rest)], 1).astype(np.float32)
        rest = rest.reshape(n, 3, n_rest // 3).transpose(0, 2, 1)  # channel-major on disk
        g["sh"] = np.concatenate([dc, rest], 1)
    else:
        g["sh"] = dc
    g["sh_degree"] = int(round(np.sqrt(g["sh"].shape[1]))) - 1
    return g


def splat_key(means: np.ndarray) -> str:
    """Names a splat by its Gaussian centres (a hash; about 1 s for 30 M Gaussians). Files made
    from a splat (kNN graph, votes, renders) keep it, so they are not reused for another splat
    saved under the same file name."""
    return hashlib.blake2b(np.ascontiguousarray(means, np.float32).data, digest_size=16).hexdigest()


def _write(path: Path, arr: np.ndarray, comments: list[str]) -> None:
    header = ["ply", "format binary_little_endian 1.0", *comments, f"element vertex {len(arr)}"]
    for name in arr.dtype.names:
        header.append(f"property {_NP_TO_PLY[arr.dtype[name].str]} {name}")
    header.append("end_header")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        arr.tofile(f)


def write_with_properties(src: str | Path, dst: str | Path, extra: dict[str, np.ndarray],
                          mask: np.ndarray | None = None, chunk: int = 1_000_000) -> None:
    """Copy src to dst with extra per-vertex properties appended, optionally only rows in mask."""
    v, comments = read_raw(src)
    extra = {k: np.asarray(a) for k, a in extra.items()}
    dtype = np.dtype(v.dtype.descr + [(k, a.dtype.str) for k, a in extra.items()])
    idx = np.flatnonzero(mask) if mask is not None else None
    n = len(idx) if idx is not None else len(v)
    out = np.empty(n, dtype)
    for s in range(0, n, chunk):
        rows = idx[s:s + chunk] if idx is not None else slice(s, s + chunk)
        block = v[rows]
        o = out[s:s + chunk]
        for name in v.dtype.names:
            o[name] = block[name]
        for k, a in extra.items():
            o[k] = a[rows]
    _write(Path(dst), out, comments + ["comment helsinki-3dgs-seg labels"])


def write_recolored(src: str | Path, dst: str | Path, rgb: np.ndarray, chunk: int = 1_000_000) -> None:
    """Copy src with the SH DC term set to rgb (N,3 in 0..1) and higher SH zeroed (label colours)."""
    v, comments = read_raw(src)
    out = np.empty(len(v), v.dtype)
    dc = ((rgb - 0.5) / 0.28209479177387814).astype(np.float32)
    for s in range(0, len(v), chunk):
        block = np.array(v[s:s + chunk])
        for i in range(3):
            block[f"f_dc_{i}"] = dc[s:s + chunk, i]
        for name in v.dtype.names:
            if name.startswith("f_rest_"):
                block[name] = 0.0
        out[s:s + chunk] = block
    _write(Path(dst), out, comments)
