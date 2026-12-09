"""Compile gsplat's CUDA kernels once (run through scripts/vsenv.bat)."""
import os
import time
os.environ["GSPLAT_REBUILD"] = "1"
t = time.time()
from gsplat.cuda._backend import _C
print("gsplat CUDA extension:", _C, f"({time.time() - t:.0f} s)")
