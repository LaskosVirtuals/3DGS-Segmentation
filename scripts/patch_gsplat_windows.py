"""Patch gsplat 1.5.3 sources so they JIT-compile on Windows with torch 2.11 + CUDA 12.8.

Windows' rpcndr.h does `#define small char`, which breaks the `bool small` parameter in
torch's c10/cuda/CUDACachingAllocator.h. Undefine it right before that include.
Idempotent; run once after `pip install gsplat==1.5.3`.
"""
from pathlib import Path

import gsplat

INCLUDE = "#include <c10/cuda/CUDACachingAllocator.h>"
FIX = "#ifdef small\n#undef small\n#endif\n"
root = Path(gsplat.__file__).parent / "cuda"
for f in sorted(root.rglob("*")):
    if f.suffix not in (".cu", ".cpp", ".h", ".cuh"):
        continue
    s = f.read_text(encoding="utf-8")
    if INCLUDE in s and FIX + INCLUDE not in s:
        f.write_text(s.replace(INCLUDE, FIX + INCLUDE), encoding="utf-8")
        print("patched", f.relative_to(root))

# gsplat passes the GCC-only "-Wno-attributes" (and "-O3") to cl.exe for the .cpp files.
backend = root / "_backend.py"
s = backend.read_text(encoding="utf-8")
OLD = 'extra_cflags = [opt_level, "-Wno-attributes"]'
NEW = 'extra_cflags = ["/O2", "/std:c++17"] if os.name == "nt" else [opt_level, "-Wno-attributes"]'
if OLD in s:
    backend.write_text(s.replace(OLD, NEW), encoding="utf-8")
    print("patched _backend.py")

# On every import torch re-runs ninja with the *current* environment, so a plain shell
# (no VS, a different CUDA_HOME) triggers a failing rebuild. On Windows load the built
# .pyd directly; scripts/build_gsplat.py sets GSPLAT_REBUILD=1 to compile.
s = backend.read_text(encoding="utf-8")
OLD = '        if os.path.exists(os.path.join(build_dir, f"{name}.so")) or os.path.exists('
NEW = ('        if os.name == "nt" and not os.environ.get("GSPLAT_REBUILD") and os.path.exists(\n'
       '            os.path.join(build_dir, f"{name}.pyd")\n'
       '        ):\n'
       '            _C = _import_module_from_library(name, build_dir, True)\n'
       '        elif os.path.exists(os.path.join(build_dir, f"{name}.so")) or os.path.exists(')
if "GSPLAT_REBUILD" not in s and OLD in s:
    backend.write_text(s.replace(OLD, NEW), encoding="utf-8")
    print("patched _backend.py loader")
