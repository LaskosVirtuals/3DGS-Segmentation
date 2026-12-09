"""Unpack a .sog splat (PlayCanvas SOG) to a standard 3DGS .ply, so the pipeline can read it.

usage: python scripts/sog_to_ply.py scene.sog scene.ply [--force]
Uses PlayCanvas splat-transform (MIT, Node; tools/splat-transform, as scripts/make_viewer.py does).
Does nothing when the .ply is there and not older than the .sog. A .sog holds quantised values,
so the .ply holds what the .sog holds, not the splat the .sog was made from; rows are in the
.sog's order. Labels, exports and the viewer of a run on a .sog refer to this .ply.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from seg.io_ply import read_raw  # noqa: E402
from seg.splat_transform import command  # noqa: E402

args = [a for a in sys.argv[1:] if a != "--force"]
if len(args) != 2:
    sys.exit(__doc__)
src, dst = Path(args[0]), Path(args[1])
if not src.is_file():
    sys.exit(f"{src}: file not found")
if dst.is_file() and dst.stat().st_size and dst.stat().st_mtime >= src.stat().st_mtime and "--force" not in sys.argv:
    print(f"{dst.name} is up to date with {src.name}: {len(read_raw(dst)[0]):,} Gaussians")
    sys.exit(0)
splat_transform = command()
dst.parent.mkdir(parents=True, exist_ok=True)
part = dst.with_name(dst.stem + ".part.ply")  # the finished file appears in one move
print(f"unpacking {src.name} ({src.stat().st_size / 1e6:.0f} MB) ...", flush=True)
r = subprocess.run(splat_transform + ["-q", "-w", str(src), str(part)], capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
if r.returncode != 0 or not part.is_file() or part.stat().st_size == 0:
    part.unlink(missing_ok=True)
    sys.exit(f"could not unpack {src}: {(r.stderr or r.stdout).strip()[-1500:]}")
part.replace(dst)
print(f"{dst}: {len(read_raw(dst)[0]):,} Gaussians, {dst.stat().st_size / 1e9:.2f} GB")
