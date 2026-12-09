"""Frame check: render the splat from three of its real cameras beside their photos, time a vote pass.

usage: python scripts/smoke_render.py configs/example_street.yaml
Needs the config's camera path (sparse, or cameras_json) and images. Writes
<out>/smoke/smoke_render.jpg, one row per camera: photo | render. The two must show the same
view; if they do not, the PLY and the camera path are not in the same frame.
"""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import load_config
from seg.images import imread, imwrite
from seg.io_ply import read_gaussians
from seg.render import Splat, render_features, render_rgb, votes
from seg.views import image_path, real_cameras, work_size

cfg, _ = load_config(sys.argv[1])
out = Path(cfg["out"]) / "smoke"; out.mkdir(parents=True, exist_ok=True)
t = time.time(); g = read_gaussians(cfg["ply"]); print(f"PLY {len(g['means']):,} Gaussians, SH {g['sh_degree']}, {time.time()-t:.0f} s")
t = time.time(); cams = real_cameras(cfg); print(f"{len(cams)} cameras, {time.time()-t:.0f} s")
if not cams:
    sys.exit("the camera path has no cameras")
splat = Splat(g); del g
picks = [cams[i].resized(*work_size(cams[i], 960)) for i in sorted({len(cams) // 6, len(cams) // 2, 5 * len(cams) // 6})]
rows = []
for cam in picks:
    torch.cuda.synchronize(); t = time.time()
    rgb, alpha, depth = render_rgb(splat, cam)
    torch.cuda.synchronize(); dt = time.time() - t
    photo = cv2.resize(imread(image_path(cfg, cam)), (cam.width, cam.height), interpolation=cv2.INTER_AREA)
    mse = np.mean((photo.astype(np.float32) - rgb[..., ::-1].astype(np.float32)) ** 2)
    print(f"{cam.name}: render {dt*1000:.0f} ms, PSNR {10*np.log10(255**2/mse):.1f} dB, alpha mean {alpha.mean():.3f}")
    row = np.hstack([photo, rgb[..., ::-1]])
    rows.append(cv2.resize(row, (1920, round(row.shape[0] * 1920 / row.shape[1])), interpolation=cv2.INTER_AREA))
imwrite(out / "smoke_render.jpg", np.vstack(rows), 85)
print("wrote", out / "smoke_render.jpg")

cam = picks[0]
target = torch.rand(cam.height, cam.width, 6, device="cuda")
for i in range(3):
    torch.cuda.synchronize(); t = time.time()
    v = votes(splat, cam, target)
    torch.cuda.synchronize(); print(f"vote pass {i}: {(time.time()-t)*1000:.0f} ms, Gaussians with votes {(v[:,5]>0).sum().item():,}")
# check: total vote mass equals the target summed over pixels weighted by alpha
_, a = render_features(splat, cam, torch.ones(len(splat), 1, device="cuda"))
print(f"vote mass {v[:,5].sum().item():.0f} vs sum(alpha*target) {(a*target[...,5]).sum().item():.0f}")
print(f"peak VRAM {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
