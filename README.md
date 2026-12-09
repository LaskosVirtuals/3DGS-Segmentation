# 3dgs segmentation

Suomeksi: [README.fi.md](README.fi.md), with a short illustrated tutorial of the browser UI.

Per-class segmentation of an existing 3D Gaussian Splatting PLY (vegetation, vehicle, sky,
ground, building) by lifting SAM 3 text-prompt masks onto the Gaussians. Runs locally on one
NVIDIA GPU; nothing is trained. Developed for the City of Helsinki "3DGS-aineistojen
segmentointikokeilu 2026".

Two ways to get 2D views to segment:

- **Real images** (route A'): the images and COLMAP poses the splat was trained from.
- **Virtual views** (route A): cameras generated from the PLY alone (street-level rigs on
  free ground cells, optional elevated ring), rendered with gsplat.

Both feed the same lifting step: every view is rendered once with a zero "colour" per
Gaussian and the class score image is back-propagated, which gives each Gaussian its exact
alpha-blending-weighted vote per class. Votes are diffused over the 3D 16-nearest-neighbour
graph, and the argmax becomes `class_id` (0 = unknown when no class wins clearly).

## Setup (Windows, NVIDIA)

Requirements: an NVIDIA driver, Python 3.12 (3.12.10 is the last one with a Windows installer:
https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe), CUDA toolkit **12.8**,
Visual Studio 2022 or its Build Tools with the C++ workload (Visual Studio 2026 does not work
with CUDA 12.8), Node.js, and the SAM 3 checkpoint `sam3.pt` from https://huggingface.co/facebook/sam3
(access must be requested; put it in `models\`). When Python, Visual Studio or CUDA is missing,
`install.bat` offers to install it: Python for the current user; the Build Tools (C++ workload
with its recommended components) and the CUDA packages the gsplat build uses
(`nvcc cudart thrust nvtx`) system-wide, with administrator rights. The Finnish README.fi.md has
the download links and a step-by-step guide.

**Without the command line:** download the repository as a ZIP (GitHub: Code, Download ZIP),
unpack it and double-click `install.bat`. It checks the requirements, makes `.venv`, installs
the packages, downloads the SAM 3 code (pinned commit), compiles gsplat for the GPU, installs
splat-transform and checks the result. Run it again after fixing a reported problem: finished
steps are skipped.

By hand, the same steps:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install numpy==1.26.4 scipy==1.15.3 opencv-python==4.11.0.86 pillow pycolmap pyyaml tqdm ninja
$env:BUILD_NO_CUDA=1; .\.venv\Scripts\python -m pip install gsplat==1.5.3; Remove-Item Env:BUILD_NO_CUDA
git clone https://github.com/facebookresearch/sam3 third_party/sam3
git -C third_party/sam3 checkout 5f8e0647a147089f350f6b0feb03985f31cac94f
.\.venv\Scripts\python -m pip install -e third_party/sam3 einops psutil pycocotools hydra-core omegaconf "triton-windows>=3.8,<3.9"
.\.venv\Scripts\python scripts\patch_gsplat_windows.py      # 3 small Windows build fixes, idempotent
scripts\vsenv.bat .venv\Scripts\python scripts\build_gsplat.py   # compiles gsplat once, ~1.5 min
npm install --prefix tools/splat-transform   # Node.js: SOG files for the viewer, .sog input
```

CUDA 13.x does not work for the gsplat build (nvcc 13.3 and MSVC mangle two long function
signatures differently, so the link fails). `scripts/vsenv.bat` finds CUDA 12.8 (the
installer's `CUDA_PATH_V12_8`, else the default folder), Visual Studio 2022 (vswhere) and the
GPU architecture (nvidia-smi) by itself, and ignores a `CUDA_HOME`/`CUDA_PATH` set to another
version; `SEG_CUDA_HOME` overrides the toolkit folder.

## Run

The browser UI (`app\start.bat`, described in `app/README.md`) runs the scripts below with a
config it writes itself. By hand: copy `configs/example_street.yaml` and set the paths. The PLY and the COLMAP model must be in the
same frame (a PLY moved, rotated or scaled in a viewer after training is not; retrain or
export without the transform).

```powershell
$py = ".\.venv\Scripts\python"
$cfg = "configs\example_street.yaml"
& $py scripts\smoke_render.py $cfg                     # render vs photo check: <out>\smoke\smoke_render.jpg
# Route A' (real images)
& $py scripts\masks_real.py $cfg                       # SAM 3 on every image (~1.5 s/image, RTX 4090)
& $py scripts\run_lift.py $cfg --source real --split all --name t2_all
# Route A (PLY only)
& $py scripts\virtual_views.py $cfg --name virtual --aerial
& $py scripts\run_lift.py $cfg --source virtual --name t1_virtual
# Labelled PLY files of a run
& $py scripts\export_run.py $cfg t2_all --dest D:\exports\my_scene --embedded --without vegetation vehicle
# Evaluation (held-out odd frames; lift on even frames first)
& $py scripts\run_lift.py $cfg --source real --split even --name t2_even
& $py eval\eval2d.py $cfg --runs t2_even t1_virtual --split odd
& $py eval\compare3d.py $cfg t2_all t1_virtual
& $py eval\overview.py $cfg t2_all t1_virtual
```

Outputs per run in `<out>/<name>/`: `class_id.npy` (one byte per Gaussian in the order of the
source PLY, 0 = unknown) and `class_conf.npy`, `classes.json` (the class table of the run),
`stats.json`, `votes_raw.npy`. The run holds no .ply. `scripts/export_run.py` writes the .ply
files from the source PLY and the two arrays, every file with `class_id` (uchar) and
`class_conf` (float) appended to the original Gaussians:

- `--embedded`: `<prefix>_labels.ply`, every Gaussian
- `--classes vehicle building`: `<prefix>_<class>.ply`, one file per listed class
- `--without vegetation vehicle`: `<prefix>_without_vegetation_vehicle.ply`, all but the listed classes

`<prefix>_export.json` lists what was written (`--prefix`, default the run name).

A run's votes and the neighbour graph (`<out>/knn16.npy`) are reused only for the splat they
were made from, and the renders of `virtual_views.py` likewise: each keeps a key of the splat
beside it, so a splat replaced under the same file name is noticed and the work is redone.
Paths may hold letters like ä and ö (images are read and written through `seg/images.py`,
because OpenCV's own file functions fail on such paths on Windows without an error).

Split portrait/landscape frames into square tiles for SAM 3 with `sam3_tiles` (0 = one tile
per long/short ratio). SAM 3 runs several prompts per pass: `sam3_batch` (0 = chosen from the
free VRAM: 8, 4 or 1; 8 per pass needs about 2.4 GB more than 1 and is about 4x faster).
`sam3_threshold` (0.4): how sure SAM 3 must be of a detection before its mask counts. The score
maps record the threshold they were made with, and the mask scripts redo the maps made with
another one; lift again after that under a new run name (run_lift.py reuses a run's votes).

### Your own classes and keywords

The default classes are vegetation, vehicle, sky, ground and building (`seg/classes.py`). A
config changes them in one of two ways:

```yaml
# 1) keep the five classes, change their keywords
prompts:
  vehicle: [car, van, bus, truck, trailer, excavator]

# 2) your own class list, inline or in a file (example: configs/classes/street_detailed.yaml)
classes: configs/classes/street_detailed.yaml
classes:
  - {name: tree, prompts: [tree], color: "#1a9926", strip: true}
  - {name: street_furniture, prompts: [bench, bollard, traffic sign]}
  - {name: sky, prompts: [sky], sky: true}
```

`strip: true` classes are hidden by the viewer's "Hide" button; `sky: true` classes are hidden
in top-down renders. Up to 255 classes.

SAM 3 score maps are stored **per keyword** (`seg/score_maps.py`) and combined into classes at
lift time. Re-running `masks_real.py` / `virtual_views.py` after adding keywords scores only the
new ones (~0.9 s/image for 5 new keywords on Kuuro, mostly the image encoding); moving keywords
between classes, renaming or recolouring classes needs no SAM 3 at all, only `run_lift.py`
again. `run_lift.py` re-lifts by itself when the run's votes were made with other classes or
keywords. Score maps in the format of October 2026 (5 class maps per image) are no longer
read: the mask scripts redo them when run again.

Choosing keywords: write them in English (SAM 3 finds nothing with Finnish words: 16 word
pairs tested on 32 images, `app/README.md`). Short nouns work best; adjectives ("old tree")
mostly do not change what SAM 3 finds. Classes compete for each Gaussian, so a keyword in two classes splits its votes
(more unknown); keep each keyword in one class. Thin objects (poles, signs) are few Gaussians:
check them in the viewer. Cost on the RTX 4090 (with another GPU job running): ~0.5 s image
encoding + ~0.08 s per keyword per 960 px image; storage ~0.9 GB per 1000 images for 24
keywords at 960 px.

### RealityScan cameras and aerial captures

```powershell
$cfg = "configs\example_aerial.yaml"   # keys: ply, rs_csv, rs_sparse, rs_images, rs_long_side
& $py scripts\import_realityscan.py $cfg                # frame fit, offset calibration, undistorted photos
& $py scripts\masks_real.py $cfg --size 1920
& $py scripts\run_lift.py $cfg --source real --split all --name t2_all_m --size 1920
& $py scripts\virtual_views.py $cfg --name virtual_aerial --rig aerial --horizon 5   # 120 positions x 17 views, 70 m up
& $py scripts\run_lift.py $cfg --source virtual --views-dir virtual_aerial --name t1_aerial_m
& $py eval\camera_map.py $cfg t2_all_m --sets virtual_aerial
```

The importer writes `<out>/rs_import/cameras.json` (read through `cameras_json:` in the
config) and checks itself: `check.jpg` shows photo | render | blend, and it stops if fewer
than 5 cameras relocalise. Look at `check.jpg` before running SAM 3.
`--horizon 5` adds 8 almost level views per position to the 8 obliques and the nadir: the
obliques never show the sky or the trees beyond the scene.

A Gaussian's class is decided by the share of its masked votes (`seg/lift.decide`), so views
where SAM 3 masked nothing at it do not count against the class. `run_lift.py --min-cover`
(default 0.1; the pipeline UI and the Maunula deliverable use 0.03) is the least share of the
seen weight that must be masked: higher = fewer labels on thin evidence, more unknown.
`--votes-from <run>` re-decides from another run's votes in seconds.
`--expand-px N` grows every class's SAM 3 mask by N pixels of the score maps before the lift
(default 0); the maps on disk are not changed, so only the lift is redone. On Maunula, 3 and 5 px
gave 4.0 % and 4.7 % unknown against 3.4 % at 0: overlapping grown masks of neighbouring classes
leave more Gaussians without a clear winner, so use it for thin objects that SAM 3 under-masks.
Run SAM 3 jobs one at a time: two at once next to other GPU programs can fill 24 GB and
hang without an error.

## Viewer (PlayCanvas, local)

```powershell
& $py scripts\make_viewer.py $cfg t2_all cam0_frame_000060_pinhole0.jpg   # last arg: optional start camera
<out>\viewer_t2_all\serve.bat                                              # opens http://localhost:8765/
```

Each class is loaded as its own splat (SOG, ~10x smaller than PLY; converted with PlayCanvas
splat-transform, `tools/splat-transform`), once in real colours and once in class colours. Checkboxes
toggle classes, "Colour by class" switches the set. The PlayCanvas engine (MIT) is bundled
in `viewer/lib`, so the viewer works offline. `serve.py` is needed because Python's default
server sends `.mjs` as text/plain on Windows and browsers then refuse to run it.

## Licences of the components

| Component | Licence | Use |
|---|---|---|
| gsplat 1.5.3 | Apache 2.0 | rendering and vote passes |
| SAM 3 code and weights | Meta SAM License (custom, permissive with use restrictions) | |
| PyTorch | BSD-3 | |
| pycolmap | BSD-3 | camera import |
| NumPy, SciPy, OpenCV | BSD / Apache 2.0 | |
| PlayCanvas engine, splat-transform | MIT | viewer; SOG conversion (Node.js) |
| this repository | Apache 2.0, © 2026 Laskos Virtuals Oy, see [LICENSE](LICENSE) and [NOTICE](NOTICE) | provided as is, without warranty or liability (LICENSE sections 7 and 8) |
