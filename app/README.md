# Pipeline UI

The local browser interface of the pipeline. Installation, starting it and the step-by-step
tutorial are in the [Finnish README](../README.fi.md#pikaopas-käyttöliittymä); this page
adds what the tutorial leaves out, and how the app is built. The server listens on 127.0.0.1
only and accepts requests only from its own page, so the data stays on this PC.

## Using it

- **Dropped files** are used where they are, nothing is copied. A browser does not say where
  a dropped file is, so the server looks for it by name, size and date in the open File
  Explorer windows, the desktop, Downloads and the folders of the other inputs. If it is not
  found, use the box's button instead.
- **Class presets**: *Default*, *Aerial*, *Street detailed*, *Vegetation split* and the ones
  saved with *Save as preset* (these can be deleted). *Undo* brings back the table as it was
  before a preset was loaded.
- **Camera placements**: a number changes by dragging it sideways (Shift: slower); a click
  still lets you type. *Horizon tilt*: each position also has 8 nearly level views, so the
  sky and distant trees are seen.
- **3D preview**: a virtual camera position can be dragged (it keeps its depth), selected and
  deleted with the Delete key. Moved positions are yellow. With real cameras (photos or a
  camera path) the positions are locked: up / down steps along the route, left / right through
  the faces of a 360 frame. RealityScan cameras are approximate until the first run has
  calibrated them.
- **Detection sensitivity** (under the 3D views): the *SAM 3 detection threshold* (0.4 by
  default; a change redoes the SAM 3 step of the next run) and the *SAM 3 mask expansion*
  (0–30 px, 0 by default): every class's mask grown by that many pixels before the lift
  (`run_lift.py --expand-px`). It redoes only the lift; *Detect* shows it on the view.
- **Process → Advanced settings**: the *minimum masked cover* (0.03 by default), how much of
  what was seen of a Gaussian must be inside a mask before it gets a class; higher leaves more
  unknown. *Show in 3D* shows its effect on the last run at once, and *Export now* applies it
  from the saved votes without running SAM 3 again.
- **While a job runs** Windows does not go to sleep by itself (`keep_awake` in `app/server.py`;
  the screen may turn off). The time left of the SAM 3 steps follows the median time of the
  last 20 views (`seg/progress.py`), so a slow first view or a pause does not stretch it.
- **Run time**: each step shows how long it took, the step list the total when the job has
  ended, and the log the start time of every step and job and their durations. The Results tab
  shows the last run's step times of the splat (`run_times.json` in its output folder; real clock
  time, so a pause is in it).
- **Queue** (side panel): hollow = not run yet, green = done with the present settings,
  red = last run failed, magenta = waiting or running. Changing a project's settings after its
  run makes it hollow again. *Run queue* runs the hollow ones from top to bottom; failed ones
  are run by opening them.
- **Top bar**: *Eng / Fin* language, light or dark, and the gear for the **settings**: the
  SAM 3 checkpoint file and *Play a sound when a run is done* (played by this PC, so it is
  heard with the page closed; a lower sound means a run failed).

## How it works

`app/server.py` serves the page and a small JSON API and runs one job at a time (the GPU is
shared). Each step is a pipeline script run as a subprocess with a generated `config.yaml`, so
the UI runs exactly what the command line runs:

| Step | Script |
|---|---|
| .sog to .ply (when the splat is a .sog) | `scripts/sog_to_ply.py` |
| Import RealityScan | `scripts/import_realityscan.py` |
| SAM 3 on photos | `scripts/masks_real.py` |
| Virtual views / views at the real poses | `scripts/virtual_views.py` |
| Lift | `scripts/run_lift.py` (run name `seg`) |
| Count objects | `scripts/count_objects.py` |
| Viewer | `scripts/make_viewer.py` |
| Export | `scripts/export_run.py` |

Other parts: `app/preview.py` (the 3D preview, placing cameras with `seg/virtual_cameras.py`
so it shows what the run will use), `app/render_worker.py` (a helper process holding the splat
and SAM 3 on the GPU for the camera view and *Detect*; stopped while a run goes and after four
idle minutes), `app/cover.py` (the minimum masked cover preview) and `app/sound.py`.

Files (`app_data/` and `logs/` are not in git):

- `app_data/projects.json`, `app_data/projects/<id>/project.json`: the projects; moved and
  deleted cameras are `moved` and `removed` there.
- `app_data/settings.json`, `app_data/class_presets/`, `app_data/preview_cache/`.
- `<splat name>_segmentation/` next to each splat: `config.yaml`, the run (`seg/`, labels as
  `class_id.npy` and `class_conf.npy`), the views, `viewer_seg/`, `export/` and
  `logs/last_run.json` (what the last run was made with; the queue colour comes from it).

When a splat file or its cameras change, the next run redoes what was made from them (renders,
votes and the neighbour graph keep a key of their splat).

## Translations

English is in the code; `static/fi.js` holds the Finnish of the page (`t('...')`,
`static/i18n.js`) and `app/lang.py` the Finnish of the server's messages (`T("...")`). A text
missing in Finnish is shown in English and listed in `window.i18nMissing` (browser console).
Class names and SAM 3 prompts are data and stay English: SAM 3 does not recognise Finnish words.
