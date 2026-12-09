"""Class table: names, text prompts (keywords), colours and roles. Used by every stage.

Default: the five RFQ classes below. A config replaces them with a `classes:` list (inline, or
the path of a YAML file holding the list), or keeps them and changes only their prompts with a
`prompts:` block (class -> list of prompts). One class entry:

    - name: street_furniture             # letters, digits, _ and - (used in file names)
      prompts: [bench, bollard, traffic sign]
      color: [0.6, 0.2, 0.8]             # optional: RGB 0..1, 0..255 or "#9933cc"
      strip: true                        # optional: hidden by the viewer's "Hide" button
      sky: true                          # optional: hidden in top-down overview renders

class_id 0 = unknown, then 1..n in list order; on a tie the earlier class wins. Every lift run
writes its table to <run>/classes.json and later steps (export, viewer, eval) read it from there.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT = [
    {"name": "vegetation", "prompts": ["tree", "bush", "hedge", "grass"], "color": [0.10, 0.70, 0.15], "strip": True},
    {"name": "vehicle", "prompts": ["car", "van", "bus", "truck", "trailer"], "color": [0.95, 0.15, 0.10], "strip": True},
    {"name": "sky", "prompts": ["sky"], "color": [0.35, 0.65, 1.00], "sky": True},
    {"name": "ground", "prompts": ["road", "pavement", "sidewalk", "ground", "parking lot", "gravel", "soil"],
     "color": [0.80, 0.70, 0.45]},
    {"name": "building", "prompts": ["building", "house", "facade", "wall", "roof", "window", "door"],
     "color": [0.95, 0.55, 0.10]},
]
UNKNOWN_COLOR = [0.55, 0.55, 0.55]
# for classes without a colour: distinct from each other and from the defaults above
PALETTE = ["#8e44ad", "#00a8a8", "#e84393", "#2c3e94", "#b8b800", "#6d4c41", "#00c853", "#ff6f00",
           "#5c6bc0", "#c62828", "#26a69a", "#9e9d24", "#ad1457", "#4e342e", "#0277bd", "#f9a825"]
_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def _rgb(c) -> list[float]:
    if isinstance(c, str):
        h = c.lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
            raise ValueError(f"colour {c!r}: use #rrggbb or [r, g, b]")
        return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [float(x) for x in c]
    if len(c) != 3:
        raise ValueError(f"colour {c}: needs 3 values")
    return [x / 255 for x in c] if max(c) > 1 else c


@dataclass
class ClassTable:
    classes: list[dict]  # name, prompts, color, strip, sky (normalised by _check)

    def __post_init__(self):
        self.classes = _check(self.classes)

    @property
    def names(self) -> list[str]:
        """Index = class_id; 0 = unknown."""
        return ["unknown"] + [c["name"] for c in self.classes]

    @property
    def colors(self) -> list[list[float]]:
        """RGB 0..1, index = class_id."""
        return [UNKNOWN_COLOR] + [c["color"] for c in self.classes]

    @property
    def prompts(self) -> list[str]:
        """Every prompt once, in table order (a prompt may belong to several classes)."""
        return list(dict.fromkeys(p for c in self.classes for p in c["prompts"]))

    def ids(self, flag: str) -> list[int]:
        """class_ids of the classes with `flag` (strip, sky) set."""
        return [i + 1 for i, c in enumerate(self.classes) if c[flag]]

    def strip_name(self) -> str:
        return "without_" + "_".join(self.names[i] for i in self.ids("strip"))

    def signature(self) -> list:
        """What votes depend on (names and prompts, not colours or flags)."""
        return [[c["name"], c["prompts"]] for c in self.classes]

    def class_scores(self, z: dict) -> np.ndarray:
        """Per-prompt score maps (seg.score_maps) -> uint8 [n_classes, H, W]: a class's score is
        the best of its prompts' (SAM 3 scores every prompt on its own)."""
        have = {p: i for i, p in enumerate(z["prompts"])}
        missing = [p for p in self.prompts if p not in have]
        if missing:
            raise KeyError(f"score map has no {missing}; rerun the mask script (it adds only missing prompts)")
        s = z["scores"]
        out = np.zeros((len(self.classes),) + s.shape[1:], np.uint8)
        for ci, c in enumerate(self.classes):
            out[ci] = s[[have[p] for p in c["prompts"]]].max(0)
        return out

    def to_json(self) -> str:
        return json.dumps({"classes": self.classes}, indent=1)

    def save(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8")


def _check(classes: list[dict]) -> list[dict]:
    if not classes:
        raise ValueError("class table is empty")
    if len(classes) > 255:
        raise ValueError(f"{len(classes)} classes; class_id is one byte (max 255)")
    out, seen = [], set()
    used = {tuple(round(x, 3) for x in _rgb(c["color"])) for c in classes if c.get("color") is not None}
    free = (p for p in PALETTE if tuple(round(x, 3) for x in _rgb(p)) not in used)
    for c in classes:
        name = str(c.get("name", ""))
        if not _NAME.match(name):
            raise ValueError(f"class name {name!r}: use letters, digits, _ and - (e.g. street_furniture)")
        if name == "unknown" or name in seen:
            raise ValueError(f"class name {name!r} is reserved or repeated")
        seen.add(name)
        prompts = c.get("prompts")
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
            raise ValueError(f"class {name}: prompts must be a non-empty list of words or phrases")
        unknown_keys = set(c) - {"name", "prompts", "color", "strip", "sky"}
        if unknown_keys:
            raise ValueError(f"class {name}: unknown keys {sorted(unknown_keys)}")
        color = c.get("color")
        out.append({"name": name, "prompts": list(dict.fromkeys(p.strip() for p in prompts)),
                    "color": _rgb(color if color is not None else next(free, "#808080")),
                    "strip": bool(c.get("strip", False)), "sky": bool(c.get("sky", False))})
    return out


def default(prompts: dict | None = None) -> ClassTable:
    """The five default classes, optionally with a config's `prompts:` override."""
    prompts = prompts or {}
    bad = set(prompts) - {c["name"] for c in DEFAULT}
    if bad:
        raise ValueError(f"prompts: for unknown classes {sorted(bad)}; to add classes use a `classes:` list")
    return ClassTable([{**c, "prompts": prompts.get(c["name"], c["prompts"])} for c in DEFAULT])


def from_config(cfg: dict, config_dir: Path | None = None) -> ClassTable:
    """The table a config asks for: `classes:` (list, or path of a YAML list) or default + `prompts:`."""
    spec = cfg.get("classes")
    if spec is None:
        return default(cfg.get("prompts"))
    if cfg.get("prompts"):
        raise ValueError("config has both `classes:` and `prompts:`; put the prompts inside `classes:`")
    if isinstance(spec, str):
        p = Path(spec)
        if not p.is_absolute() and config_dir is not None and not p.exists():
            p = config_dir / p
        spec = yaml.safe_load(p.read_text(encoding="utf-8"))
        spec = spec.get("classes", spec) if isinstance(spec, dict) else spec
    return ClassTable(spec)


def load_config(path: str | Path) -> tuple[dict, ClassTable]:
    """(config dict, its class table) from a config YAML file."""
    path = Path(path)
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    return cfg, from_config(cfg, path.parent)


def for_run(run_dir: Path) -> ClassTable:
    """The table a run was made with: <run>/classes.json (written by scripts/run_lift.py)."""
    p = Path(run_dir) / "classes.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: not a lift run, or it did not finish (scripts/run_lift.py)")
    return ClassTable(json.loads(p.read_text(encoding="utf-8"))["classes"])
