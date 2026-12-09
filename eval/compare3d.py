"""Per-Gaussian agreement between two labelled runs (opacity-weighted).

usage: python eval/compare3d.py configs/example_street.yaml t2_all t1_virtual
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.classes import for_run, load_config
from seg.io_ply import read_raw

cfg, _ = load_config(sys.argv[1]); root = Path(cfg["out"]); ra, rb = sys.argv[2], sys.argv[3]
names = for_run(root / ra).names
if for_run(root / rb).names != names:
    sys.exit(f"{ra} and {rb} have different classes; compare runs made with the same class table")
a = np.load(root / ra / "class_id.npy"); b = np.load(root / rb / "class_id.npy")
v, _ = read_raw(cfg["ply"]); w = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
K = len(names)
M = np.bincount(a.astype(np.int64) * K + b, weights=w, minlength=K * K).reshape(K, K) / w.sum()
res = {"rows": ra, "cols": rb, "classes": names, "agreement": float(np.trace(M)),
       "agreement_labelled_both": float(np.trace(M[1:, 1:]) / M[1:, 1:].sum()), "matrix": M.round(5).tolist()}
print(f"opacity-weighted share, rows {ra} x cols {rb}")
print("            " + " ".join(f"{n[:9]:>9}" for n in names))
for i, n in enumerate(names):
    print(f"{n[:11]:>11} " + " ".join(f"{100 * x:8.2f}%" for x in M[i]))
print(f"agreement {100 * res['agreement']:.1f} %, where both labelled {100 * res['agreement_labelled_both']:.1f} %")
(root / f"compare3d_{ra}_vs_{rb}.json").write_text(json.dumps(res, indent=1))
