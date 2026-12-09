"""Renders single views of a splat for the setup page's camera view.

Started by app/server.py when a camera view is first asked for, and kept running: it holds one
splat on the GPU, so the next views of that splat come at once. The server stops it when the
pipeline starts a job (the GPU is the job's then) and after a few minutes without a request.

Protocol: one JSON object per line on stdin ({ply, viewmat, K, width, height}); on stdout
b"OK" or b"ER", a uint32 length (little endian) and that many bytes: a JPEG, or the error text.
The render is the pipeline's own (seg.render.render_rgb): what SAM 3 would be shown.

With "op": "detect" (and checkpoint, classes, threshold, expand_px) the view is also given to SAM 3, as
scripts/virtual_views.py does it; with "image" (a real camera's photo) the photo is given instead,
at the camera's size, as scripts/masks_real.py does it (the splat is not needed then). The reply is JSON: {png (base64, the class colours of the
masked pixels, the rest transparent), classes [{name, color, share, detections}], masked,
threshold, seconds}. SAM 3 is loaded on the first such request and kept.
"""
import base64
import time
import json
import struct
import sys
from pathlib import Path

out = sys.stdout.buffer
sys.stdout = sys.stderr  # nothing but replies may reach the pipe (libraries print warnings)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from seg.cameras import Camera  # noqa: E402
from seg.io_ply import read_gaussians  # noqa: E402
from seg.render import Splat, render_rgb  # noqa: E402

path, splat = None, None
scorer, scorer_ck = None, None


def detect(req: dict, cam: Camera) -> bytes:
    """SAM 3 on the view, with the class table and the detection threshold of the request."""
    global scorer, scorer_ck
    from seg.classes import ClassTable
    from seg.preview import label_image
    from seg.sam3_masks import Sam3Scorer
    from seg.score_maps import expand

    t0, thr = time.time(), float(req["threshold"])
    if scorer is None or scorer_ck != req["checkpoint"]:
        scorer = None
        torch.cuda.empty_cache()
        scorer, scorer_ck = Sam3Scorer(req["checkpoint"], confidence=thr), req["checkpoint"]
    scorer.processor.confidence_threshold = thr
    table = ClassTable(req["classes"])
    if req.get("image"):  # the photo, scaled to the camera inside score(); every pixel counts
        from seg.images import imread
        rgb, alpha = imread(req["image"])[..., ::-1].copy(), None
    else:
        rgb, alpha, _ = render_rgb(load(req["ply"]), cam)
    scores, counts = scorer.score(rgb, (cam.height, cam.width), table.prompts)
    # grown by the mask expansion as the lift grows them (seg.score_maps.expand)
    cls_scores = expand(table.class_scores({"prompts": table.prompts, "scores": scores}), int(req.get("expand_px", 0)))
    # a pixel is shown when it is inside (probability 0.5) a detection that just passes the threshold
    lab = label_image(cls_scores, max(1, round(127.5 * thr)))
    if alpha is not None:
        lab[alpha < 0.5] = 0  # where the splat is empty, as in the pipeline
    lut = (np.array(table.colors) * 255).round().astype(np.uint8)  # per class_id, 0 = unknown
    bgra = np.zeros(lab.shape + (4,), np.uint8)
    bgra[..., :3] = lut[lab][..., ::-1]
    bgra[..., 3] = (lab > 0) * 255
    ok, png = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("could not encode the image")
    classes = [{"name": c["name"], "color": lut[i + 1].tolist(), "share": float((lab == i + 1).mean()),
                "detections": int(sum(counts[p] for p in c["prompts"]))} for i, c in enumerate(table.classes)]
    return json.dumps({"png": base64.b64encode(png.tobytes()).decode("ascii"), "classes": classes,
                       "masked": float((lab > 0).mean()), "threshold": thr, "expand_px": int(req.get("expand_px", 0)),
                       "seconds": round(time.time() - t0, 2)}).encode()


def load(ply: str) -> Splat:
    """The splat on the GPU, read when first needed and kept for the next requests."""
    global path, splat
    if ply != path:
        path, splat = None, None  # let go of the old splat before the new one is loaded
        torch.cuda.empty_cache()
        splat = Splat(read_gaussians(ply))
        path = ply
    return splat


for line in sys.stdin:
    try:
        req = json.loads(line)
        cam = Camera("view", np.array(req["viewmat"], float), np.array(req["K"], float), int(req["width"]), int(req["height"]))
        if req.get("op") == "detect":
            head, data = b"OK", detect(req, cam)
        else:
            rgb = render_rgb(load(req["ply"]), cam)[0]
            ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 86])
            if not ok:
                raise RuntimeError("could not encode the image")
            head, data = b"OK", jpg.tobytes()
    except Exception as e:  # the worker stays up: the next request may be fine
        if isinstance(e, torch.cuda.OutOfMemoryError):
            path, splat, scorer = None, None, None
            torch.cuda.empty_cache()
            e = RuntimeError("not enough free GPU memory for this (another program is using the GPU)")
        head, data = b"ER", str(e).encode("utf-8", "replace")
    out.write(head + struct.pack("<I", len(data)) + data)
    out.flush()
