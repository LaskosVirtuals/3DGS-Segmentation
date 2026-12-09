"""SAM 3 (Meta SAM License) text-prompted score maps, one per prompt.

Per image: encode once, run every prompt on the cached features, and keep per prompt the
max over instances of (mask probability x detection score). Output is a uint8 [n_prompts,
H, W] score map (0..255), saved with seg.score_maps, at the lifting resolution: the
288x288 mask logits are upsampled straight to that size, so full-resolution masks are never
materialised. Prompts are scored each on its own, so a class = max of its prompts.

Speed: the per-prompt work (text encoder, detector, mask head) is most of the time, the image
encoder only ~0.06 s. So a prompt's text features are computed once per run, and the detector
runs `batch` prompts in one pass. Measured on an RTX 4090, 1440 px renders, 30 prompts:
1.9 s -> 0.5 s per view at 8 per pass, class label changed on 0.015 % of the pixels (bf16
rounding near the confidence threshold); +2.4 GB VRAM over one per pass.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


class Sam3Scorer:
    """tiles: 0 = automatic (one tile per ~square piece of the long side, so the processor's
    square resize does not squash portrait/landscape frames), else that many tiles.
    batch: prompts per detector pass; 0 = by the VRAM free after loading (8, 4 or 1)."""

    def __init__(self, checkpoint: str | Path, confidence: float = 0.4, device: str = "cuda", tiles: int = 0,
                 batch: int = 0):
        import sam3
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        bpe = Path(sam3.__file__).parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        model = build_sam3_image_model(bpe_path=str(bpe), checkpoint_path=str(checkpoint),
                                       load_from_HF=False, device=device, eval_mode=True)
        self.processor = Sam3Processor(model, confidence_threshold=confidence)
        self.model = model
        self.device = device
        self.tiles = tiles
        if not batch:  # 8 per pass needs about 2.4 GB more than 1 per pass, 4 about 1.1 GB (1440 px, measured)
            free = torch.cuda.mem_get_info()[0] / 1e9 if str(device).startswith("cuda") else 0.0
            batch = 8 if free >= 6 else 4 if free >= 4 else 1
        self.batch = max(1, int(batch))
        self._text: dict[str, dict] = {}  # prompt -> its text features

    def _tiles(self, h: int, w: int) -> list[tuple[int, int, int, int]]:
        """(y0, y1, x0, x1) tiles along the long side with ~8 % overlap."""
        long_, short = max(h, w), min(h, w)
        n = self.tiles or max(1, round(long_ / short))
        if n == 1:
            return [(0, h, 0, w)]
        step = long_ / n
        pad = round(0.04 * long_)
        cuts = [(max(0, round(i * step) - pad), min(long_, round((i + 1) * step) + pad)) for i in range(n)]
        return [(a, b, 0, w) if h >= w else (0, h, a, b) for a, b in cuts]

    def _text_features(self, prompts: list[str]) -> dict:
        """The prompts' text features, each encoded once per run. One prompt per encoder pass, so a
        prompt's features do not depend on which other prompts are asked for."""
        for q in prompts:
            if q not in self._text:
                self._text[q] = self.model.backbone.forward_text([q], device=self.device)
        one = [self._text[q] for q in prompts]
        return {k: torch.cat([o[k] for o in one], 0 if k == "language_mask" else 1) for k in one[0]}  # mask is batch-first

    @torch.inference_mode()
    def score(self, rgb: np.ndarray, out_hw: tuple[int, int], prompts: list[str]) -> tuple[np.ndarray, dict]:
        """rgb uint8 [H,W,3] -> uint8 [len(prompts), *out_hw] scores and per-prompt detection counts."""
        from sam3.model.data_misc import FindStage, interpolate

        p, model, dev = self.processor, self.model, self.device
        H, W = out_hw
        P = len(prompts)
        out = torch.zeros(P, H, W, device=dev)
        counts = dict.fromkeys(prompts, 0)
        sy, sx = rgb.shape[0] / H, rgb.shape[1] / W
        with torch.autocast(dev, dtype=torch.bfloat16):
            text = self._text_features(prompts)
            for y0, y1, x0, x1 in self._tiles(H, W):
                crop = rgb[round(y0 * sy):round(y1 * sy), round(x0 * sx):round(x1 * sx)]
                image = p.set_image(Image.fromarray(np.ascontiguousarray(crop)))["backbone_out"]
                for s in range(0, P, self.batch):
                    ids = torch.arange(s, min(P, s + self.batch), device=dev)
                    B = len(ids)
                    find = FindStage(img_ids=torch.zeros(B, device=dev, dtype=torch.long), text_ids=ids, input_boxes=None,
                                     input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
                    o = model.forward_grounding(backbone_out={**image, **text}, find_input=find,
                                                geometric_prompt=model._get_dummy_prompt(B), find_target=None)
                    probs = (o["pred_logits"].sigmoid() * o["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)  # [B, queries]
                    keep = probs > p.confidence_threshold
                    for b in range(B):
                        k = keep[b]
                        n = int(k.sum())
                        counts[prompts[s + b]] += n
                        if n:  # mask logits straight to the output size of the tile
                            m = interpolate(o["pred_masks"][b][k].unsqueeze(1), (y1 - y0, x1 - x0), mode="bilinear",
                                            align_corners=False).sigmoid()
                            region = out[s + b, y0:y1, x0:x1]
                            torch.maximum(region, (m[:, 0].float() * probs[b][k].float()[:, None, None]).amax(0), out=region)
        return (out * 255).round().byte().cpu().numpy(), counts
