from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image

def pick_device(prefer: str | None = None) -> str:
    if prefer:
        return prefer
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

@dataclass
class SAMConfig:
    checkpoint_path: Path
    model_type: str = "vit_b"
    points_per_side: int = 32
    pred_iou_thresh: float = 0.86
    stability_score_thresh: float = 0.92
    min_mask_region_area: int = 100


def load_sam_mask_generator(cfg: SAMConfig, device: str):
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry[cfg.model_type](checkpoint=str(cfg.checkpoint_path))
    sam.to(device=device)
    sam.eval()

    return SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=cfg.points_per_side,
        pred_iou_thresh=cfg.pred_iou_thresh,
        stability_score_thresh=cfg.stability_score_thresh,
        min_mask_region_area=cfg.min_mask_region_area,
    )

@dataclass
class CLIPConfig:
    hf_id: str = "openai/clip-vit-base-patch32"


class CLIPClassifier:

    def __init__(self, cfg: CLIPConfig, device: str, prompts: Sequence[str]):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.prompts = list(prompts)
        self.processor = CLIPProcessor.from_pretrained(cfg.hf_id)
        self.model = CLIPModel.from_pretrained(cfg.hf_id).to(device)
        self.model.eval()

        with torch.no_grad():
            text_inputs = self.processor(
                text=self.prompts, return_tensors="pt", padding=True
            ).to(device)
            text_feats = self.model.get_text_features(**text_inputs)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        self.text_feats = text_feats

    @torch.no_grad()
    def classify_crops(self, crops: Sequence[Image.Image]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(self.prompts)), dtype=np.float32)
        image_inputs = self.processor(images=list(crops), return_tensors="pt").to(
            self.device
        )
        img_feats = self.model.get_image_features(**image_inputs)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        sims = img_feats @ self.text_feats.T  # (num_crops, num_prompts)
        return sims.cpu().float().numpy()

@dataclass
class PipelineResult:
    label_map: np.ndarray
    scores: np.ndarray
    masks_raw: list = field(default_factory=list)


def _crop_for_mask(image_rgb: np.ndarray, mask: np.ndarray, pad: int = 4) -> Image.Image:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        h, w = image_rgb.shape[:2]
        return Image.fromarray(image_rgb)
    h, w = image_rgb.shape[:2]
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, h)
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, w)
    return Image.fromarray(image_rgb[y0:y1, x0:x1])


def run_zero_shot(
    image_rgb: np.ndarray,
    mask_generator,
    clip: CLIPClassifier,
    background_index: int | None = None,
    min_score: float = 0.22,
) -> PipelineResult:
    h, w = image_rgb.shape[:2]
    label_map = np.full((h, w), -1, dtype=np.int32)
    scores = np.zeros((h, w), dtype=np.float32)

    masks = mask_generator.generate(image_rgb)
    if not masks:
        return PipelineResult(label_map, scores, masks)

    masks.sort(key=lambda m: m["area"], reverse=True)

    crops = [_crop_for_mask(image_rgb, m["segmentation"]) for m in masks]
    sims = clip.classify_crops(crops)

    winners = sims.argmax(axis=1)
    winning_scores = sims.max(axis=1)

    for m, cls_idx, score in zip(masks, winners, winning_scores):
        if score < min_score:
            continue
        if background_index is not None and cls_idx == background_index:
            continue
        seg = m["segmentation"]
        keep = seg & (score > scores)
        label_map[keep] = int(cls_idx)
        scores[keep] = float(score)

    return PipelineResult(label_map, scores, masks)


_PALETTE = np.array([
    [230, 25, 75],
    [60, 180, 75],
    [0, 130, 200],
    [245, 130, 48],
    [145, 30, 180],
    [70, 240, 240],
    [240, 50, 230],
    [210, 245, 60],
], dtype=np.uint8)


def colorize_label_map(label_map: np.ndarray, alpha_bg: int = 0) -> np.ndarray:
    h, w = label_map.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    for cls in np.unique(label_map):
        if cls < 0:
            continue
        color = _PALETTE[cls % len(_PALETTE)]
        mask = label_map == cls
        out[mask, :3] = color
        out[mask, 3] = 180
    out[label_map < 0, 3] = alpha_bg
    return out


def overlay_on_image(image_rgb: np.ndarray, label_map: np.ndarray) -> np.ndarray:
    rgba_overlay = colorize_label_map(label_map)
    base = np.concatenate(
        [image_rgb, np.full(image_rgb.shape[:2] + (1,), 255, dtype=np.uint8)],
        axis=-1,
    )
    alpha = rgba_overlay[..., 3:4].astype(np.float32) / 255.0
    blended = base.astype(np.float32) * (1 - alpha) + rgba_overlay.astype(np.float32) * alpha
    return blended.clip(0, 255).astype(np.uint8)


def best_mask_for_prompt(
    image_rgb: np.ndarray,
    mask_generator,
    clip: CLIPClassifier,
    positive_index: int,
    negative_index: int | None = None,
    min_margin: float = 0.0,
) -> tuple[np.ndarray, float]:
    h, w = image_rgb.shape[:2]
    masks = mask_generator.generate(image_rgb)
    if not masks:
        return np.zeros((h, w), dtype=np.uint8), 0.0

    crops = [_crop_for_mask(image_rgb, m["segmentation"]) for m in masks]
    sims = clip.classify_crops(crops)  # (N, P)

    pos = sims[:, positive_index]
    if negative_index is not None:
        margin = pos - sims[:, negative_index]
    else:
        margin = pos

    best_idx = int(margin.argmax())
    if margin[best_idx] < min_margin:
        return np.zeros((h, w), dtype=np.uint8), float(pos[best_idx])

    return masks[best_idx]["segmentation"].astype(np.uint8), float(pos[best_idx])


CATS_DOGS_PROMPTS: Iterable[str] = (
    "a photo of a cat",
    "a photo of a dog",
    "a photo of the background",
)

KVASIR_PROMPTS: Iterable[str] = (
    "a medical endoscopic photo of a polyp",
    "a medical endoscopic photo of healthy colon tissue",
)


def load_sam_predictor(checkpoint_path: Path, model_type: str, device: str):
    from segment_anything import SamPredictor, sam_model_registry

    sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    sam.to(device=device)
    sam.eval()
    return SamPredictor(sam)


def predict_with_point(
    predictor,
    image_rgb: np.ndarray,
    point_xy: tuple[int, int],
    multimask_output: bool = True,
) -> tuple[np.ndarray, float]:
    predictor.set_image(image_rgb)
    point_coords = np.array([[point_xy[0], point_xy[1]]], dtype=np.float32)
    point_labels = np.array([1], dtype=np.int32)  # 1 = foreground
    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=multimask_output,
    )
    best = int(np.argmax(scores))
    return masks[best].astype(np.uint8), float(scores[best])


def predict_with_bbox(
    predictor,
    image_rgb: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
) -> tuple[np.ndarray, float]:
    predictor.set_image(image_rgb)
    box = np.array(bbox_xyxy, dtype=np.float32)
    masks, scores, _ = predictor.predict(
        box=box,
        multimask_output=False,
    )
    return masks[0].astype(np.uint8), float(scores[0])


def bbox_from_mask(mask: np.ndarray, pad: int = 0) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0:
        return None
    h, w = mask.shape[:2]
    x0 = max(int(xs.min()) - pad, 0)
    y0 = max(int(ys.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, w)
    y1 = min(int(ys.max()) + pad + 1, h)
    return (x0, y0, x1, y1)


def image_center_point(image_rgb: np.ndarray) -> tuple[int, int]:
    h, w = image_rgb.shape[:2]
    return (w // 2, h // 2)
