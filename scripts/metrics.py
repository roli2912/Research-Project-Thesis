from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BinaryMetrics:
    iou: float
    dice: float
    pixel_accuracy: float
    precision: float
    recall: float

    def as_dict(self) -> dict:
        return {
            "iou": self.iou,
            "dice": self.dice,
            "pixel_accuracy": self.pixel_accuracy,
            "precision": self.precision,
            "recall": self.recall,
        }


def _as_bool(x: np.ndarray) -> np.ndarray:
    return x.astype(bool) if x.dtype != bool else x


def binary_metrics(pred: np.ndarray, gt: np.ndarray) -> BinaryMetrics:
    pred = _as_bool(pred)
    gt = _as_bool(gt)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())

    if pred_sum == 0 and gt_sum == 0:
        iou = 1.0
        dice = 1.0
    elif union == 0:
        iou = 0.0
        dice = 0.0
    else:
        iou = inter / union
        dice = 2 * inter / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 0.0

    total = pred.size
    tp = inter
    tn = np.logical_and(~pred, ~gt).sum()
    pixel_acc = (tp + tn) / total if total > 0 else 0.0

    precision = tp / pred_sum if pred_sum > 0 else (1.0 if gt_sum == 0 else 0.0)
    recall = tp / gt_sum if gt_sum > 0 else (1.0 if pred_sum == 0 else 0.0)

    return BinaryMetrics(
        iou=float(iou),
        dice=float(dice),
        pixel_accuracy=float(pixel_acc),
        precision=float(precision),
        recall=float(recall),
    )


def aggregate(metrics_list: list[BinaryMetrics]) -> dict:
    if not metrics_list:
        return {}
    keys = ("iou", "dice", "pixel_accuracy", "precision", "recall")
    agg: dict = {}
    for k in keys:
        vals = [getattr(m, k) for m in metrics_list]
        agg[f"mean_{k}"] = float(np.mean(vals))
        agg[f"median_{k}"] = float(np.median(vals))
    agg["n"] = len(metrics_list)
    return agg
