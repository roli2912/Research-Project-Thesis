from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import BinaryMetrics, aggregate, binary_metrics  # noqa: E402
from pipeline import (  # noqa: E402
    CLIPConfig,
    CLIPClassifier,
    KVASIR_PROMPTS,
    SAMConfig,
    bbox_from_mask,
    best_mask_for_prompt,
    image_center_point,
    load_sam_mask_generator,
    load_sam_predictor,
    pick_device,
    predict_with_bbox,
    predict_with_point,
)

ROOT = Path(__file__).resolve().parent.parent
KVASIR_ROOT = ROOT / "data" / "kvasir-seg"
OUT_ROOT = ROOT / "outputs" / "kvasir"


def load_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path: Path) -> np.ndarray:
    m = np.array(Image.open(path).convert("L"))
    return (m > 127).astype(np.uint8)


def held_out_split(image_paths: list[Path], split: str, seed: int = 0) -> list[Path]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(image_paths))
    rng.shuffle(idx)
    split_point = int(len(image_paths) * 0.88)
    if split == "train":
        keep = idx[:split_point]
    elif split == "test":
        keep = idx[split_point:]
    else:
        return image_paths
    return [image_paths[i] for i in keep]


def split_from_file(
    image_paths: list[Path],
    split_file: Path,
    split: str,
) -> list[Path]:
    test_names = {
        line.strip() for line in split_file.read_text().splitlines()
        if line.strip()
    }
    all_names = {p.name for p in image_paths}
    missing = test_names - all_names
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} filenames from {split_file} not found in dataset. "
            f"First 3: {sorted(missing)[:3]}"
        )

    if split == "test":
        return [p for p in image_paths if p.name in test_names]
    if split == "train":
        return [p for p in image_paths if p.name not in test_names]
    return image_paths


def save_overlay(out_dir: Path, name: str, image: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    def color(mask: np.ndarray, rgb: tuple[int, int, int]) -> np.ndarray:
        overlay = np.zeros_like(image)
        overlay[mask.astype(bool)] = rgb
        return (image * 0.55 + overlay * 0.45).clip(0, 255).astype(np.uint8)

    pad = np.full((image.shape[0], 8, 3), 255, dtype=np.uint8)
    strip = np.concatenate(
        [image, pad, color(gt, (230, 25, 75)), pad, color(pred, (60, 180, 75))],
        axis=1,
    )
    Image.fromarray(strip).save(out_dir / f"{name}.png")

def make_predict_fn(mode: str, args):
    import torch
    device = pick_device(args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Requested --device cuda but no GPU is available. "
            "In Colab: Runtime -> Change runtime type -> T4 GPU, then Save, "
            "then re-run this notebook from the top."
        )
    print(f"[info] device = {device}    mode = {mode}")

    if mode == "sam_clip":
        ckpt = Path(args.sam_ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(f"SAM checkpoint missing: {ckpt}")
        print("[info] loading SAM (auto-mask generator) ...")
        mask_gen = load_sam_mask_generator(SAMConfig(checkpoint_path=ckpt, model_type="vit_b"), device)
        print("[info] loading CLIP ...")
        clip = CLIPClassifier(CLIPConfig(), device, prompts=list(KVASIR_PROMPTS))

        def predict(image, gt):
            pred, score = best_mask_for_prompt(
                image,
                mask_generator=mask_gen,
                clip=clip,
                positive_index=0,
                negative_index=1,
                min_margin=args.min_margin,
            )
            return pred, score

        return predict

    if mode in ("sam_point", "sam_bbox"):
        ckpt = Path(args.sam_ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(f"SAM checkpoint missing: {ckpt}")
        print(f"[info] loading SAM predictor (vanilla) from {ckpt.name} ...")
        predictor = load_sam_predictor(ckpt, "vit_b", device)
    elif mode in ("medsam_point", "medsam_bbox"):
        ckpt = Path(args.medsam_ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"MedSAM checkpoint missing: {ckpt}. "
                "Run: python scripts/download_medsam.py"
            )
        print(f"[info] loading MedSAM predictor from {ckpt.name} ...")
        predictor = load_sam_predictor(ckpt, "vit_b", device)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if mode.endswith("_point"):
        def predict(image, gt):
            return predict_with_point(predictor, image, image_center_point(image))
        return predict

    def predict(image, gt):
        bbox = bbox_from_mask(gt, pad=8)
        if bbox is None:
            h, w = image.shape[:2]
            bbox = (0, 0, w, h)
        return predict_with_bbox(predictor, image, bbox)

    return predict

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True,
                        choices=["sam_clip", "sam_point", "sam_bbox",
                                 "medsam_point", "medsam_bbox"],
                        help="evaluation mode")
    parser.add_argument("--sam-ckpt", default=str(ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--medsam-ckpt", default=str(ROOT / "checkpoints" / "medsam_vit_b.pth"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", default="test", choices=["train", "test", "all"])
    parser.add_argument(
        "--split-file",
        default=None,
        help="Path to a text file with test filenames (one per line). "
             "If provided, overrides the 88/12 random split — used for the "
             "PraNet/Polyp-PVT comparable split.",
    )
    parser.add_argument("--save-overlays", type=int, default=30)
    parser.add_argument("--min-margin", type=float, default=0.0,
                        help="(sam_clip only) minimum CLIP positive-vs-negative margin")
    parser.add_argument("--out-suffix", default="",
                        help="optional suffix appended to outputs/kvasir/<mode><suffix>/")
    args = parser.parse_args()

    if not KVASIR_ROOT.exists():
        print(f"[error] Kvasir-SEG not found at {KVASIR_ROOT}")
        print("        Run: python scripts/download_kvasir.py")
        return 1

    out_dir = OUT_ROOT / f"{args.mode}{args.out_suffix}"
    pred_dir = out_dir / "predictions"
    overlay_dir = out_dir / "overlays"
    pred_dir.mkdir(parents=True, exist_ok=True)

    images_all = sorted((KVASIR_ROOT / "images").glob("*.jpg"))
    if args.split_file:
        split_path = Path(args.split_file)
        if not split_path.is_absolute():
            split_path = ROOT / split_path
        if not split_path.exists():
            print(f"[error] split file not found: {split_path}")
            print("        Run: python scripts/setup_pranet_split.py")
            return 1
        images = split_from_file(images_all, split_path, args.split)
        split_label = f"{args.split}@{split_path.name}"
    else:
        images = held_out_split(images_all, args.split)
        split_label = f"{args.split}@random88_12"
    if args.limit:
        images = images[: args.limit]
    print(f"[info] evaluating {len(images)} images   split={split_label}   out={out_dir}")

    predict = make_predict_fn(args.mode, args)

    per_image: list[tuple[str, BinaryMetrics, float]] = []
    for i, img_path in enumerate(tqdm(images, desc=args.mode)):
        mask_path = KVASIR_ROOT / "masks" / img_path.name
        if not mask_path.exists():
            print(f"[warn] missing mask for {img_path.name}")
            continue
        image = load_image(img_path)
        gt = load_mask(mask_path)

        pred, score = predict(image, gt)
        m = binary_metrics(pred, gt)
        per_image.append((img_path.name, m, score))

        Image.fromarray((pred * 255).astype(np.uint8)).save(
            pred_dir / img_path.name.replace(".jpg", ".png")
        )
        if i < args.save_overlays:
            save_overlay(overlay_dir, img_path.stem, image, gt, pred)

    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "iou", "dice", "pixel_accuracy", "precision", "recall", "score"])
        for name, m, score in per_image:
            w.writerow([name, f"{m.iou:.4f}", f"{m.dice:.4f}",
                        f"{m.pixel_accuracy:.4f}", f"{m.precision:.4f}",
                        f"{m.recall:.4f}", f"{score:.4f}"])

    agg = aggregate([m for _, m, _ in per_image])
    summary_path = out_dir / "summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Kvasir-SEG zero-shot eval — mode={args.mode}\n")
        f.write(f"split={split_label}   n={agg.get('n', 0)}\n\n")
        for k in ("iou", "dice", "pixel_accuracy", "precision", "recall"):
            f.write(f"  mean_{k:16s} {agg.get(f'mean_{k}', 0):.4f}\n")
            f.write(f"  median_{k:14s} {agg.get(f'median_{k}', 0):.4f}\n")

    print(f"\n=== Results — {args.mode} ===")
    for k in ("iou", "dice", "pixel_accuracy", "precision", "recall"):
        print(f"  mean_{k:16s} {agg.get(f'mean_{k}', 0):.4f}")
    print(f"\n[done] {csv_path.relative_to(ROOT)}")
    print(f"[done] {summary_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
