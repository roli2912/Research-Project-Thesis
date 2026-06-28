from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image

# Make scripts/ importable when running the file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (  # noqa: E402
    CATS_DOGS_PROMPTS,
    CLIPConfig,
    CLIPClassifier,
    SAMConfig,
    load_sam_mask_generator,
    overlay_on_image,
    pick_device,
    run_zero_shot,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "cats_dogs"
IMG_DIR = ROOT / "data" / "cats_dogs_demo"

SAMPLE_IMAGES = {
    "dog.jpg": "https://raw.githubusercontent.com/facebookresearch/segment-anything/main/notebooks/images/dog.jpg",
    "truck.jpg": "https://raw.githubusercontent.com/facebookresearch/segment-anything/main/notebooks/images/truck.jpg",
    "groceries.jpg": "https://raw.githubusercontent.com/facebookresearch/segment-anything/main/notebooks/images/groceries.jpg",
}


def ensure_samples() -> list[Path]:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, url in SAMPLE_IMAGES.items():
        p = IMG_DIR / name
        if not p.exists():
            print(f"[download] {url}")
            try:
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                p.write_bytes(r.content)
            except Exception as e:
                print(f"  [skip] {name}: {e}")
                continue
        paths.append(p)
    if not paths:
        raise RuntimeError(
            "No sample images available. Pass --image /path/to/your.jpg instead."
        )
    return paths


def load_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None, help="single image override")
    parser.add_argument("--sam-ckpt", type=str, default=str(ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"))
    parser.add_argument("--device", type=str, default=None, help="mps|cuda|cpu")
    parser.add_argument("--min-score", type=float, default=0.22)
    args = parser.parse_args()

    ckpt = Path(args.sam_ckpt)
    if not ckpt.exists():
        print(f"[error] SAM checkpoint not found at {ckpt}")
        print("        Run: python scripts/download_models.py")
        return 1

    device = pick_device(args.device)
    print(f"[info] device = {device}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.image:
        image_paths = [Path(args.image)]
    else:
        image_paths = ensure_samples()

    print("[info] loading SAM ...")
    mask_gen = load_sam_mask_generator(
        SAMConfig(checkpoint_path=ckpt, model_type="vit_b"), device
    )

    print("[info] loading CLIP ...")
    prompts = list(CATS_DOGS_PROMPTS)
    clip = CLIPClassifier(CLIPConfig(), device, prompts=prompts)
    background_index = prompts.index("a photo of the background")

    for img_path in image_paths:
        print(f"[run] {img_path.name}")
        img = load_image(img_path)
        result = run_zero_shot(
            img,
            mask_generator=mask_gen,
            clip=clip,
            background_index=background_index,
            min_score=args.min_score,
        )

        overlay = overlay_on_image(img, result.label_map)
        out_path = OUT_DIR / f"{img_path.stem}_overlay.png"
        Image.fromarray(overlay).save(out_path)

        counts = {
            prompts[i]: int((result.label_map == i).sum())
            for i in range(len(prompts))
            if (result.label_map == i).any()
        }
        print(f"  saved {out_path.relative_to(ROOT)}   pixel counts: {counts}")

    print(f"\n[done] overlays written to {OUT_DIR.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
