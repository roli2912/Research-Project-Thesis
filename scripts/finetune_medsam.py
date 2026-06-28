from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_kvasir import split_from_file  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
KVASIR_ROOT = ROOT / "data" / "kvasir-seg"
PRANET_SPLIT = ROOT / "data" / "pranet_test_filenames.txt"
DEFAULT_MEDSAM_CKPT = ROOT / "checkpoints" / "medsam_vit_b.pth"

def bbox_from_mask(
    mask: np.ndarray,
    pad: int = 0,
    jitter: int = 0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.array([0, 0, w, h], dtype=np.float32)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    if pad > 0:
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(w - 1, x1 + pad)
        y1 = min(h - 1, y1 + pad)

    if jitter > 0 and rng is not None:
        x0 = max(0, x0 + int(rng.integers(-jitter, jitter + 1)))
        y0 = max(0, y0 + int(rng.integers(-jitter, jitter + 1)))
        x1 = min(w - 1, x1 + int(rng.integers(-jitter, jitter + 1)))
        y1 = min(h - 1, y1 + int(rng.integers(-jitter, jitter + 1)))
        if x1 <= x0:
            x1 = x0 + 1
        if y1 <= y0:
            y1 = y0 + 1
    return np.array([x0, y0, x1, y1], dtype=np.float32)


class KvasirSegDataset(Dataset):

    def __init__(self, image_paths: list[Path], bbox_pad: int = 8,
                 bbox_jitter: int = 0, seed: int = 0):
        self.image_paths = image_paths
        self.bbox_pad = bbox_pad
        self.bbox_jitter = bbox_jitter
        self._base_seed = seed

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        mask_path = KVASIR_ROOT / "masks" / img_path.name
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)
        rng = np.random.default_rng()
        bbox = bbox_from_mask(mask, pad=self.bbox_pad, jitter=self.bbox_jitter, rng=rng)
        return image, mask, bbox, img_path.name


def collate_single(batch):
    assert len(batch) == 1
    return batch[0]

def load_medsam_for_training(checkpoint_path: Path, device: str):
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint_path))
    sam.to(device=device)

    for p in sam.image_encoder.parameters():
        p.requires_grad = False
    for p in sam.prompt_encoder.parameters():
        p.requires_grad = False
    for p in sam.mask_decoder.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in sam.mask_decoder.parameters() if p.requires_grad)
    total = sum(p.numel() for p in sam.parameters())
    print(f"[model] mask-decoder trainable params: {trainable/1e6:.2f}M / "
          f"total {total/1e6:.2f}M ({100 * trainable / total:.2f}%)")
    return sam

def preprocess_image(image_rgb: np.ndarray, sam, transform, device: str):
    orig_h, orig_w = image_rgb.shape[:2]
    image_1024 = transform.apply_image(image_rgb)  # numpy, longest side = 1024
    transformed_size = (image_1024.shape[0], image_1024.shape[1])  # before pad
    image_tensor = torch.as_tensor(image_1024, device=device).permute(2, 0, 1).contiguous()[None, :, :, :]
    image_tensor = sam.preprocess(image_tensor)  # normalize + pad to 1024x1024
    return image_tensor, (orig_h, orig_w), transformed_size


def forward_step(sam, image_rgb: np.ndarray, gt_mask: np.ndarray, bbox_orig: np.ndarray,
                 device: str, transform, train: bool):
    image_tensor, (orig_h, orig_w), transformed_size = preprocess_image(
        image_rgb, sam, transform, device,
    )

    bbox_1024 = transform.apply_boxes(bbox_orig[None, :], (orig_h, orig_w))
    bbox_tensor = torch.as_tensor(bbox_1024, dtype=torch.float, device=device)

    with torch.no_grad():
        image_embedding = sam.image_encoder(image_tensor)
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=None, boxes=bbox_tensor, masks=None,
        )

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        low_res_masks, _iou_predictions = sam.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        logits = sam.postprocess_masks(
            low_res_masks,
            input_size=transformed_size,
            original_size=(orig_h, orig_w),
        )

    gt_tensor = torch.as_tensor(gt_mask, dtype=torch.float, device=device)[None, None, :, :]
    return logits, gt_tensor

def dice_loss(pred_logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    pred = torch.sigmoid(pred_logits)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return 1 - (2 * inter + eps) / (union + eps)

def combined_loss(logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    dice = dice_loss(logits, target)
    return bce + dice, float(bce.item()), float(dice.item())

def dice_score(pred_binary: np.ndarray, target_binary: np.ndarray) -> float:
    pred = pred_binary.astype(bool)
    target = target_binary.astype(bool)
    p_sum = pred.sum()
    t_sum = target.sum()
    if p_sum == 0 and t_sum == 0:
        return 1.0
    inter = np.logical_and(pred, target).sum()
    return float(2 * inter / (p_sum + t_sum)) if (p_sum + t_sum) > 0 else 0.0

@torch.no_grad()
def validate(sam, val_dataset: KvasirSegDataset, device: str, transform) -> float:
    sam.eval()
    dices = []
    for i in range(len(val_dataset)):
        image, gt, bbox, _ = val_dataset[i]
        logits, _ = forward_step(sam, image, gt, bbox, device, transform, train=False)
        pred = (torch.sigmoid(logits) > 0.5).squeeze().cpu().numpy().astype(np.uint8)
        dices.append(dice_score(pred, gt))
    sam.train()
    return float(np.mean(dices))

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_MEDSAM_CKPT),
                        help="Path to the MedSAM checkpoint to fine-tune from.")
    parser.add_argument("--output", default=None,
                        help="Where to save the fine-tuned checkpoint. "
                             "Defaults to checkpoints/medsam_finetuned_eN.pth.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--bbox-pad", type=int, default=8,
                        help="Pad applied to bboxes before jitter. MUST match "
                             "eval_kvasir.py (which uses pad=8). If you change "
                             "this you must re-run zero-shot eval with the same "
                             "pad value or the fine-tuned row won't be comparable.")
    parser.add_argument("--bbox-jitter", type=int, default=10)
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="Fraction of train images held out for validation.")
    parser.add_argument("--split-file", default=str(PRANET_SPLIT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50,
                        help="Print loss every N training iters.")
    parser.add_argument("--save-every-epoch", action="store_true",
                        help="In addition to the best-by-val-Dice checkpoint, "
                             "save a snapshot at the END of every epoch as "
                             "<output>_epoch{N}.pth. Used for the within-run "
                             "epoch ablation (eval each on the PraNet test set "
                             "to get a clean epoch-vs-test-Dice curve).")
    args = parser.parse_args()

    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("[error] --device cuda requested but no GPU is available.")
        return 1
    print(f"[info] device = {device}")

    all_imgs = sorted((KVASIR_ROOT / "images").glob("*.jpg"))
    train_pool = split_from_file(all_imgs, Path(args.split_file), "train")  # 900
    print(f"[info] PraNet train pool: {len(train_pool)} images")

    rng = np.random.default_rng(args.seed)
    train_pool_arr = np.array(train_pool)
    perm = rng.permutation(len(train_pool_arr))
    n_val = max(1, int(len(train_pool_arr) * args.val_fraction))
    val_indices = perm[:n_val]
    train_indices = perm[n_val:]
    train_paths = [train_pool_arr[i] for i in train_indices]
    val_paths = [train_pool_arr[i] for i in val_indices]
    print(f"[info] train: {len(train_paths)}   val: {len(val_paths)}")

    train_ds = KvasirSegDataset(train_paths, bbox_pad=args.bbox_pad,
                                 bbox_jitter=args.bbox_jitter)
    val_ds = KvasirSegDataset(val_paths, bbox_pad=args.bbox_pad, bbox_jitter=0)
    train_loader = DataLoader(
        train_ds, batch_size=1, shuffle=True, collate_fn=collate_single, num_workers=0,
    )

    sam = load_medsam_for_training(Path(args.checkpoint), device)
    from segment_anything.utils.transforms import ResizeLongestSide
    transform = ResizeLongestSide(sam.image_encoder.img_size)  # 1024
    sam.train()

    optimizer = torch.optim.Adam(sam.mask_decoder.parameters(), lr=args.lr)

    output_path = Path(args.output) if args.output else \
        ROOT / "checkpoints" / f"medsam_finetuned_e{args.epochs}.pth"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = output_path.with_suffix(".history.json")
    print(f"[info] checkpoint -> {output_path}")
    print(f"[info] history    -> {history_path}")

    print("\n[eval] baseline (zero-shot MedSAM on val set) ...")
    baseline_dice = validate(sam, val_ds, device, transform)
    print(f"[eval] baseline val Dice = {baseline_dice:.4f}")

    best_val_dice = baseline_dice
    history = {"baseline_val_dice": baseline_dice, "epochs": []}

    for epoch in range(1, args.epochs + 1):
        sam.train()
        epoch_start = time.time()
        running_loss = 0.0
        running_bce = 0.0
        running_dice = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for i, (image, gt, bbox, name) in enumerate(pbar):
            logits, gt_tensor = forward_step(sam, image, gt, bbox, device, transform, train=True)
            loss, bce_val, dice_val = combined_loss(logits, gt_tensor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_bce += bce_val
            running_dice += dice_val
            if (i + 1) % args.log_every == 0:
                pbar.set_postfix({
                    "loss": f"{running_loss / (i + 1):.4f}",
                    "bce":  f"{running_bce / (i + 1):.4f}",
                    "dice_loss": f"{running_dice / (i + 1):.4f}",
                })

        n_iters = len(train_loader)
        mean_loss = running_loss / n_iters
        mean_bce = running_bce / n_iters
        mean_dice_loss = running_dice / n_iters

        val_dice = validate(sam, val_ds, device, transform)
        epoch_secs = time.time() - epoch_start
        is_best = val_dice > best_val_dice
        marker = "  ★ NEW BEST" if is_best else ""
        print(f"[epoch {epoch}] loss={mean_loss:.4f}  bce={mean_bce:.4f}  "
              f"dice_loss={mean_dice_loss:.4f}  val_dice={val_dice:.4f}  "
              f"({epoch_secs:.1f}s){marker}")

        history["epochs"].append({
            "epoch": epoch, "train_loss": mean_loss, "train_bce": mean_bce,
            "train_dice_loss": mean_dice_loss, "val_dice": val_dice,
            "secs": epoch_secs,
        })
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        if is_best:
            best_val_dice = val_dice
            torch.save(sam.state_dict(), output_path)
            print(f"[save] best checkpoint -> {output_path} (val_dice={val_dice:.4f})")

        if args.save_every_epoch:
            epoch_ckpt = output_path.with_name(
                f"{output_path.stem}_epoch{epoch}{output_path.suffix}"
            )
            torch.save(sam.state_dict(), epoch_ckpt)
            print(f"[save] epoch-{epoch} snapshot -> {epoch_ckpt}")

    print(f"\n[done] best val Dice = {best_val_dice:.4f}")
    print(f"[done] baseline val Dice was = {baseline_dice:.4f}")
    print(f"[done] improvement = {best_val_dice - baseline_dice:+.4f}")
    try:
        display_ckpt = str(output_path.relative_to(ROOT))
    except ValueError:
        display_ckpt = str(output_path)
    print(f"\nNext step — eval on the held-out PraNet test set:")
    print(f"  python scripts/eval_kvasir.py --mode medsam_bbox --device cuda \\")
    print(f"    --split-file data/pranet_test_filenames.txt \\")
    print(f"    --medsam-ckpt {display_ckpt} \\")
    print(f"    --out-suffix _finetuned_e{args.epochs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
