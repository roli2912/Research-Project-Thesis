# `results/`

Summary CSVs that back the figures and tables in the paper. Per-image
prediction PNGs and overlays are regenerable from the eval scripts and
are not committed to the repo.

## Contents

| File | Description |
|---|---|
| `within_run_epoch_curve.csv` | Per-epoch mean Dice, median Dice, and mean IoU on the 100-image PraNet test split, computed from intermediate checkpoints of a single fine-tuning run (epochs 1, 3, 5, 7, 10). Backs Figure 3 of the paper. |

## How to regenerate

```bash
# 1. Re-train with intermediate checkpoints
python scripts/finetune_medsam.py --epochs 10 --device cuda \
    --save-every-epoch \
    --output checkpoints/medsam_finetuned_e10curve.pth

# 2. Re-evaluate each saved checkpoint on the PraNet test split
for ep in 1 3 5 7 10; do
    python scripts/eval_kvasir.py --mode medsam_bbox --device cuda \
        --split-file data/pranet_test_filenames.txt \
        --medsam-ckpt "checkpoints/medsam_finetuned_e10curve_epoch${ep}.pth" \
        --out-suffix "_e10curve_epoch${ep}"
done
```

## Caveats

The per-epoch bounding-box jitter at training time is non-deterministic;
re-running step 1 will produce results that differ by ~0.014 Dice
run-to-run (see Section 6.5 of the paper). The within-run epoch
ablation is intended as a *convergence diagnostic*, not as a re-derivation
of the headline mean Dice of 0.885 (which is from an independent
production run).
