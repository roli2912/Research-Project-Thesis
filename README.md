# Zero-Shot and Fine-Tuned Foundation Models for Polyp Segmentation

Code, data-split, and figures for the bachelor's thesis
**"Zero-Shot and Fine-Tuned Foundation Models for Polyp Segmentation:
A Comparative Study of SAM and MedSAM on the Kvasir-SEG Dataset"**
(Roland Garvasuc, University of Twente, TScIT 2026).

## Headline results

Evaluated on the PraNet 100-image Kvasir-SEG test split (so directly
comparable to published baselines):

| Configuration                                      | mean Dice | mean IoU |
|----------------------------------------------------|:---------:|:--------:|
| SAM + image-centre point                           |   0.333   |  0.253   |
| SAM + GT bbox                                      |   0.778   |  0.720   |
| MedSAM + image-centre point                        |   0.014   |  0.007   |
| MedSAM + GT bbox (zero-shot)                       |   0.794   |  0.722   |
| **Fine-tuned MedSAM + GT bbox (10 ep., 4.06 M params)** | **0.885** | **0.823** |
| _U-Net (2015, supervised) — for reference_         |  ~0.818   |    —     |
| _PraNet (2020, supervised) — for reference_        |  ~0.898   |    —     |
| _Polyp-PVT (2023, supervised) — for reference_     |  ~0.917   |    —     |

Decoder-only fine-tuning of MedSAM closes most of the gap to the supervised
PraNet baseline while training only 4.06 M parameters (4.33 % of the model)
on a single 900-image dataset.

## Repository layout

```
.
├── Paper.pdf                          ← the submission
├── README.md                          ← this file
├── LICENSE                            ← MIT
├── requirements.txt                   ← Python dependencies
├── scripts/
│   ├── pipeline.py                    ← SAM / MedSAM / CLIP utilities
│   ├── metrics.py                     ← IoU, Dice, precision, recall
│   ├── download_kvasir.py             ← fetch Kvasir-SEG (~46 MB)
│   ├── download_medsam.py             ← fetch MedSAM ViT-B (SHA-256-verified)
│   ├── download_models.py             ← fetch SAM ViT-B
│   ├── setup_pranet_split.py          ← bootstrap PraNet 100-image test split
│   ├── eval_kvasir.py                 ← five-mode evaluation
│   └── finetune_medsam.py             ← mask-decoder fine-tune
├── colab/                             ← Google Colab notebooks (T4 GPU)
│   ├── 01_setup_and_downloads.ipynb
│   ├── 02_zero_shot_eval.ipynb
│   └── 03_finetune_medsam.ipynb
├── data/
│   ├── pranet_test_filenames.txt      ← canonical 100-image test split
│   └── README.md
├── results/
│   ├── within_run_epoch_curve.csv     ← per-epoch test Dice for Figure 3
│   └── README.md
└── figures/                           ← Figures 1–4 of the paper
```

## Setup

### Local (Apple Silicon or Linux/CUDA)

```bash
git clone <this repo>
cd sam-medsam-polyp-kvasir
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# segment-anything is sometimes easier from source:
pip install git+https://github.com/facebookresearch/segment-anything.git
```

### Colab (recommended — T4 GPU)

Open `colab/01_setup_and_downloads.ipynb` in Colab. The notebook installs
dependencies, downloads SAM ViT-B and MedSAM ViT-B (the latter SHA-256
verified against the Wang Lab MedSAM release), and unpacks Kvasir-SEG.

## Reproducing the headline numbers

```bash
# 0. Download dataset + checkpoints
python scripts/download_kvasir.py
python scripts/download_models.py        # SAM ViT-B
python scripts/download_medsam.py        # MedSAM ViT-B
python scripts/setup_pranet_split.py     # one-time bootstrap of test split

# 1. Five-condition zero-shot table (Table 1, rows 1–4)
for mode in sam_point sam_bbox medsam_point medsam_bbox; do
    python scripts/eval_kvasir.py --mode $mode --device cuda \
        --split-file data/pranet_test_filenames.txt
done

# 2. Fine-tune MedSAM mask decoder (10 epochs, ~75 min on T4)
python scripts/finetune_medsam.py --epochs 10 --device cuda \
    --output checkpoints/medsam_finetuned_e10.pth

# 3. Evaluate fine-tuned model (Table 1, last row)
python scripts/eval_kvasir.py --mode medsam_bbox --device cuda \
    --split-file data/pranet_test_filenames.txt \
    --medsam-ckpt checkpoints/medsam_finetuned_e10.pth \
    --out-suffix _finetuned_e10

# 4. (Optional) Within-run epoch ablation (Figure 3): save intermediate
#    checkpoints and evaluate each
python scripts/finetune_medsam.py --epochs 10 --device cuda \
    --save-every-epoch --output checkpoints/medsam_finetuned_e10curve.pth
# then re-run step 3 against each medsam_finetuned_e10curve_epoch{N}.pth
```

## Key implementation details

- **Test split:** PraNet's exact 100-image Kvasir-SEG split. Bootstrapped
  once by `setup_pranet_split.py` so the test set is bit-for-bit identical
  to PraNet, Polyp-PVT, and downstream comparisons.
- **Bounding-box prompt:** tight bbox around the GT mask with a fixed
  8-pixel pad (matches MedSAM's training prompt distribution; mismatching
  this pad value caused our first regression bug).
- **Train/val split:** PraNet's 900 training images deterministically
  split into 810 train + 90 val with `seed=0`. Per-epoch bbox jitter
  (±10 px) is non-deterministic and is the source of the ~0.014 Dice
  run-to-run variance discussed in the paper.
- **Loss / optimizer:** combined BCE + soft Dice (equal weight), Adam at
  lr 1×10⁻⁴, batch size 1, 10 epochs.
- **Frozen vs trainable:** image encoder + prompt encoder frozen; only the
  mask decoder is trained (4.06 M / 93.7 M parameters = 4.33 %).

## Acknowledgments

Supervisor: Alexia Briasouli (University of Twente).
This work builds directly on the publicly released
[SAM](https://github.com/facebookresearch/segment-anything),
[MedSAM](https://github.com/bowang-lab/MedSAM), and
[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) projects.

