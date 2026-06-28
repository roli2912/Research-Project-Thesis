# `data/`

This directory holds the dataset and the canonical test-split definition.

## Contents

| File | Description |
|---|---|
| `pranet_test_filenames.txt` | 100 image filenames defining the PraNet Kvasir-SEG test split (one filename per line). Generated once by `scripts/setup_pranet_split.py`, which downloads PraNet's `TestDataset.zip`, extracts the filenames in `TestDataset/Kvasir/images/`, cross-checks them against the local Kvasir-SEG download, and writes this file. The test set is therefore bit-for-bit identical to the one used by PraNet, Polyp-PVT and the downstream literature. |
| `kvasir-seg/` (not in git) | The Kvasir-SEG dataset itself (1,000 colonoscopy images + binary masks). Fetched by `scripts/download_kvasir.py` from <https://datasets.simula.no/kvasir-seg/>.|

## How the test split is used

Every evaluation script in `scripts/eval_kvasir.py` accepts a
`--split-file data/pranet_test_filenames.txt` flag. With this flag, the
script splits the 1,000 Kvasir-SEG images into the **100 listed images
as `test`** and the **remaining 900 as `train`**. Training and validation
in `scripts/finetune_medsam.py` are then further drawn from the
900-image `train` set with a deterministic random seed (`seed=0`,
810 train / 90 val).
