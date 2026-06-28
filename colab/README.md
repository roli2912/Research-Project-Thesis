# Colab workflow

The project runs entirely on Google Colab (T4 GPU). Local Mac is no longer the primary compute target.

## One-time setup

1. **Upload the project to Drive.** Drag the entire `Research Project/` folder into your Google Drive at the top level, so the path in Drive is `MyDrive/Research Project/`.
2. **Open the notebook in Colab.** Right-click `01_setup_and_downloads.ipynb` in Drive → Open with → Google Colaboratory. (Install the Colab app for Drive if Drive doesn't offer it.)
3. **Switch to a GPU runtime.** In Colab: *Runtime → Change runtime type → T4 GPU → Save.*
4. **Run the notebook top to bottom.** Each section is idempotent — safe to re-run if a cell fails.

Total first-run time: ~5–10 minutes, dominated by writing ~750 MB of checkpoints to Drive. Subsequent sessions skip the downloads.

## Notebooks

| File | Purpose | Status |
|---|---|---|
| `01_setup_and_downloads.ipynb` | Mount Drive, install deps, fetch SAM + MedSAM + Kvasir-SEG, 5-image smoke test. | ready |
| `02_zero_shot_eval.ipynb` | Full 4-condition zero-shot sweep (sam_point, sam_bbox, medsam_point, medsam_bbox) on the **PraNet 100-image test split** — directly comparable to PraNet/Polyp-PVT. Includes one-time PraNet split bootstrap. Produces the week-2 milestone. | ready |
| `03_finetune_medsam.ipynb` | Fine-tune MedSAM's mask decoder on the 810-image train split (90 held out for val). 3-epoch quick test by default; bump to 10–15 once verified. Evaluates the fine-tuned checkpoint on the PraNet test split and assembles the full five-row results table. | ready |

## Troubleshooting

- **"No GPU detected"**: Runtime → Change runtime type → T4. Free Colab gives you ~12h of T4 per day.
- **MedSAM download fails (gdown rate limit)**: Use the manual-fallback cell in the notebook. Download from the printed Drive link in your browser, then upload to `MyDrive/Research Project/checkpoints/medsam_vit_b.pth`.
- **Drive runs out of space**: Project needs ~1 GB free on Drive (two checkpoints + dataset + small outputs). Free Drive gives you 15 GB.
- **Cell stays "running" forever**: Colab idle-disconnects after ~90 min. Keep the tab visible during long runs, or upgrade to Colab Pro.

## Why Drive instead of local Colab disk?

Colab's local disk is fast but is wiped at the end of each session. Drive persists across sessions, so the 5-week project doesn't re-download 750 MB every Monday morning. The throughput hit on Drive writes is acceptable for a one-time download.
