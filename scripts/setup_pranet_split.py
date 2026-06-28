from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
KVASIR_ROOT = DATA_DIR / "kvasir-seg"
PRANET_ZIP = DATA_DIR / "pranet_testdataset.zip"
PRANET_EXTRACT = DATA_DIR / "_pranet_testdataset_tmp"
SPLIT_FILE = DATA_DIR / "pranet_test_filenames.txt"

PRANET_GDRIVE_ID = "1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao"


def main() -> int:
    if SPLIT_FILE.exists():
        n = sum(1 for _ in SPLIT_FILE.open())
        print(f"[skip] {SPLIT_FILE} already exists ({n} filenames)")
        return 0

    if not KVASIR_ROOT.exists():
        print(f"[error] Kvasir-SEG not found at {KVASIR_ROOT}")
        print("        Run: python scripts/download_kvasir.py")
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if PRANET_ZIP.exists() and PRANET_ZIP.stat().st_size > 100_000_000:
        print(f"[skip] {PRANET_ZIP.name} already downloaded "
              f"({PRANET_ZIP.stat().st_size/1e6:.1f} MB)")
    else:
        try:
            import gdown
        except ImportError:
            print("[error] gdown not installed. Run: pip install gdown")
            return 1
        print(f"[download] PraNet TestDataset.zip from Google Drive")
        try:
            gdown.download(id=PRANET_GDRIVE_ID, output=str(PRANET_ZIP), quiet=False)
        except Exception as e:
            print(f"[error] gdown failed: {e}")
            print("[manual] Open this link in a browser and download to "
                  f"{PRANET_ZIP}:")
            print(f"         https://drive.google.com/file/d/{PRANET_GDRIVE_ID}/view")
            return 1
        if not PRANET_ZIP.exists() or PRANET_ZIP.stat().st_size < 100_000_000:
            print("[error] download incomplete")
            return 1

    print(f"[scan] reading filenames from {PRANET_ZIP.name} ...")
    with zipfile.ZipFile(PRANET_ZIP) as z:
        names = z.namelist()

    kvasir_image_entries = [
        n for n in names
        if "TestDataset" in n
        and "Kvasir" in n
        and "/images/" in n
        and not n.endswith("/")
    ]
    print(f"[info] found {len(kvasir_image_entries)} Kvasir image entries in zip")

    if len(kvasir_image_entries) != 100:
        print(f"[warn] expected 100 Kvasir test images, got {len(kvasir_image_entries)}")
        print(f"[warn] first 5 entries: {kvasir_image_entries[:5]}")

    kvasir_basenames = []
    for entry in kvasir_image_entries:
        base = Path(entry).stem
        kvasir_basenames.append(f"{base}.jpg")

    local_images = {p.name for p in (KVASIR_ROOT / "images").glob("*.jpg")}
    missing = [b for b in kvasir_basenames if b not in local_images]
    if missing:
        print(f"[error] {len(missing)} PraNet test files not present in local Kvasir-SEG")
        print(f"        first 5 missing: {missing[:5]}")
        print(f"        This usually means PraNet renamed the files. "
              f"Check by listing zip contents manually.")
        return 1
    print(f"[ok] all {len(kvasir_basenames)} filenames verified against local Kvasir-SEG")

    kvasir_basenames.sort()
    SPLIT_FILE.write_text("\n".join(kvasir_basenames) + "\n")
    print(f"[saved] {SPLIT_FILE} ({len(kvasir_basenames)} lines)")

    print(f"[cleanup] removing {PRANET_ZIP.name} ...")
    PRANET_ZIP.unlink()
    if PRANET_EXTRACT.exists():
        shutil.rmtree(PRANET_EXTRACT)
    print(f"[done] PraNet test split ready at {SPLIT_FILE}")
    print()
    print("Next step:")
    print("  python scripts/eval_kvasir.py --mode medsam_bbox --limit 5 --device cuda \\")
    print("    --split-file data/pranet_test_filenames.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
