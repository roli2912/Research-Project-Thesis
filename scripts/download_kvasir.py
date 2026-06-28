from __future__ import annotations

import sys
import warnings
import zipfile
from pathlib import Path

import requests
import urllib3
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

KVASIR_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
KVASIR_ZIP = DATA_DIR / "kvasir-seg.zip"
KVASIR_EXTRACT_ROOT = DATA_DIR


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip] {dest.name} already downloaded ({dest.stat().st_size/1e6:.1f} MB)")
        return
    print(f"[download] {url}")
    warnings.filterwarnings(
        "ignore", category=urllib3.exceptions.InsecureRequestWarning
    )
    with requests.get(url, stream=True, timeout=180, verify=False) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def extract(zip_path: Path, dest_root: Path) -> Path:
    print(f"[extract] {zip_path} -> {dest_root}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest_root)

    top_level = None
    for candidate in ("Kvasir-SEG", "kvasir-seg"):
        if (dest_root / candidate).exists():
            top_level = dest_root / candidate
            break
    if top_level is None:
        raise RuntimeError(
            f"Could not find extracted Kvasir-SEG folder under {dest_root}"
        )
    normalized = dest_root / "kvasir-seg"
    if top_level != normalized:
        top_level.rename(normalized)
    return normalized


def verify(root: Path) -> None:
    images = sorted((root / "images").glob("*.jpg"))
    masks = sorted((root / "masks").glob("*.jpg"))
    print(f"[verify] {len(images)} images, {len(masks)} masks under {root}")
    if len(images) == 0 or len(masks) == 0:
        raise RuntimeError("Expected non-empty images/ and masks/ folders.")
    img_names = {p.name for p in images}
    mask_names = {p.name for p in masks}
    missing = img_names.symmetric_difference(mask_names)
    if missing:
        print(f"[warn] {len(missing)} unmatched files (first 5): {list(missing)[:5]}")
    else:
        print("[ok] every image has a matching mask")


def main() -> int:
    try:
        download(KVASIR_URL, KVASIR_ZIP)
        root = extract(KVASIR_ZIP, KVASIR_EXTRACT_ROOT)
        verify(root)
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1

    print("\nNext step:")
    print("  python scripts/eval_kvasir.py --limit 50")
    return 0


if __name__ == "__main__":
    sys.exit(main())
