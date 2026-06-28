from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SAM_VIT_B_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
)
SAM_VIT_B_PATH = CKPT_DIR / "sam_vit_b_01ec64.pth"
SAM_VIT_B_SIZE_MB = 375


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size/1e6:.1f} MB)")
        return

    print(f"[download] {url}")
    print(f"           -> {dest}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    print(f"[ok] saved {dest.stat().st_size/1e6:.1f} MB")


def main() -> int:
    try:
        download(SAM_VIT_B_URL, SAM_VIT_B_PATH)
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1

    print("\nNext steps:")
    print("  python scripts/demo_cats_dogs.py ")
    print("  python scripts/download_kvasir.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
