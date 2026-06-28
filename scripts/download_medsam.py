from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MEDSAM_PATH = CKPT_DIR / "medsam_vit_b.pth"

HF_URL = "https://huggingface.co/SansuiHan/medical_models/resolve/main/medsam_vit_b.pth"
EXPECTED_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
EXPECTED_SIZE_MB = 375

MEDSAM_GDRIVE_ID = "1UAmWL88roYR7wKlGApw5Bka9aERKpA7G"

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_http(url: str, dest: Path) -> None:
    print(f"[download] {url}")
    print(f"           -> {dest}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def try_huggingface() -> bool:
    try:
        download_http(HF_URL, MEDSAM_PATH)
    except Exception as e:
        print(f"[error] HuggingFace download failed: {e}")
        if MEDSAM_PATH.exists() and MEDSAM_PATH.stat().st_size < 100_000_000:
            MEDSAM_PATH.unlink()
        return False

    size_mb = MEDSAM_PATH.stat().st_size / 1e6
    if size_mb < 100:
        print(f"[error] HuggingFace download incomplete ({size_mb:.1f} MB, expected ~{EXPECTED_SIZE_MB})")
        MEDSAM_PATH.unlink()
        return False

    print(f"[ok] downloaded {size_mb:.1f} MB; verifying SHA256 ...")
    actual = sha256_of(MEDSAM_PATH)
    if actual != EXPECTED_SHA256:
        print(f"[error] SHA256 mismatch")
        print(f"        expected: {EXPECTED_SHA256}")
        print(f"        got:      {actual}")
        print(f"        File preserved at {MEDSAM_PATH} so you can inspect it,")
        print(f"        but the mirror may have been replaced.")
        return False
    print(f"[ok] SHA256 verified ({actual[:16]}...)")
    return True


def try_gdown() -> bool:
    try:
        import gdown
    except ImportError:
        print("[error] gdown not installed; skipping Google Drive fallback")
        return False
    print(f"[download] MedSAM ViT-B from Google Drive (id={MEDSAM_GDRIVE_ID})")
    try:
        gdown.download(id=MEDSAM_GDRIVE_ID, output=str(MEDSAM_PATH), quiet=False)
    except Exception as e:
        print(f"[error] gdown download failed: {e}")
        return False
    if not MEDSAM_PATH.exists() or MEDSAM_PATH.stat().st_size < 100_000_000:
        print("[error] gdown download incomplete")
        return False
    return True


def main() -> int:
    if MEDSAM_PATH.exists() and MEDSAM_PATH.stat().st_size > 100_000_000:
        print(f"[skip] {MEDSAM_PATH.name} already exists "
              f"({MEDSAM_PATH.stat().st_size/1e6:.1f} MB)")
        return 0

    print("[1/2] trying HuggingFace mirror ...")
    if try_huggingface():
        print(f"\n[done] saved to {MEDSAM_PATH}")
        print("\nNext step:")
        print("  python scripts/eval_kvasir.py --mode medsam_bbox --limit 5 --device cuda")
        return 0

    print("\n[2/2] trying Google Drive ...")
    if try_gdown():
        print(f"\n[done] saved to {MEDSAM_PATH}")
        print("\nNext step:")
        print("  python scripts/eval_kvasir.py --mode medsam_bbox --limit 5 --device cuda")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
