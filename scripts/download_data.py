"""Download the pretrained embeddings (works on Windows, macOS and Linux).

    python scripts/download_data.py              # GloVe + Numberbatch
    python scripts/download_data.py --only glove

GloVe 6B is an ~820 MB zip; only glove.6B.300d.txt is kept. Numberbatch is ~300 MB.
SWOW has to be requested from its authors; see data/README.md.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

EMB_DIR = Path(__file__).resolve().parent.parent / "data" / "embeddings"
# The Stanford server is often unreachable; the Hugging Face copy is the same zip.
GLOVE_URLS = ["https://nlp.stanford.edu/data/glove.6B.zip",
              "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"]
NUMBERBATCH_URL = ("https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/"
                   "numberbatch-en-19.08.txt.gz")


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=30) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def get_glove() -> None:
    target = EMB_DIR / "glove.6B.300d.txt"
    if target.exists():
        print(f"{target.name} already present")
        return
    zip_path = EMB_DIR / "glove.6B.zip"
    for url in GLOVE_URLS:
        if zip_path.exists():
            break
        try:
            download(url, zip_path)
        except OSError as e:  # URLError, timeouts, connection resets
            print(f"  failed ({e}); trying the next mirror")
    if not zip_path.exists():
        raise SystemExit("Could not download GloVe from any mirror")
    with zipfile.ZipFile(zip_path) as z, z.open("glove.6B.300d.txt") as src, \
            open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
    zip_path.unlink()


def get_numberbatch() -> None:
    target = EMB_DIR / "numberbatch-en-19.08.txt.gz"
    if target.exists():
        print(f"{target.name} already present")
        return
    download(NUMBERBATCH_URL, target)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["glove", "numberbatch"], default=None)
    args = p.parse_args()
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "glove"):
        get_glove()
    if args.only in (None, "numberbatch"):
        get_numberbatch()
    print(f"Done. Files in {EMB_DIR}")


if __name__ == "__main__":
    main()
