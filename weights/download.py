#!/usr/bin/env python
"""Fetch the trained weights and verify them against CHECKSUMS.tsv.

  python weights/download.py                      # default: Dropbox (primary source); verifies files you downloaded by hand
  python weights/download.py --source hf          # mirror on the Hugging Face Hub (proposed model's two checkpoints)
  python weights/download.py --source hf --arms Joint_x0hat_seed1

The Dropbox folder stays the primary source (see README.md in this directory). The Hub repo is a mirror of the
proposed model's files, with the same SHA-256. Every file is checked against CHECKSUMS.tsv; a mismatch exits non-zero.
Requires `huggingface_hub` for --source hf.
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DROPBOX_URL = ("https://www.dropbox.com/scl/fo/x7s7gckh90pung1j7zyxh/ABofwPOVd7Bl_vKC9Ld5P0E"
               "?rlkey=5y5s7kyzhe4to297s182h2q68&dl=0")
HF_REPO = "GenAI-CUEE/single-stage-joint-diffusion"
HF_ARMS = ["Joint_x0hat_seed1", "Joint_clean_seed1"]  # what the Hub mirror holds


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["dropbox", "hf"], default="dropbox")
    ap.add_argument("--repo", default=HF_REPO, help="Hub repo id for --source hf")
    ap.add_argument("--arms", nargs="*", help="arms of CHECKSUMS.tsv to handle (default: all for dropbox, "
                    "the proposed model's for hf)")
    args = ap.parse_args()

    with open(HERE / "CHECKSUMS.tsv", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    arms = args.arms or (HF_ARMS if args.source == "hf" else [r["arm"] for r in rows])
    rows = [r for r in rows if r["arm"] in arms]
    if not rows:
        sys.exit("no matching arm in CHECKSUMS.tsv")

    if args.source == "dropbox":
        print("Download the files from the Dropbox folder into this directory:\n  " + DROPBOX_URL)
    else:
        from huggingface_hub import hf_hub_download
        for r in rows:
            if not (HERE / r["release_filename"]).exists():
                hf_hub_download(repo_id=args.repo, filename=r["release_filename"], local_dir=HERE)

    bad = 0
    for r in rows:
        p = HERE / r["release_filename"]
        if not p.exists():
            print(f"MISSING  {r['release_filename']}")
            bad += 1
        elif sha256(p) != r["sha256"]:
            print(f"MISMATCH {r['release_filename']}")
            bad += 1
        else:
            print(f"OK       {r['release_filename']}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
