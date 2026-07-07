"""Download lmms-lab/GQA (balanced) and write raw.jsonl + images/.

GQA is free-form VQA, but lmms-lab/GQA carries the scene-graph metadata we need
for programmatic MCQ conversion (Layer 3): per question `answer`, `fullAnswer`,
`imageId`, `groups{global,local}`, `types{structural,semantic,detailed}`. So no
canonical Stanford GQA download is needed.

Two configs are joined by image id:
  - train_balanced_instructions (0.18GB): the QA rows + metadata (no images).
  - train_balanced_images       (10GB, 21 shards): id -> image.

We subsample --n QA rows first, then stream the image shards and save only the
images those rows reference (so we don't write all 72k images).

No GPU needed — run on the login node (it has internet):
    python data_prep/prepare_gqa_download.py --n 40000
"""

import argparse
import json
import random
from io import BytesIO
from pathlib import Path

from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image

REPO_ID = "lmms-lab/GQA"
SCRIPT_DIR = Path(__file__).resolve().parent


def _ext_for(b: bytes) -> str:
    try:
        fmt = (Image.open(BytesIO(b)).format or "JPEG").lower()
    except Exception:
        fmt = "jpg"
    return "jpg" if fmt == "jpeg" else fmt


def main():
    ap = argparse.ArgumentParser(description="Download GQA (balanced) for MCQA prep")
    ap.add_argument("--output-dir", default=None, help="Default: data_prep/gqa")
    ap.add_argument("--n", type=int, default=40000, help="Subsample this many QA rows")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "gqa"
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"

    # 1. QA rows + metadata (small, load fully; arrow is memory-mapped).
    print("Loading GQA train_balanced_instructions ...")
    instr = load_dataset(REPO_ID, "train_balanced_instructions", split="train")
    n = min(args.n, len(instr))
    idx = random.Random(args.seed).sample(range(len(instr)), n)
    sub = instr.select(idx)
    print(f"  {len(instr)} QA rows; subsampled {len(sub)}")

    rows = list(sub)
    needed = {r["imageId"] for r in rows}
    print(f"  unique images needed: {len(needed)}")

    # 2. Load image config (cached to HF_HOME so reruns don't re-download 10GB),
    #    iterate, and save raw bytes only for needed ids. decode=False keeps the
    #    original encoded bytes (no re-encode) and avoids decoding all 72k images.
    print("Loading GQA train_balanced_images (caches ~10GB once) ...")
    img_ds = load_dataset(REPO_ID, "train_balanced_images", split="train")
    img_ds = img_ds.cast_column("image", HFImage(decode=False))
    saved: dict[str, str] = {}
    for r in img_ds:
        iid = r["id"]
        if iid in needed and iid not in saved:
            b = r["image"]["bytes"]
            rel = f"images/gqa_{iid}.{_ext_for(b)}"
            with open(out / rel, "wb") as imf:
                imf.write(b)
            saved[iid] = rel
            if len(saved) % 2000 == 0:
                print(f"    saved {len(saved)}/{len(needed)} images")
            if len(saved) == len(needed):
                break
    print(f"  saved {len(saved)} images")

    # 3. raw.jsonl (only rows whose image we have).
    written = 0
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in rows:
            rel = saved.get(r["imageId"])
            if not rel:
                continue
            f.write(json.dumps({
                "id": f"gqa_{r['id']}",
                "source": "gqa",
                "question": r["question"],
                "answer": r["answer"],
                "fullAnswer": r.get("fullAnswer"),
                "imageId": r["imageId"],
                "groups": r.get("groups"),     # {global, local}
                "types": r.get("types"),       # {structural, semantic, detailed}
                "semantic": r.get("semantic"), # ops list; choose options live here
                "image_path": rel,
            }, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {written} rows -> {raw_path}")
    print(f"Images -> {images}")
    print("Next: Layer 3 MCQ conversion (open -> K=3 distractors; yes/no -> 2-option).")


if __name__ == "__main__":
    main()
