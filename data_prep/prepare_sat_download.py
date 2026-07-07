"""Download array/SAT (single-image subset) and write raw.jsonl + images/.

SAT is natively multiple-choice: each row has `answers` (a list of option
strings) and `correct_answer` (the correct option's value). The `static` split
(127,405 rows) is the single-image spatial subset; we additionally keep only
rows with exactly one image as a defensive single-image filter, then reservoir-
sample down to --n before saving (so we never hold or write all 127k images).

No GPU needed — run on the login node (it has internet):
    python data_prep/prepare_sat_download.py --n 40000

The SAT parquet is a single ~2.6GB row group, so we cache the file and stream
batches out of it (peak RAM ~ one row group, a few GB).
"""

import argparse
import json
import random
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO_ID = "array/SAT"
SCRIPT_DIR = Path(__file__).resolve().parent
COLUMNS = ["image_bytes", "question", "answers", "question_type", "correct_answer"]


def _ext_for(b: bytes) -> str:
    try:
        fmt = (Image.open(BytesIO(b)).format or "PNG").lower()
    except Exception:
        fmt = "png"
    return "jpg" if fmt == "jpeg" else fmt


def main():
    ap = argparse.ArgumentParser(description="Download SAT (single-image) for MCQA prep")
    ap.add_argument("--output-dir", default=None, help="Default: data_prep/sat")
    ap.add_argument("--split", default="static", help="static (single-image subset) or train")
    ap.add_argument("--n", type=int, default=40000, help="Reservoir-sample this many single-image rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    out = Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "sat"
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"

    print(f"Caching SAT_{args.split}.parquet from {REPO_ID} ...")
    local = hf_hub_download(REPO_ID, f"SAT_{args.split}.parquet", repo_type="dataset")
    pf = pq.ParquetFile(local)

    rng = random.Random(args.seed)
    reservoir: list[dict] = []
    n_single = 0  # single-image rows seen
    n_multi = 0   # multi/zero-image rows skipped

    for batch in pf.iter_batches(batch_size=args.batch_size, columns=COLUMNS):
        d = batch.to_pydict()
        for i in range(len(d["question"])):
            imgs = d["image_bytes"][i]
            if not imgs or len(imgs) != 1:
                n_multi += 1
                continue
            row = {
                "question": d["question"][i],
                "answers": list(d["answers"][i]),
                "question_type": d["question_type"][i],
                "correct_answer": d["correct_answer"][i],
                "img": imgs[0],
            }
            n_single += 1
            if len(reservoir) < args.n:
                reservoir.append(row)
            else:
                j = rng.randint(0, n_single - 1)
                if j < args.n:
                    reservoir[j] = row

    print(f"single-image rows seen={n_single}  skipped(multi/zero)={n_multi}  sampled={len(reservoir)}")

    with open(raw_path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(reservoir):
            b = row["img"]
            rel = f"images/sat_{idx:06d}.{_ext_for(b)}"
            with open(out / rel, "wb") as imf:
                imf.write(b)
            f.write(json.dumps({
                "id": f"sat_{idx:06d}",
                "source": "sat",
                "question": row["question"],
                "answers": row["answers"],            # native MCQ options (list[str])
                "correct_answer": row["correct_answer"],  # the correct option VALUE
                "question_type": row["question_type"],
                "image_path": rel,
            }, ensure_ascii=False) + "\n")

    print(f"Wrote {len(reservoir)} rows -> {raw_path}")
    print(f"Images -> {images}")
    print("Next: GQA download, then Layer 3 MCQ normalization.")


if __name__ == "__main__":
    main()
