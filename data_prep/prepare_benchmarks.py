"""Track C / C2: download + format the 5 LOCKED eval benchmarks into the unified schema.

Mirrors data_prep/prepare_evals_all.py (save_dataset -> data_prep/<bench>/metadata.jsonl +
images/). Emits ONE superset record per example that inference/run_eval.py consumes:

  {id, bench, qtype(mcq|binary|open), question, options[], answer_letter, answer_text,
   image_files[], image_placeholders[], groups{task,subtask,category,pair_id,subject,...}, meta{}}

Benchmarks (verified HF schemas):
  cvbench  nyu-visionx/CV-Bench   default/test    2,638   acc by task (Count/Relation/Depth/Distance)
  blink    BLINK-Benchmark/BLINK  per-subtask/val  774    Relative_Depth(248)/Counting(240)/Spatial_Relation(286)
  mmvp     MMVP/MMVP              Questions.csv    300    pair acc (consecutive pairs); 2-choice
  mmmu     lmms-lab/MMMU          default/valid    900    overall acc; mostly mcq + few open; multi-image
  pope     lmms-lab/POPE          Full/{adv,pop,rand} ~9k binary yes/no; F1 per split (dedup images by source)

Runs on the LOGIN NODE with the base conda env (datasets imports there; verl's torch can't on login),
which has internet. NOT a GPU job.

Usage:
    conda activate base
    export HF_HOME=$SCRATCH/hf_home
    python data_prep/prepare_benchmarks.py --only mmvp     # one benchmark
    python data_prep/prepare_benchmarks.py                 # all five
"""

import argparse
import ast
import collections
import csv
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def strip_letter(ans):
    """'(C)' -> 'C', 'C' -> 'C', '(a)' -> 'A'."""
    m = re.search(r"[A-Za-z]", ans or "")
    return m.group(0).upper() if m else None


def _letter_text(options, letter):
    if letter and options:
        i = ord(letter) - 65
        if 0 <= i < len(options):
            return options[i]
    return None


def save_dataset(bench, records, images):
    out_dir = SCRIPT_DIR / bench
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    for relpath, img in images.items():
        img.convert("RGB").save(out_dir / relpath, "JPEG", quality=95)
    with open(out_dir / "metadata.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"bench": bench, "n": len(records), "n_images": len(images),
             "qtype": dict(collections.Counter(r["qtype"] for r in records))}
    for gf in ("task", "subtask", "category", "subject", "type", "question_type"):
        c = collections.Counter(str(r["groups"].get(gf)) for r in records if r["groups"].get(gf) is not None)
        if c:
            stats[f"by_{gf}"] = dict(c)
    if any(r["groups"].get("pair_id") is not None for r in records):
        stats["n_pairs"] = len({r["groups"]["pair_id"] for r in records})
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  saved {len(records)} records / {len(images)} images -> {out_dir}")
    print(f"  stats: {json.dumps({k: v for k, v in stats.items() if k != 'meta'})}")


# --------------------------------------------------------------------------- #

def prepare_cvbench():
    from datasets import load_dataset
    print("\n=== CV-Bench (nyu-visionx/CV-Bench, default/test) ===")
    ds = load_dataset("nyu-visionx/CV-Bench", split="test")
    records, images = [], {}
    for row in ds:
        rid = f"cvbench_{int(row['idx']):06d}"
        options = list(row["choices"])
        letter = strip_letter(row["answer"])
        relpath = f"images/{rid}_0.jpg"
        images[relpath] = row["image"]
        records.append({
            "id": rid, "bench": "cvbench", "qtype": "mcq", "question": row["question"],
            "options": options, "answer_letter": letter, "answer_text": _letter_text(options, letter),
            "image_files": [relpath], "image_placeholders": [],
            "groups": {"task": row["task"], "type": row["type"], "source": row.get("source")},
            "meta": {"idx": int(row["idx"]), "filename": row.get("filename")},
        })
    save_dataset("cvbench", records, images)


def prepare_blink():
    from datasets import load_dataset
    subtasks = ["Relative_Depth", "Counting", "Spatial_Relation"]
    print(f"\n=== BLINK (BLINK-Benchmark/BLINK, val) subtasks={subtasks} ===")
    records, images = [], {}
    for cfg in subtasks:
        ds = load_dataset("BLINK-Benchmark/BLINK", name=cfg, split="val")
        for i, row in enumerate(ds):
            rid = f"blink_{cfg}_{i:04d}"
            options = list(row["choices"])
            letter = strip_letter(row["answer"])
            imgs = [row[f"image_{k}"] for k in range(1, 5) if row.get(f"image_{k}") is not None]
            relpaths = [f"images/{rid}_{j}.jpg" for j in range(len(imgs))]
            for rp, im in zip(relpaths, imgs):
                images[rp] = im
            records.append({
                "id": rid, "bench": "blink", "qtype": "mcq", "question": row["question"],
                "options": options, "answer_letter": letter, "answer_text": _letter_text(options, letter),
                "image_files": relpaths, "image_placeholders": [],
                "groups": {"subtask": cfg}, "meta": {"orig_idx": row.get("idx")},
            })
        print(f"  {cfg}: {sum(1 for r in records if r['groups']['subtask']==cfg)} items")
    save_dataset("blink", records, images)


def prepare_mmvp():
    from huggingface_hub import hf_hub_download
    from PIL import Image
    print("\n=== MMVP (MMVP/MMVP, Questions.csv + MMVP Images/) ===")
    csv_path = hf_hub_download("MMVP/MMVP", "Questions.csv", repo_type="dataset")
    rows = list(csv.DictReader(open(csv_path)))
    records, images = [], {}
    for r in rows:
        idx = int(r["Index"])
        rid = f"mmvp_{idx:06d}"
        options = [t.strip() for _, t in re.findall(r"\(([A-Za-z])\)\s*([^()]+)", r["Options"])]
        letter = strip_letter(r["Correct Answer"])
        img_path = hf_hub_download("MMVP/MMVP", f"MMVP Images/{idx}.jpg", repo_type="dataset")
        relpath = f"images/{rid}_0.jpg"
        images[relpath] = Image.open(img_path)
        records.append({
            "id": rid, "bench": "mmvp", "qtype": "mcq", "question": r["Question"],
            "options": options, "answer_letter": letter, "answer_text": _letter_text(options, letter),
            "image_files": [relpath], "image_placeholders": [],
            "groups": {"pair_id": (idx - 1) // 2}, "meta": {"index": idx},
        })
    save_dataset("mmvp", records, images)


def prepare_mmmu():
    from datasets import load_dataset
    print("\n=== MMMU (lmms-lab/MMMU, default/validation, all 900) ===")
    ds = load_dataset("lmms-lab/MMMU", split="validation")
    records, images = [], {}
    for row in ds:
        rid = row["id"]
        is_mcq = row["question_type"] == "multiple-choice"
        try:
            options = ast.literal_eval(row["options"]) if isinstance(row["options"], str) else list(row["options"])
        except Exception:
            options = []
        if is_mcq:
            letter = strip_letter(row["answer"])
            qtype, gold_text = "mcq", _letter_text(options, letter)
        else:
            letter, qtype, gold_text, options = None, "open", row["answer"], []
        imgs = [row[f"image_{k}"] for k in range(1, 8) if row.get(f"image_{k}") is not None]
        relpaths = [f"images/{rid}_{j}.jpg" for j in range(len(imgs))]
        for rp, im in zip(relpaths, imgs):
            images[rp] = im
        records.append({
            "id": rid, "bench": "mmmu", "qtype": qtype, "question": row["question"],
            "options": options, "answer_letter": letter, "answer_text": gold_text,
            "image_files": relpaths, "image_placeholders": re.findall(r"<image \d+>", row["question"]),
            "groups": {"subject": row["subfield"], "question_type": row["question_type"]},
            "meta": {"id": rid},
        })
    save_dataset("mmmu", records, images)


def prepare_pope():
    from datasets import load_dataset
    print("\n=== POPE (lmms-lab/POPE, Full/{adversarial,popular,random}) ===")
    records, images = [], {}
    for split in ["adversarial", "popular", "random"]:
        ds = load_dataset("lmms-lab/POPE", name="Full", split=split)
        for i, row in enumerate(ds):
            rid = f"pope_{split}_{i:06d}"
            # dedup images by source (POPE reuses ~hundreds of COCO images across 9k questions)
            src = re.sub(r"[^A-Za-z0-9_.-]", "_", str(row.get("image_source") or f"{split}_{i}"))
            relpath = f"images/{src}.jpg"
            if relpath not in images:
                images[relpath] = row["image"]
            records.append({
                "id": rid, "bench": "pope", "qtype": "binary", "question": row["question"],
                "options": [], "answer_letter": None, "answer_text": str(row["answer"]).strip().lower(),
                "image_files": [relpath], "image_placeholders": [],
                "groups": {"category": split}, "meta": {"image_source": row.get("image_source"),
                                                        "question_id": row.get("question_id")},
            })
        print(f"  {split}: {sum(1 for r in records if r['groups']['category']==split)} questions")
    save_dataset("pope", records, images)


DATASETS = {"cvbench": prepare_cvbench, "blink": prepare_blink, "mmvp": prepare_mmvp,
            "mmmu": prepare_mmmu, "pope": prepare_pope}


def main():
    ap = argparse.ArgumentParser(description="Download + format the 5 Track C benchmarks")
    ap.add_argument("--only", choices=list(DATASETS.keys()), help="prepare a single benchmark")
    args = ap.parse_args()
    targets = [args.only] if args.only else list(DATASETS.keys())
    for name in targets:
        try:
            DATASETS[name]()
        except Exception as e:
            import traceback
            print(f"ERROR preparing {name}: {e}", file=sys.stderr)
            traceback.print_exc()
    print("\nDone.")


if __name__ == "__main__":
    main()
