"""Build a rotation-robustness dataset with image rotation x circular option rotation.

Two independent rotations:
  - IMAGE rotation: 0..315 by 45 deg (PIL rotate expand=True BICUBIC = the live tool).
  - OPTION rotation: full circular coverage of the MCQ options (data_prep/difficulty_filter.rotations),
    so the gold answer is tested in every position. This cancels the base student's heavy
    first-option bias: only genuine content understanding is correct across ALL option orders.

Emits one run_eval-compatible row per (base_item, image_angle, option_shift). The image at a
given angle is shared by all option-shift rows; angle 0 references the ORIGINAL benchmark image
(no copy), other angles are pre-rendered PNGs. The analyzer averages over option_shift per
(item, angle).

Usage:
  # curation pool at angle 0 only (option-rotated), no image rendering:
  python .../build_optrot_dataset.py --ids-file candidates.txt --angles 0 --out curate_pool
  # final probe: 20 items x 8 angles x option shifts (renders rotated PNGs):
  python .../build_optrot_dataset.py --ids-file selected20.txt --out student_probe
"""

import argparse
import json
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(PROJECT_ROOT))
from data_prep.difficulty_filter import rotations  # circular option coverage

ALL_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]


def load_source_index(from_jsonl=None):
    """id -> normalized item {question, options, answer_idx, answer_text, image_abs, src_tag}."""
    idx = {}
    if from_jsonl:
        for line in open(from_jsonl):
            if not line.strip():
                continue
            r = json.loads(line)
            opts = r["options"]
            aidx = int(r["answer_idx"]) if "answer_idx" in r else ord(r["answer_letter"]) - 65
            idx[r["id"]] = {"question": r["question"], "options": opts, "answer_idx": aidx,
                            "answer_text": opts[aidx], "image_abs": r["image_path"],
                            "src_tag": r.get("source", "jsonl"), "qtype": r.get("qtype", "")}
        return idx
    for bench in ("cvbench", "blink"):
        p = PROJECT_ROOT / "data_prep" / bench / "metadata.jsonl"
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                opts = r["options"]
                aidx = ord(r["answer_letter"]) - 65
                idx[r["id"]] = {"question": r["question"], "options": opts, "answer_idx": aidx,
                                "answer_text": r["answer_text"],
                                "image_abs": str(PROJECT_ROOT / "data_prep" / bench / r["image_files"][0]),
                                "src_tag": bench, "qtype": r["groups"].get("task", "")}
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", help="txt file, one base_item id per line (# comments ok)")
    ap.add_argument("--ids", help="comma-separated base_item ids (alternative to --ids-file)")
    ap.add_argument("--from-jsonl", help="source items jsonl (id, image_path, options, answer_idx/letter); "
                                         "default = cvbench+blink metadata")
    ap.add_argument("--angles", default=",".join(map(str, ALL_ANGLES)))
    ap.add_argument("--opt-rotate", dest="opt_rotate", action="store_true", default=True)
    ap.add_argument("--no-opt-rotate", dest="opt_rotate", action="store_false")
    ap.add_argument("--pad-square", action="store_true",
                    help="fill-controlled: pad to diagonal square once, rotate expand=False "
                         "(identical canvas+fill at every angle; removes 45-deg black-corner confound)")
    ap.add_argument("--out", required=True, help="subdir name under experiments/rotation_robustness/")
    args = ap.parse_args()

    idx = load_source_index(args.from_jsonl)
    if args.ids_file:
        ids = [l.split("#")[0].strip() for l in open(args.ids_file)]
        ids = [i for i in ids if i]
    elif args.ids:
        ids = [i.strip() for i in args.ids.split(",") if i.strip()]
    else:
        ids = list(idx.keys())  # use all items in the source jsonl
    angles = [int(a) for a in args.angles.split(",")]

    out_dir = Path(__file__).resolve().parent / args.out
    img_root = out_dir / "images"

    rows, stats_items, n_imgs = [], [], 0
    for base_id in ids:
        if base_id not in idx:
            raise SystemExit(f"id not found: {base_id}")
        src = idx[base_id]
        src_img_abs = Path(src["image_abs"])
        bench = src["src_tag"]
        options = src["options"]
        answer_idx = src["answer_idx"]
        category = src.get("qtype", "")
        img = None      # lazily opened
        base_canvas = None

        if args.pad_square:  # fill-controlled: pad to diagonal square ONCE, rotate expand=False
            img = Image.open(src_img_abs).convert("RGB")
            W, H = img.size
            d = int((W * W + H * H) ** 0.5) + 2
            base_canvas = Image.new("RGB", (d, d), (0, 0, 0))
            base_canvas.paste(img, ((d - W) // 2, (d - H) // 2))

        for deg in angles:
            if args.pad_square:
                (img_root / base_id).mkdir(parents=True, exist_ok=True)
                rel = f"images/{base_id}/{base_id}_a{deg}.png"
                base_canvas.rotate(deg, expand=False, resample=Image.Resampling.BICUBIC).save(out_dir / rel)
                img_ref = rel
                n_imgs += 1
            elif deg == 0:
                img_ref = str(src_img_abs)  # absolute -> run_eval uses as-is
            else:
                if img is None:
                    img = Image.open(src_img_abs).convert("RGB")
                (img_root / base_id).mkdir(parents=True, exist_ok=True)
                rel = f"images/{base_id}/{base_id}_a{deg}.png"
                img.rotate(deg, expand=True, resample=Image.Resampling.BICUBIC).save(out_dir / rel)
                img_ref = rel
                n_imgs += 1
            shifts = rotations(options, answer_idx) if args.opt_rotate else [(options, chr(65 + answer_idx))]
            for r, (rot_opts, gold) in enumerate(shifts):
                rows.append({
                    "id": f"{base_id}__a{deg}__o{r}",
                    "bench": "rotexp", "qtype": "mcq",
                    "question": src["question"], "options": rot_opts,
                    "answer_letter": gold, "answer_text": src["answer_text"],
                    "image_files": [img_ref], "image_placeholders": [],
                    "groups": {"base_item": base_id, "angle": deg, "opt_rot": r,
                               "category": category, "count": src["answer_text"],
                               "src_bench": bench, "n_options": len(options)},
                })
        stats_items.append({"base_item": base_id, "src_bench": bench,
                            "question": src["question"], "answer_text": src["answer_text"],
                            "n_options": len(options)})

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metadata.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "build_stats.json", "w") as f:
        json.dump({"n_items": len(ids), "angles": angles, "opt_rotate": args.opt_rotate,
                   "n_rows": len(rows), "n_rendered_images": n_imgs, "items": stats_items}, f, indent=2)
    print(f"wrote {len(rows)} rows ({len(ids)} items x {len(angles)} angles x option-shifts) "
          f"-> {out_dir/'metadata.jsonl'}  (rendered {n_imgs} rotated PNGs)")


if __name__ == "__main__":
    main()
