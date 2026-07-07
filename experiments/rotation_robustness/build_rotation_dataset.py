"""Build the rotation-robustness probe dataset.

Takes 20 hand-picked, rotation-INVARIANT counting items (verified upright), rotates
each through a full circle in 45 deg steps, and writes a run_eval-compatible metadata
jsonl (one row per image x angle) plus the rotated PNGs and a build_stats.json.

The rotation is byte-identical to the live rotate_flip_tool
(tools/rotate_flip_emu_tool.py:100): PIL rotate(angle, expand=True, BICUBIC), default
black fill. Angle 0 is the (identity) upright baseline and doubles as the correct-at-0
precheck. Pre-rendering to disk means teacher and student see identical pixels.

CPU-only, no GPU / no model imports. Run on a login node:
    python experiments/rotation_robustness/build_rotation_dataset.py
"""

import json
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "dataset"
ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]

# The final 20 (id -> short category label). bench inferred from id prefix.
SELECTED = [
    ("cvbench_000733", "ducks"),
    ("cvbench_000659", "birds_flight"),
    ("cvbench_000980", "bears"),
    ("cvbench_000795", "bears_museum"),
    ("cvbench_000773", "dogs"),
    ("cvbench_000822", "giraffes"),
    ("cvbench_000973", "elephants_calf"),
    ("blink_Counting_0072", "elephants_water"),
    ("cvbench_000774", "bighorn_sheep"),
    ("cvbench_001052", "zebras"),
    ("cvbench_000839", "horses_river"),
    ("cvbench_001050", "horses_fence"),
    ("cvbench_000769", "cats"),
    ("cvbench_000693", "surfers"),
    ("blink_Counting_0115", "tennis_players"),
    ("cvbench_000724", "snowboarder_4panel"),
    ("cvbench_000930", "umbrellas"),
    ("cvbench_000991", "ceramic_cups"),
    ("cvbench_001020", "teddy_bears"),
    ("cvbench_000934", "sailboats"),
]


def bench_of(item_id):
    return "blink" if item_id.startswith("blink") else "cvbench"


def load_source_index():
    """id -> full metadata row, from the cvbench + blink metadata jsonls."""
    idx = {}
    for bench in ("cvbench", "blink"):
        p = PROJECT_ROOT / "data_prep" / bench / "metadata.jsonl"
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                idx[r["id"]] = (bench, r)
    return idx


def main():
    idx = load_source_index()
    img_root = OUT_DIR / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    rows, stats_items = [], []
    for base_id, label in SELECTED:
        if base_id not in idx:
            raise SystemExit(f"selected id not found in metadata: {base_id}")
        bench, src = idx[base_id]
        src_img = PROJECT_ROOT / "data_prep" / bench / src["image_files"][0]
        img = Image.open(src_img).convert("RGB")
        oW, oH = img.size
        item_dir = img_root / base_id
        item_dir.mkdir(parents=True, exist_ok=True)

        per_angle_size = {}
        for deg in ANGLES:
            rot = img.rotate(deg, expand=True, resample=Image.Resampling.BICUBIC)
            rel = f"images/{base_id}/{base_id}_a{deg}.png"
            rot.save(OUT_DIR / rel)
            per_angle_size[deg] = list(rot.size)
            rows.append({
                "id": f"{base_id}__a{deg}",
                "bench": "rotexp",
                "qtype": "mcq",
                "question": src["question"],
                "options": src["options"],
                "answer_letter": src["answer_letter"],
                "answer_text": src["answer_text"],
                "image_files": [rel],
                "image_placeholders": [],
                "groups": {
                    "base_item": base_id,
                    "angle": deg,
                    "label": label,
                    "count": src["answer_text"],
                    "src_bench": bench,
                    "orig_task": "Count",
                    "n_options": len(src["options"]),
                },
            })
        stats_items.append({
            "base_item": base_id, "label": label, "src_bench": bench,
            "question": src["question"], "answer_text": src["answer_text"],
            "n_options": len(src["options"]),
            "source_image": str(src_img), "orig_size": [oW, oH],
            "expanded_size_per_angle": per_angle_size,
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "metadata.jsonl"
    with open(meta_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "n_items": len(SELECTED), "angles": ANGLES, "n_rows": len(rows),
        "rotation": "PIL rotate(angle, expand=True, resample=BICUBIC), default black fill "
                    "(identical to tools/rotate_flip_emu_tool.py:100)",
        "clean_angles_no_fill": [0, 90, 180, 270],
        "diagonal_angles_black_fill": [45, 135, 225, 315],
        "items": stats_items,
    }
    with open(OUT_DIR / "build_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"wrote {len(rows)} rows ({len(SELECTED)} items x {len(ANGLES)} angles) -> {meta_path}")
    print(f"rotated PNGs -> {img_root}")
    print(f"build_stats.json -> {OUT_DIR / 'build_stats.json'}")


if __name__ == "__main__":
    main()
