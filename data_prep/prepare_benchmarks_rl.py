"""Convert staged benchmarks (CVBench/BLINK/MMVP/MMMU/POPE) into the verl-RL parquet
format so they can be evaluated through the SAME SGLang agent-loop the RL training uses
(Option C: fast, batched, tools-on, faithful to training inference).

Reuses the EXACT training-time encoding (smart_resize -> IBQ encode -> Apertus prompt)
from prepare_vtool_rl_parse.py, so the model sees benchmark images identically to RL data.

Instrumentation baked into extra_info for later plotting (do NOT drop):
  - groups   : per-split label (e.g. CVBench {task: Count}) -> per-split accuracy / Fig.5
  - orig_res : original image (W,H) BEFORE resize -> AdaptiveCoF Fig.8 (acc/zoom vs resolution)
  - bench, id, options, answer

Each benchmark -> <out_dir>/<bench>/val.parquet (all rows split="val"; eval-only) + images_displayed/.
Multi-image questions (some BLINK/MMMU): v1 encodes the FIRST image only and flags the rest.

Run on a GPU node (IBQ vq_model). Usage:
  python3 data_prep/prepare_benchmarks_rl.py --benches cvbench blink mmvp mmmu pope \
      --out-dir data_prep/benchmarks_rl
"""
import argparse
import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from data_prep.prepare_vtool_rl_parse import (
    build_user_content,
    build_record,
    load_config,
    load_tool_schemas,
)
from inference.vision import encode_image, load_vq_model, smart_resize

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def adapt(brec: dict, image_path: str) -> dict:
    """Map a benchmark metadata row to the dict build_record() expects."""
    letter = brec["answer_letter"]
    return {
        "id": brec["id"],
        "image_path": image_path,
        "answer_letter": letter,
        "qtype": brec.get("qtype", "mcq"),
        "source": brec["bench"],
        "options": brec["options"],
        "answer_idx": ord(letter.strip().upper()[0]) - 65,
        "filter": {"frac": 1.0},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", nargs="+", default=["cvbench", "blink", "mmvp", "mmmu", "pope"])
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "data_prep" / "benchmarks_rl"))
    ap.add_argument("--config", default="configs/apertus.yaml")
    ap.add_argument("--tool_config", default="configs/vtool_rl_tool_config.yaml")
    ap.add_argument("--max-input-patches", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="first N rows per bench (smoke)")
    args = ap.parse_args()

    config = load_config(args.config)
    tool_schemas = load_tool_schemas(args.tool_config)
    print(f"tools: {', '.join(s['name'] for s in tool_schemas)}")
    print(f"Loading IBQ vision tokenizer from {config['model']['vq_model']} ...")
    vq_model = load_vq_model(config["model"]["vq_model"], device="cuda:0")
    print("vq_model loaded")

    out_root = Path(args.out_dir)
    summary = {}
    for bench in args.benches:
        bench_dir = PROJECT_ROOT / "data_prep" / bench
        meta_path = bench_dir / "metadata.jsonl"
        if not meta_path.exists():
            print(f"  SKIP {bench}: {meta_path} missing")
            continue
        rows = [json.loads(l) for l in open(meta_path) if l.strip()]
        if args.limit:
            rows = rows[: args.limit]
        out_dir = out_root / bench
        disp_dir = out_dir / "images_displayed"
        disp_dir.mkdir(parents=True, exist_ok=True)

        records, skipped, multi = [], 0, 0
        t0 = time.time()
        for i, brec in enumerate(rows):
            # Normalize answer to a lettered MCQ. POPE is binary yes/no (no options/letter)
            # -> (A) yes / (B) no. MMMU has 53 open-ended rows (no letter) -> skip.
            if brec.get("answer_letter") is None:
                at = (brec.get("answer_text") or "").strip().lower()
                if not (brec.get("options") or []) and at in ("yes", "no"):
                    brec = {**brec, "options": ["yes", "no"], "answer_letter": "A" if at == "yes" else "B"}
                else:
                    skipped += 1
                    continue
            imgs = brec.get("image_files") or []
            if not imgs:
                skipped += 1
                continue
            if len(imgs) > 1:
                multi += 1  # v1: encode first image only
            img_path = bench_dir / imgs[0]
            if not img_path.exists():
                skipped += 1
                continue
            try:
                orig = Image.open(img_path).convert("RGB")
                orig_res = list(orig.size)  # (W,H) BEFORE resize -> resolution plots
                displayed = smart_resize(orig, max_patches=args.max_input_patches)
                dW, dH = displayed.size
                disp_path = disp_dir / f"{brec['id']}.png"
                displayed.save(disp_path)
                token_str = encode_image(displayed, vq_model, max_patches=args.max_input_patches)
            except Exception as e:
                print(f"  SKIP {bench} {brec.get('id')}: {e}")
                skipped += 1
                continue

            user_content = build_user_content(token_str, brec["question"], brec["options"])
            rec = build_record(adapt(brec, str(img_path)), user_content, str(disp_path), dW, dH)
            # --- instrumentation: preserve everything needed for eval plots ---
            rec["extra_info"]["split"] = "val"
            rec["extra_info"]["bench"] = bench
            # JSON string (not a struct): keeps extra_info schema uniform across benchmarks
            # so verl can concat all 5 val_files in one eval job (cvbench task / blink subtask /
            # pope category / mmmu subject differ). Parser json.loads it for per-split breakdown.
            rec["extra_info"]["groups"] = json.dumps(brec.get("groups", {}), ensure_ascii=False)
            rec["extra_info"]["orig_res"] = orig_res
            rec["extra_info"]["displayed_res"] = [dW, dH]
            rec["extra_info"]["n_images"] = len(imgs)
            records.append(rec)
            if (i + 1) % 200 == 0:
                print(f"  {bench} [{i+1}/{len(rows)}] {(i+1)/(time.time()-t0):.1f} rows/s", flush=True)

        pq.write_table(pa.Table.from_pylist(records), out_dir / "val.parquet")
        summary[bench] = {"n": len(records), "skipped": skipped, "multi_image": multi}
        print(f">>> {bench}: wrote {len(records)} (skipped {skipped}, multi-image {multi}) -> {out_dir}/val.parquet", flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out_root / "convert_stats.json", "w"), indent=2)
    print("\nsummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
