"""Layer 6: parse the MCQ pool into verl-RL parquet for the visual-tool GRPO run.

Reads data_prep/pool/full_pool.jsonl, keeps only the rows whose id is in the RL
split (data_prep/coldstart_rich/rl_ids.txt, disjoint from the cold-start ids),
optionally drops a held-out eval set (--holdout-ids), and writes train/val
parquet (+ metadata.jsonl + stats.json) the GRPO trainer + the 3 image tools
(zoom / line / rotate) + display_answers consume.

Per item we render an Apertus [system, user] prompt: IBQ image tokens, the
question, the options as (A)/(B)/..., and an instruction to answer with the
option letter via display_answers. Ground truth is the option LETTER.

Differs from prepare_cof_rl_parse.py on three points:
  1. Originals are NEVER overwritten. The model only sees a shrunk ("displayed")
     copy; we save that copy separately so the zoom tool can recover detail from
     the original (image_path=original + displayed_size) while line_drawing draws
     on the displayed image (its coords match what the model saw). The CoF parser
     does `resized.save(image_path)`, which destroys the full-res original — fatal
     for the zoom fix, so we do not copy that behaviour.
  2. ground_truth is the option letter; options are rendered (A) opt / (B) opt.
  3. All 3 image tools are wired in extra_info.tools_kwargs.

The reward (rewards/cof_rl_reward.py::compute_score) and the agent loop
(cof_tool_agent) are reused unchanged; the tool *set* comes from the tool-config
YAML pointed at by the trainer (configs/vtool_rl_tool_config.yaml), not from the
agent name. Raw options + answer_idx are stashed in extra_info so a future
per-rollout option shuffle can be added in the rollout without re-parsing.

Usage (GPU node):
    python data_prep/prepare_vtool_rl_parse.py --limit 32     # pilot
    python data_prep/prepare_vtool_rl_parse.py                # full
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.vision import encode_image, load_vq_model, smart_resize

APERTUS_SYSTEM = "You are a helpful assistant with access to tools."
APERTUS_INSTRUCTION = (
    "Call the display_answers tool exactly once at the end of your response, "
    "passing the single letter (A, B, C, ...) of the correct option as the only "
    "element of the `answers` argument."
)
REQUIRED_TOOLS = {
    "image_zoom_in_tool",
    "line_drawing_tool",
    "rotate_flip_tool",
    "display_answers",
}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _unwrap_openai_function_schema(schema: dict) -> dict:
    """Return the inner function schema expected by the Apertus template."""
    if isinstance(schema, dict) and schema.get("type") == "function" and "function" in schema:
        return schema["function"]
    return schema


def load_tool_schemas(path: str) -> list[dict]:
    """Load unwrapped tool schemas from a verl tool config YAML."""
    config = load_config(path)
    tools = config.get("tools") or []
    schemas: list[dict] = []
    for i, tool in enumerate(tools):
        if "tool_schema" not in tool:
            raise ValueError(f"Missing tool_schema for tool entry {i} in {path}")
        schema = _unwrap_openai_function_schema(tool["tool_schema"])
        if not isinstance(schema, dict) or not schema.get("name"):
            raise ValueError(f"Invalid tool schema for tool entry {i} in {path}")
        schemas.append(schema)

    names = {schema["name"] for schema in schemas}
    missing = sorted(REQUIRED_TOOLS - names)
    if missing:
        raise ValueError(f"Missing required tool schema(s) in {path}: {', '.join(missing)}")
    return schemas


def build_user_content(image_token_str: str, question: str, options: list[str]) -> str:
    """Render the user block: IBQ tokens + question + lettered options + instruction."""
    opts_text = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(options))
    return f"{image_token_str}\n{question}\n\nOptions:\n{opts_text}\n\n{APERTUS_INSTRUCTION}"


def build_record(rec: dict, user_content: str, displayed_path: str, dW: int, dH: int) -> dict:
    """Convert one filtered.jsonl row into the verl-RL parquet schema.

    `split` is filled in later by split_and_write().
    """
    orig_path = rec["image_path"]
    if not Path(orig_path).is_absolute():
        raise ValueError(f"image_path is not absolute: {orig_path!r}")
    letter = rec["answer_letter"]

    return {
        "data_source": "vtool_rl",
        "agent_name": "cof_tool_agent",
        "prompt": [
            {"role": "system", "content": APERTUS_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        "ability": rec["qtype"],
        "reward_model": {"style": "rule", "ground_truth": letter},
        "extra_info": {
            "index": rec["id"],
            "split": "",  # set in split_and_write()
            "answer": letter,
            "source": rec["source"],
            "qtype": rec["qtype"],
            "options": rec["options"],          # stashed for future per-rollout shuffle
            "answer_idx": rec["answer_idx"],     # "
            "filter_frac": rec["filter"]["frac"],
            "need_tools_kwargs": True,
            "tools_kwargs": {
                "image_zoom_in_tool": {
                    "create_kwargs": {"image_path": orig_path, "displayed_size": [dW, dH]},
                },
                "line_drawing_tool": {
                    "create_kwargs": {"image_path": displayed_path},
                },
                "rotate_flip_tool": {
                    "create_kwargs": {"image_path": orig_path},
                },
            },
        },
    }


def split_and_write(records: list[dict], out_dir: Path, n_val: int, seed: int) -> tuple[int, int]:
    """Deterministic shuffle, hold out n_val for val, write train/val parquet."""
    n = len(records)
    if n == 0:
        return 0, 0
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = min(max(0, n_val), n - 1) if n > 1 else 0
    val_idx = set(perm[:n_val].tolist())

    train_records, val_records = [], []
    for i, rec in enumerate(records):
        split = "val" if i in val_idx else "train"
        rec["extra_info"]["split"] = split
        (val_records if split == "val" else train_records).append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(train_records), out_dir / "train.parquet")
    pq.write_table(pa.Table.from_pylist(val_records), out_dir / "val.parquet")
    return len(train_records), len(val_records)


def main():
    parser = argparse.ArgumentParser(description="Parse the MCQ pool into verl-RL parquet")
    parser.add_argument("--input", default=None, help="Default: data_prep/pool/full_pool.jsonl")
    parser.add_argument("--rl-ids", default=None,
                        help="Default: data_prep/coldstart_rich/rl_ids.txt. Keep only pool rows whose id is listed.")
    parser.add_argument("--holdout-ids", default=None,
                        help="Optional file of ids to EXCLUDE from RL (Track C held-out eval set). Default: none.")
    parser.add_argument("--out-dir", default=None, help="Default: data_prep/mcqa_rl")
    parser.add_argument("--config", default="configs/apertus.yaml")
    parser.add_argument("--tool_config", default="configs/vtool_rl_tool_config.yaml")
    parser.add_argument("--max-input-patches", type=int, default=1024,
                        help="IBQ token cap for the input image the model sees (smart_resize + encode).")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N rows (debug)")
    parser.add_argument("--n-val", type=int, default=1000, help="Items held out for in-training validation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_path = Path(args.input) if args.input else PROJECT_ROOT / "data_prep" / "pool" / "full_pool.jsonl"
    rl_ids_path = Path(args.rl_ids) if args.rl_ids else PROJECT_ROOT / "data_prep" / "coldstart_rich" / "rl_ids.txt"
    holdout_path = Path(args.holdout_ids) if args.holdout_ids else None
    out_dir = Path(args.out_dir) if args.out_dir else PROJECT_ROOT / "data_prep" / "mcqa_rl"
    displayed_dir = out_dir / "images_displayed"
    displayed_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.jsonl"

    config = load_config(args.config)

    # Validate the tool config has the full vtool tool set (fail fast).
    tool_schemas = load_tool_schemas(args.tool_config)
    print(f"Loaded tool schemas from {args.tool_config}: "
          f"{', '.join(s['name'] for s in tool_schemas)}")

    def load_ids(path: Path) -> set:
        ids = set()
        with open(path) as f:
            for line in f:
                s = line.strip()
                if s:
                    ids.add(s)
        return ids

    rl_ids = load_ids(rl_ids_path)
    holdout_ids = load_ids(holdout_path) if holdout_path else set()
    print(f"RL ids: {len(rl_ids)} from {rl_ids_path}")
    if holdout_ids:
        print(f"Holdout ids (excluded from RL): {len(holdout_ids)} from {holdout_path}")

    pool = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if line:
                pool.append(json.loads(line))
    pool_ids = {r["id"] for r in pool}
    print(f"Loaded {len(pool)} rows from pool {input_path}")

    missing = rl_ids - pool_ids
    if missing:
        raise SystemExit(
            f"{len(missing)} rl_ids are absent from the pool (e.g. {sorted(missing)[:5]}); "
            "wrong pool/rl_ids pairing?"
        )

    keep_ids = rl_ids - holdout_ids
    n_holdout_dropped = len(rl_ids & holdout_ids)
    rows = [r for r in pool if r["id"] in keep_ids]  # pool order; split shuffles later
    print(f"Kept {len(rows)} RL rows (rl_ids {len(rl_ids)} - holdout {n_holdout_dropped})")
    if args.limit:
        rows = rows[: args.limit]
        print(f"--limit: truncated to {len(rows)} rows")

    # Tokenizer is used only for a prompt token-length stat (budget check); the
    # parquet prompt is the [system, user] message list, re-templated by verl.
    print(f"Loading Apertus tokenizer from {config['model']['checkpoint']} ...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["checkpoint"], trust_remote_code=True)

    print(f"Loading IBQ vision tokenizer from {config['model']['vq_model']} ...")
    vq_model = load_vq_model(config["model"]["vq_model"], device="cuda:0")
    print("Models loaded")

    records: list[dict] = []
    skipped_ids: list[str] = []
    src_counts: dict[str, int] = {}
    qtype_counts: dict[str, int] = {}
    frac_counts: dict[str, int] = {}
    displayed_w: list[int] = []
    displayed_h: list[int] = []
    prompt_tok_lens: list[int] = []
    start = time.time()

    with open(metadata_path, "w", encoding="utf-8") as meta_f:
        for i, rec in enumerate(rows):
            orig_path = Path(rec["image_path"])
            if not orig_path.exists():
                print(f"  SKIP row {i} (id={rec.get('id')}): missing image {orig_path}")
                skipped_ids.append(rec.get("id"))
                continue

            try:
                orig = Image.open(orig_path).convert("RGB")
                displayed = smart_resize(orig, max_patches=args.max_input_patches)
                dW, dH = displayed.size
                displayed_path = displayed_dir / f"{rec['id']}.png"
                displayed.save(displayed_path)   # do NOT touch the original
                image_token_str = encode_image(displayed, vq_model, max_patches=args.max_input_patches)
            except Exception as e:
                print(f"  SKIP row {i} (id={rec.get('id')}): image/encode failed: {e}")
                skipped_ids.append(rec.get("id"))
                continue

            user_content = build_user_content(image_token_str, rec["question"], rec["options"])
            record = build_record(rec, user_content, str(displayed_path), dW, dH)
            records.append(record)
            meta_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            src_counts[rec["source"]] = src_counts.get(rec["source"], 0) + 1
            qtype_counts[rec["qtype"]] = qtype_counts.get(rec["qtype"], 0) + 1
            frac_counts[str(rec["filter"]["frac"])] = frac_counts.get(str(rec["filter"]["frac"]), 0) + 1
            displayed_w.append(dW)
            displayed_h.append(dH)
            rendered = tokenizer.apply_chat_template(
                record["prompt"], tools=tool_schemas,
                enable_thinking=True, add_generation_prompt=True, tokenize=True,
            )
            prompt_tok_lens.append(len(rendered))

            if (i + 1) % 50 == 0 or i == len(rows) - 1:
                elapsed = time.time() - start
                print(f"  [{i+1}/{len(rows)}] {(i+1)/elapsed:.2f} rows/s  skipped={len(skipped_ids)}")

    skipped = len(skipped_ids)
    print(f"\nWrote {len(records)} records to {metadata_path}  (skipped {skipped})")
    print("source histogram:")
    for k, v in sorted(src_counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    def pctiles(xs: list) -> dict:
        if not xs:
            return {}
        s = sorted(xs)
        n = len(s)
        return {
            "min": s[0],
            "p50": s[n // 2],
            "p95": s[min(n - 1, int(n * 0.95))],
            "p99": s[min(n - 1, int(n * 0.99))],
            "max": s[-1],
        }

    prompt_stats = pctiles(prompt_tok_lens)
    if prompt_stats:
        print(f"prompt token-length: {prompt_stats}")

    n_train, n_val = split_and_write(records, out_dir, args.n_val, args.seed)
    print(f"\nWrote {n_train} rows to {out_dir / 'train.parquet'}")
    print(f"Wrote {n_val} rows to {out_dir / 'val.parquet'}")

    stats = {
        "input_pool": str(input_path),
        "rl_ids_file": str(rl_ids_path),
        "holdout_ids_file": str(holdout_path) if holdout_path else None,
        "n_pool": len(pool),
        "n_rl_ids": len(rl_ids),
        "n_holdout_dropped": n_holdout_dropped,
        "n_kept_pre_limit": len(keep_ids),
        "limit": args.limit,
        "n_processed": len(records),
        "n_skipped": skipped,
        "skipped_ids": skipped_ids,
        "n_train": n_train,
        "n_val": n_val,
        "n_val_requested": args.n_val,
        "seed": args.seed,
        "max_input_patches": args.max_input_patches,
        "source_histogram": src_counts,
        "qtype_histogram": qtype_counts,
        "frac_histogram": frac_counts,
        "prompt_token_lengths": prompt_stats,
        "displayed_width": pctiles(displayed_w),
        "displayed_height": pctiles(displayed_h),
    }
    stats_path = out_dir / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Wrote stats to {stats_path}")


if __name__ == "__main__":
    main()
