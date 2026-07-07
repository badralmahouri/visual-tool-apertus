"""Parse rich cold-start teacher trajectories into Apertus IBQ-SFT examples (Layer 5 "convert").

Each kept trajectory in `coldstart_sweep_rich/trajectories.jsonl` is a Qwen3-VL teacher
solution under the Apertus student's limits: a downscaled main image, then 0-2 visual-tool
turns (zoom / line / rotate), then a final answer. This script renders each into the exact
Apertus convention and writes SFT parquet, reusing the loss-mask machinery in
`data_prep/cof_sft_dataset.py` (custom_cls) — distinct from Layer 6 (RL data parse).

The five conversions (see docs/coldstart_sft_methodology.md):
  1. COORDS -> displayed pixels from turn.meta (NEVER turn.args.bbox_2d, which is Qwen 0-1000):
     zoom -> round(meta["bbox_displayed"]); line -> meta["points"]; rotate -> meta["operations"].
  2. reason -> inner-thoughts: assistant `thoughts` = turn["thoughts"]; the `reason` arg (and any
     Qwen-only field) is STRIPPED from the tool args so calls match configs/vtool_rl_tool_config.yaml.
  3. ANSWER = display_answers([LETTER]) (no <answer>, no \\boxed).
  4. IMAGES -> IBQ: encode the SAVED pngs (already smart_resized at gen time, so encode is
     idempotent): main @ 2048 patches; tool crop @ the tool's budget (zoom 512, line/rotate 1024).
     The >0.8-of-image crop drop applies to ZOOM turns ONLY -> skip the whole trajectory (counted).
  5. Render via apply_chat_template(..., tools=tool_schemas, enable_thinking=True); loss-mask later
     via CoFSFTDataset.

Usage (GPU node, container):
  python data_prep/prepare_coldstart_parse.py --inspect --limit 5      # gate 1/2: probe + render
  python data_prep/prepare_coldstart_parse.py                          # gate 6: full 1,500
Usage (CPU, no GPU — template/loss-mask check only):
  python data_prep/prepare_coldstart_parse.py --stub-images --limit 3
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# NOTE: APERTUS_SYSTEM/load_config/load_tool_schemas are reused from prepare_cof_rl_parse, but that
# module imports inference.vision (torch) at top level — so we import it lazily in main() to keep the
# pure message-building logic below importable/testable without torch.

# IBQ image-token embedding range in the Apertus img-SFT vocab (the rows we later freeze).
IMAGE_TOKEN_LO, IMAGE_TOKEN_HI = 131272, 262343

# MCQ answer instruction. Layer-6 RL parse MUST reuse this identical string (keep in sync).
APERTUS_MCQ_INSTRUCTION = (
    "Call the display_answers tool exactly once at the end of your response, "
    "passing your final answer as the single option letter in the `answers` argument."
)

# IBQ patch budgets — must match configs/vtool_rl_tool_config.yaml + the saved-image resolutions.
MAIN_MAX_PATCHES = 2048
TOOL_MAX_PATCHES = {"image_zoom_in_tool": 512, "line_drawing_tool": 1024, "rotate_flip_tool": 1024}

# Stub image-token block for CPU-only template/loss-mask checks (no vq_model).
_STUB_IMAGE_TOKENS = (
    "<|img_start|>2*2<|img_token_start|>"
    "<|visual token 5|><|visual token 6|><|img_end_of_row|>"
    "<|visual token 7|><|visual token 8|><|img_end|>"
)

_VISUAL_TOK_RE = re.compile(r"<\|visual token \d+\|>")


def build_user_content(question: str, options: list, image_token_str: str) -> str:
    """Apertus user turn: image tokens, then the MCQ, then the answer instruction. No nudge."""
    letters = [chr(ord("A") + i) for i in range(len(options))]
    opt_lines = "\n".join(f"{l}. {o}" for l, o in zip(letters, options))
    return f"{image_token_str}\nQuestion: {question}\nOptions:\n{opt_lines}\n\n{APERTUS_MCQ_INSTRUCTION}"


def clean_tool_args(turn: dict) -> dict:
    """Live-schema tool args: displayed-pixel coords from meta; `reason`/Qwen fields stripped."""
    name = turn["tool"]
    meta = turn.get("meta") or {}
    args = turn.get("args") or {}
    if name == "image_zoom_in_tool":
        return {"bbox_2d": [round(v) for v in meta["bbox_displayed"]]}
    if name == "line_drawing_tool":
        return {
            "points": [list(p) for p in meta["points"]],
            "color": meta.get("color", "red"),
            "width": meta.get("width", 4),
        }
    if name == "rotate_flip_tool":
        ops = meta.get("operations")
        if not ops:
            ops = args.get("operations") or [args["operation"]]
        ops = list(ops)
        return {"operation": ops[0]} if len(ops) == 1 else {"operations": ops}
    raise ValueError(f"unexpected tool {name!r}")


def build_messages(traj: dict, base_dir: Path, encode_fn, apertus_system: str) -> tuple[list, list]:
    """Render one trajectory into Apertus messages. Returns (messages, image_paths); raises to skip.

    `encode_fn(path, max_patches) -> token_str` performs IBQ encoding (or a stub).
    """
    disp_w, disp_h = traj["displayed_size"]
    tool_turns = [t for t in traj["turns"] if t["action"] == "tool"]
    answer_turns = [t for t in traj["turns"] if t["action"] == "answer"]
    if not answer_turns:
        raise ValueError("no answer turn")
    final = answer_turns[-1]
    letter = final.get("letter")
    if not letter:
        raise ValueError("final answer has no letter")
    if len(tool_turns) > 2:
        raise ValueError(f"{len(tool_turns)} tool turns > 2")

    main_path = base_dir / traj["main_image"]
    image_paths = [main_path]
    messages = [
        {"role": "system", "content": apertus_system},
        {"role": "user", "content": build_user_content(
            traj["question"], traj["options"], encode_fn(main_path, MAIN_MAX_PATCHES))},
    ]

    for t in tool_turns:
        name = t["tool"]
        if name == "image_zoom_in_tool":  # >0.8 crop drop, ZOOM only
            x1, y1, x2, y2 = t["meta"]["bbox_displayed"]
            if (x2 - x1) * (y2 - y1) > 0.8 * disp_w * disp_h:
                raise ValueError("zoom crop covers >0.8 of image")
        args_str = json.dumps(clean_tool_args(t), ensure_ascii=False, separators=(", ", ": "))
        messages.append({"role": "assistant", "content": {"blocks": [
            {"type": "thoughts", "text": (t.get("thoughts") or "").strip()},
            {"type": "tool_calls", "calls": [{"name": name, "arguments": args_str}]},
        ]}})
        prod_path = base_dir / t["produced_image"]
        image_paths.append(prod_path)
        messages.append({"role": "tool", "content": encode_fn(prod_path, TOOL_MAX_PATCHES[name])})

    ans_str = json.dumps({"answers": [letter]}, ensure_ascii=False, separators=(", ", ": "))
    messages.append({"role": "assistant", "content": {"blocks": [
        {"type": "thoughts", "text": (final.get("thoughts") or "").strip()},
        {"type": "tool_calls", "calls": [{"name": "display_answers", "arguments": ans_str}]},
    ]}})
    messages.append({"role": "tool", "content": json.dumps("Answer displayed")})
    return messages, image_paths


def render_text(tokenizer, messages, tool_schemas) -> str:
    text = tokenizer.apply_chat_template(
        messages, tools=tool_schemas, enable_thinking=True,
        add_generation_prompt=False, tokenize=False,
    )
    if not text.rstrip().endswith("<|assistant_end|>"):
        text = text + "<|assistant_end|>"
    return text


def load_trajectories(traj_path: Path, ids: list[str]) -> list[dict]:
    """Load kept trajectories, keep only `ids`, preserve id order, assert full coverage."""
    by_id = {}
    with open(traj_path) as f:
        for line in f:
            r = json.loads(line)
            by_id[r["id"]] = r
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} ids missing from {traj_path}, e.g. {missing[:5]}")
    return [by_id[i] for i in ids]


def _pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * q))]


def main():
    ap = argparse.ArgumentParser(description="Parse rich cold-start trajectories -> Apertus SFT parquet")
    ap.add_argument("--ids", default="data_prep/coldstart_rich/coldstart_ids.txt")
    ap.add_argument("--traj", default="data_prep/coldstart_sweep_rich/trajectories.jsonl")
    ap.add_argument("--base-dir", default="data_prep/coldstart_sweep_rich",
                    help="root the trajectory main_image/produced_image paths are relative to")
    ap.add_argument("--out-dir", default="data_prep/coldstart_rich")
    ap.add_argument("--config", default="configs/apertus.yaml")
    ap.add_argument("--tool-config", default="configs/vtool_rl_tool_config.yaml")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="process only first N ids (debug)")
    ap.add_argument("--inspect", action="store_true", help="print per-trajectory diagnostics")
    ap.add_argument("--stub-images", action="store_true",
                    help="skip the vq_model; use a stub IBQ block (CPU template/loss-mask check)")
    args = ap.parse_args()

    base_dir = (PROJECT_ROOT / args.base_dir)
    out_dir = (PROJECT_ROOT / args.out_dir)
    ids = [l.strip() for l in open(PROJECT_ROOT / args.ids) if l.strip()]
    if args.limit:
        ids = ids[: args.limit]
    trajectories = load_trajectories(PROJECT_ROOT / args.traj, ids)
    print(f"Loaded {len(trajectories)} trajectories ({args.ids})", flush=True)

    from data_prep.prepare_cof_rl_parse import APERTUS_SYSTEM, load_config, load_tool_schemas
    config = load_config(args.config)
    tool_schemas = load_tool_schemas(args.tool_config)
    print(f"Tool schemas: {', '.join(s['name'] for s in tool_schemas)}", flush=True)

    from transformers import AutoTokenizer
    print(f"Loading Apertus tokenizer from {config['model']['checkpoint']} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["checkpoint"], trust_remote_code=True)

    if args.stub_images:
        def encode_fn(path, max_patches):
            return _STUB_IMAGE_TOKENS
    else:
        from PIL import Image
        from inference.vision import encode_image, load_vq_model
        print(f"Loading IBQ vision tokenizer from {config['model']['vq_model']} ...", flush=True)
        vq_model = load_vq_model(config["model"]["vq_model"], device="cuda:0")

        def encode_fn(path, max_patches):
            return encode_image(Image.open(path).convert("RGB"), vq_model, max_patches=max_patches)

    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.jsonl"

    records = []
    text_chars, text_toks = [], []
    per_tool = {"image_zoom_in_tool": 0, "line_drawing_tool": 0, "rotate_flip_tool": 0}
    n_tool_using = n_direct = 0
    img_count_dist = {1: 0, 2: 0, 3: 0}
    img_tok_counts = []
    dropped = {}
    empty_thoughts = 0
    start = time.time()

    with open(metadata_path, "w", encoding="utf-8") as out_f:
        for i, traj in enumerate(trajectories):
            try:
                messages, image_paths = build_messages(traj, base_dir, encode_fn, APERTUS_SYSTEM)
            except Exception as e:
                reason = str(e).split(":")[0][:60]
                dropped[reason] = dropped.get(reason, 0) + 1
                if args.inspect:
                    print(f"  DROP {traj['id']}: {e}", flush=True)
                continue

            text = render_text(tokenizer, messages, tool_schemas)
            n_tok = len(tokenizer(text, add_special_tokens=False)["input_ids"])

            records.append({"text": text, "image_paths": [str(p) for p in image_paths]})
            text_chars.append(len(text))
            text_toks.append(n_tok)
            tools = traj.get("tools_invoked") or []
            if tools:
                n_tool_using += 1
            else:
                n_direct += 1
            for t in traj["turns"]:
                if t["action"] == "tool":
                    per_tool[t["tool"]] = per_tool.get(t["tool"], 0) + 1
            img_count_dist[len(image_paths)] = img_count_dist.get(len(image_paths), 0) + 1
            for m in messages:
                if isinstance(m.get("content"), str) and "<|img_start|>" in m["content"]:
                    img_tok_counts.append(len(_VISUAL_TOK_RE.findall(m["content"])))
            for t in traj["turns"]:
                if t["action"] in ("tool", "answer") and not (t.get("thoughts") or "").strip():
                    empty_thoughts += 1

            out_f.write(json.dumps(records[-1], ensure_ascii=False) + "\n")

            if args.inspect:
                _inspect(traj, messages, text, n_tok)
            if (i + 1) % 100 == 0:
                print(f"  [{i+1}/{len(trajectories)}] {(i+1)/(time.time()-start):.1f}/s "
                      f"kept={len(records)}", flush=True)

    kept = len(records)
    print(f"\nWrote {kept}/{len(trajectories)} records to {metadata_path}  (dropped {sum(dropped.values())})",
          flush=True)

    # Deterministic shuffle + split -> train/val parquet (consumed by CoFSFTDataset).
    n_train = n_val = 0
    if records:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(kept)
        n_val = max(1, int(round(kept * args.val_ratio))) if kept > 1 else 0
        val_set = set(perm[:n_val].tolist())
        train_recs = [r for j, r in enumerate(records) if j not in val_set]
        val_recs = [r for j, r in enumerate(records) if j in val_set]
        pq.write_table(pa.Table.from_pylist(train_recs), out_dir / "train.parquet")
        pq.write_table(pa.Table.from_pylist(val_recs), out_dir / "val.parquet")
        n_train, n_val = len(train_recs), len(val_recs)
        print(f"Wrote {n_train} train + {n_val} val parquet rows", flush=True)

    stats = {
        "n_input": len(trajectories),
        "n_kept": kept,
        "n_train": n_train,
        "n_val": n_val,
        "n_tool_using": n_tool_using,
        "n_direct": n_direct,
        "per_tool_turn_counts": per_tool,
        "image_count_distribution": {str(k): v for k, v in sorted(img_count_dist.items())},
        "dropped": dropped,
        "empty_thoughts_core_turns": empty_thoughts,
    }
    if text_chars:
        sc, st = sorted(text_chars), sorted(text_toks)
        stats["text_char_len"] = {"min": sc[0], "p50": _pct(sc, .5), "p90": _pct(sc, .9),
                                  "p95": _pct(sc, .95), "p99": _pct(sc, .99), "max": sc[-1]}
        stats["text_token_len"] = {"min": st[0], "p50": _pct(st, .5), "p90": _pct(st, .9),
                                   "p95": _pct(st, .95), "p99": _pct(st, .99), "max": st[-1],
                                   "n_over_8192": sum(v > 8192 for v in st)}
    if img_tok_counts:
        si = sorted(img_tok_counts)
        stats["ibq_tokens_per_image"] = {"min": si[0], "p50": _pct(si, .5), "p95": _pct(si, .95),
                                         "max": si[-1]}
    stats_path = out_dir / "coldstart_sft_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print("\n" + json.dumps(stats, indent=2), flush=True)
    print(f"\nStats -> {stats_path}", flush=True)


def _inspect(traj, messages, text, n_tok):
    """Gate-2 diagnostics: coords are displayed-pixel, reason moved to inner, answer is a tool call."""
    print(f"\n=== {traj['id']}  src={traj['source']} disp={traj['displayed_size']} "
          f"tools={traj.get('tools_invoked')}  tokens={n_tok} ===", flush=True)
    for t in traj["turns"]:
        if t["action"] == "tool" and t["tool"] == "image_zoom_in_tool":
            print(f"  zoom: args.bbox_2d(0-1000)={t['args'].get('bbox_2d')}  ->  "
                  f"cleaned bbox_2d(disp-px)={clean_tool_args(t)['bbox_2d']}", flush=True)
        elif t["action"] == "tool" and t["tool"] == "line_drawing_tool":
            print(f"  line: args.points(0-1000)={t['args'].get('points')}  ->  "
                  f"cleaned points(disp-px)={clean_tool_args(t)['points']}", flush=True)
    # tool-call JSON must NOT contain "reason"; thoughts must appear inside <|inner_prefix|>
    reason_leaked = '"reason"' in text
    has_display = "display_answers" in text and re.search(r"display_answers.*?\[\s*\"[A-Z]\"\s*\]", text)
    print(f"  reason_leaked_into_text={reason_leaked}  has_display_answers_letter={bool(has_display)}",
          flush=True)
    snip = text[text.find("<|assistant_start|>"): text.find("<|assistant_start|>") + 600]
    print("  --- first assistant span ---\n" + "\n".join("    " + l for l in snip.splitlines()), flush=True)


if __name__ == "__main__":
    main()
