"""Layer 4: difficulty filter for the MCQ pool.

Runs the Apertus BASE model (no tools, no thinking, greedy) on each MCQ with
FULL circular option coverage (one rotation per option slot, so the answer is
tested in every position), bins by pass-rate fraction, and keeps the learnable
band:
  - keep   0 < frac < 1            (base does not reliably know it -> RL headroom)
  - drop   frac == 1              (base solves it position-invariantly -> too easy)
  - drop   frac == 0  except 10%  (base systematically wrong; keep a tool-amenable slice)

Circular rotation makes the score position-robust: a position-biased base (which
this base is — it tends to pick "A") can never reach frac==1, only genuine
content understanding does. NOTE (Layer 6 dependency): the kept 0.5-binary items
only yield an RL gradient if the RL rollouts SHUFFLE option order per sample;
otherwise a position-biased policy saturates/dead-ends on them.

Scales across all visible GPUs (one worker/GPU): each worker IBQ-encodes its own
image shard (parallel encoding), then batched-generates over its items.

    python data_prep/difficulty_filter.py --limit 1000 --batch-size 16   # validate
    python data_prep/difficulty_filter.py --limit 25000 --batch-size 16  # full sweep
"""

import argparse
import collections
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from inference.vision import encode_image, load_vq_model

SYSTEM_PROMPT = (
    "You are Apertus, a helpful assistant created by the SwissAI initiative.\n"
    "Answer multiple-choice visual questions by selecting the single best option."
)
ANSWER_INSTRUCTION = "Respond with only the letter of the correct option."


def load_mcq(sat_path, gqa_path, limit, n_sat, n_gqa, seed):
    rng = random.Random(seed)
    sat = [json.loads(l) for l in open(sat_path) if l.strip()]
    gqa = [json.loads(l) for l in open(gqa_path) if l.strip()]
    rng.shuffle(sat); rng.shuffle(gqa)
    if n_sat is not None or n_gqa is not None:
        # Per-source sizes (use to offset keep-rate asymmetry: SAT keeps ~94%, GQA ~59%).
        if n_sat is not None:
            sat = sat[:n_sat]
        if n_gqa is not None:
            gqa = gqa[:n_gqa]
    elif limit:
        half = limit // 2
        sat, gqa = sat[:half], gqa[:half]
    return sat + gqa


def rotations(options, answer_idx):
    """Full coverage: one rotation per option slot, answer tested in every position."""
    k = len(options)
    out = []
    for r in range(k):
        rot = options[r:] + options[:r]      # rot[i] = options[(i+r) % k]
        out.append((rot, chr(65 + (answer_idx - r) % k)))
    return out


def build_prompt(tokenizer, token_str, question, options):
    opts_text = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(options))
    user = f"{token_str}\n{question}\n\nOptions:\n{opts_text}\n\n{ANSWER_INSTRUCTION}"
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        tools=None, add_generation_prompt=True, enable_thinking=False, tokenize=False,
    )


def extract_letter(text, k):
    valid = {chr(65 + i) for i in range(k)}
    if "<|inner_suffix|>" in text:
        text = text.split("<|inner_suffix|>")[-1]
    t = re.sub(r"<\|[^|]*\|>", " ", text).upper()
    for pat in (r"\(([A-Z])\)", r"\b([A-Z])\b"):
        for c in re.findall(pat, t):
            if c in valid:
                return c
    return None


def worker(gpu_id, shard, cfg, out_path, batch_size, max_new_tokens):
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(device)

    # Phase 1: IBQ-encode this shard's unique images on this GPU (parallel across workers).
    vq = load_vq_model(cfg["model"]["vq_model"], device=device)
    tok_cache = {}
    t0 = time.time()
    for i, it in enumerate(shard):
        p = it["image_path"]
        if p not in tok_cache:
            tok_cache[p] = encode_image(Image.open(p), vq)
        if (i + 1) % 500 == 0:
            print(f"[GPU{gpu_id}] encoded {i+1}/{len(shard)} ({time.time()-t0:.0f}s)", flush=True)
    del vq; torch.cuda.empty_cache()
    print(f"[GPU{gpu_id}] encoded {len(tok_cache)} unique images", flush=True)

    # Phase 2: base model, batched greedy generate over all (item, rotation) prompts.
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["checkpoint"], trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["checkpoint"], dtype=torch.bfloat16, device_map=device, trust_remote_code=True)
    model.eval()
    stop_ids = [tokenizer.eos_token_id]
    aend = tokenizer.convert_tokens_to_ids("<|assistant_end|>")
    if isinstance(aend, int) and aend != tokenizer.unk_token_id:
        stop_ids.append(aend)

    tasks = []  # (item_idx, gt, k, prompt)
    for i, it in enumerate(shard):
        for rot_opts, gt in rotations(it["options"], it["answer_idx"]):
            tasks.append((i, gt, len(rot_opts),
                          build_prompt(tokenizer, tok_cache[it["image_path"]], it["question"], rot_opts)))

    per_item = collections.defaultdict(list)  # item_idx -> [(gt, pred), ...]
    t0 = time.time()
    for s in range(0, len(tasks), batch_size):
        batch = tasks[s:s + batch_size]
        enc = tokenizer([t[3] for t in batch], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        for (idx, gt, k, _), row in zip(batch, gen):
            pred = extract_letter(tokenizer.decode(row, skip_special_tokens=False), k)
            per_item[idx].append((gt, pred))
        if (s // batch_size + 1) % 50 == 0:
            done = s + len(batch)
            print(f"[GPU{gpu_id}] {done}/{len(tasks)} infer ({done/(time.time()-t0):.1f}/s)", flush=True)

    with open(out_path, "w") as f:
        for i, it in enumerate(shard):
            pairs = per_item[i]
            correct = sum(1 for gt, pred in pairs if pred == gt)
            rec = dict(it)
            rec["filter"] = {"frac": correct / len(pairs), "n_rot": len(pairs), "correct": correct}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[GPU{gpu_id}] done: {len(shard)} items -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/apertus.yaml")
    ap.add_argument("--mcq-dir", default=str(PROJECT_ROOT / "data_prep" / "mcq"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "data_prep" / "filtered"))
    ap.add_argument("--limit", type=int, default=None, help="balanced SAT/GQA subset to filter")
    ap.add_argument("--n-sat", type=int, default=None, help="SAT subsample size (overrides --limit)")
    ap.add_argument("--n-gqa", type=int, default=None, help="GQA subsample size (overrides --limit)")
    ap.add_argument("--keep-hard-frac", type=float, default=0.10)
    ap.add_argument("--reselect-only", action="store_true",
                    help="skip inference; re-run selection from an existing scored.jsonl")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    mcq_dir = Path(args.mcq_dir)
    scored_path = out_dir / "scored.jsonl"
    if args.reselect_only:
        scored = [json.loads(l) for l in open(scored_path) if l.strip()]
        print(f"Reselect-only: loaded {len(scored)} scored items from {scored_path} (no inference)")
    else:
        items = load_mcq(mcq_dir / "sat_mcq.jsonl", mcq_dir / "gqa_mcq.jsonl",
                         args.limit, args.n_sat, args.n_gqa, args.seed)
        print(f"Loaded {len(items)} MCQ ({sum(i['source']=='sat' for i in items)} sat / {sum(i['source']=='gqa' for i in items)} gqa)")

        n_gpus = torch.cuda.device_count()
        if n_gpus == 0:
            print("ERROR: no GPU"); sys.exit(1)
        print(f"Sharding across {n_gpus} GPU(s), batch_size={args.batch_size}")

        shards = [items[g::n_gpus] for g in range(n_gpus)]
        partials = [out_dir / f"_partial_gpu{g}.jsonl" for g in range(n_gpus)]
        mp.set_start_method("spawn", force=True)
        procs = []
        for g in range(n_gpus):
            p = mp.Process(target=worker, args=(g, shards[g], cfg, partials[g], args.batch_size, args.max_new_tokens))
            p.start(); procs.append(p)
        for p in procs:
            p.join()
        for g, p in enumerate(procs):
            if p.exitcode != 0:
                print(f"ERROR: worker GPU{g} exit {p.exitcode}"); sys.exit(1)

        # Persist the FULL scored set (every item + its frac) so the keep rule can be
        # retuned later with --reselect-only (no re-inference) and for dataset stats /
        # the writeup. Partials are dropped only after scored.jsonl holds all of them.
        scored = []
        for pp in partials:
            scored += [json.loads(l) for l in open(pp) if l.strip()]
        with open(scored_path, "w") as f:
            for r in scored:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for pp in partials:
            pp.unlink(missing_ok=True)
        print(f"Wrote {scored_path} ({len(scored)} scored items)")

    rng = random.Random(args.seed + 1)
    bin_counts, src_kept, kept = collections.Counter(), collections.Counter(), []
    for rec in scored:
        frac = rec["filter"]["frac"]
        bin_counts[round(frac, 3)] += 1
        if (0 < frac < 1) or (frac == 0 and rng.random() < args.keep_hard_frac):
            kept.append(rec); src_kept[rec["source"]] += 1

    out_path = out_dir / "filtered.jsonl"
    with open(out_path, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Persist stats (for retuning + the project writeup).
    kept_frac = collections.Counter(round(r["filter"]["frac"], 3) for r in kept)
    kept_opt = collections.Counter(len(r["options"]) for r in kept)
    stats = {
        "input_total": len(scored),
        "input_frac_distribution": {str(k): v for k, v in sorted(bin_counts.items())},
        "kept_total": len(kept),
        "kept_by_source": dict(src_kept),
        "kept_frac_distribution": {str(k): v for k, v in sorted(kept_frac.items())},
        "kept_option_count": {str(k): v for k, v in sorted(kept_opt.items())},
        "keep_rule": {"keep_passband": "0<frac<1", "keep_hard_frac_of_0": args.keep_hard_frac, "drop_frac_1": True},
        "seed": args.seed,
    }
    with open(out_dir / "filter_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n=== filter result ({len(scored)} MCQ) ===")
    print(f"pass-rate fraction distribution: {dict(sorted(bin_counts.items()))}")
    print(f"kept (0<frac<1 + {int(args.keep_hard_frac*100)}% of frac=0): {len(kept)}  ({dict(src_kept)})")
    print(f"Wrote {out_path} and {out_dir/'filter_stats.json'}")


if __name__ == "__main__":
    main()
