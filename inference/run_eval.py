"""Track C unified eval harness — runs a checkpoint over a question set, tools OFF or ON.

ONE harness for the held-out 500 AND all benchmarks. Reads a metadata jsonl in either
schema (the pool/holdout schema or the unified benchmark schema), runs the model, and
writes the rich per-example record score_eval.py consumes (the §11 instrumentation
contract). Re-run on any later checkpoint with --checkpoint.

No-tool path (built + verified now): clones data_prep/difficulty_filter.py::worker — each
GPU IBQ-encodes its OWN image shard (parallel) then batched-generates. Greedy when
--temperature 0 (base reference, deterministic); sampled with --seed for the seed sweep.

Tools-on path (--tools on): dispatches to inference/tool_loop.py (the base img-SFT ckpt
isn't tool-trained, so that path is smoke-test-only until a cold-start ckpt).

Usage (SLURM, GPU node):
    python inference/run_eval.py --metadata results/baseline_mcqa/holdout.jsonl \
        --config configs/apertus.yaml --tools off --out-dir results/baseline_mcqa
    python inference/run_eval.py --metadata data_prep/cvbench/metadata.jsonl \
        --config configs/apertus.yaml --bench cvbench --out-dir results/benchmarks/cvbench --limit 8
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

QTYPE_TO_MODE = {"mcq": "mcq_letter", "binary": "binary_f1", "open": "vqa"}
GENERIC_SYSTEM = "You are Apertus, a helpful assistant created by the SwissAI initiative."
BINARY_INSTRUCTION = "Answer the question with a single word: yes or no."


def normalize_record(rec, dataset_dir, default_bench):
    """Adapt either input schema into one internal record."""
    if "image_files" in rec:  # unified benchmark schema
        return {
            "uid": rec["id"], "bench": rec.get("bench", default_bench),
            "qtype": rec.get("qtype", "mcq"), "question": rec["question"],
            "options": rec.get("options") or [],
            "gold_letter": rec.get("answer_letter"), "gold_text": rec.get("answer_text"),
            "image_paths": [str(Path(f) if Path(f).is_absolute() else dataset_dir / f)
                            for f in rec["image_files"]],
            "placeholders": rec.get("image_placeholders") or [],
            "groups": rec.get("groups") or {},
            "n_options": len(rec.get("options") or []),
        }
    # pool / holdout schema (all MCQ, single image, absolute image_path)
    return {
        "uid": rec["id"], "bench": "holdout", "qtype": "mcq",
        "question": rec["question"], "options": rec["options"],
        "gold_letter": rec["answer_letter"], "gold_text": None,
        "image_paths": [rec["image_path"]], "placeholders": [],
        "groups": {"source": rec["source"], "frac_bin": round(rec["filter"]["frac"], 3),
                   "qtype": rec["qtype"]},
        "n_options": len(rec["options"]),
    }


def build_prompt(tokenizer, it, token_strs, build_mcq_prompt, mcq_system, mcq_instr):
    """qtype-aware prompt. Single-image MCQ goes through the EXACT difficulty_filter path
    (so the held-out baseline matches how the pool's filter.frac was produced)."""
    qtype, question, options = it["qtype"], it["question"], it["options"]
    placeholders = it["placeholders"]
    if qtype == "mcq" and len(token_strs) == 1 and not placeholders:
        return build_mcq_prompt(tokenizer, token_strs[0], question, options)
    # general body: interleave images at placeholders, else prepend all image blocks
    if placeholders and len(placeholders) == len(token_strs):
        body = question
        for ph, ts in zip(placeholders, token_strs):
            body = body.replace(ph, ts, 1)
    else:
        body = "".join(ts + "\n" for ts in token_strs) + question
    if qtype == "mcq":
        opts = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(options))
        user, system = f"{body}\n\nOptions:\n{opts}\n\n{mcq_instr}", mcq_system
    elif qtype == "binary":
        user, system = f"{body}\n{BINARY_INSTRUCTION}", GENERIC_SYSTEM
    else:
        user, system = body, GENERIC_SYSTEM
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tools=None, add_generation_prompt=True, enable_thinking=False, tokenize=False)


def worker(gpu_id, shard, cfg, checkpoint, out_path, args):
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    from inference.vision import encode_image, load_vq_model, smart_resize
    from data_prep.difficulty_filter import (
        build_prompt as build_mcq_prompt, SYSTEM_PROMPT as MCQ_SYSTEM, ANSWER_INSTRUCTION)
    from evaluation.score_eval import extract_letter, extract_yesno, is_correct

    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(device)
    set_seed(args.seed)
    torch.manual_seed(args.seed)

    # Phase 1: IBQ-encode this shard's images on this GPU (dedup by (path, max_patches)).
    vq = load_vq_model(cfg["model"]["vq_model"], device=device)
    enc, prepared = {}, []
    t0 = time.time()
    for it in shard:
        n_img = max(1, len(it["image_paths"]))
        mp_ = 2048 if n_img == 1 else max(256, min(2048, 8192 // n_img))
        tss, vtoks, ress, ok = [], [], [], True
        for p in it["image_paths"]:
            key = (p, mp_)
            if key not in enc:
                try:
                    resized = smart_resize(Image.open(p).convert("RGB"), max_patches=mp_)
                    enc[key] = (encode_image(resized, vq, max_patches=mp_), resized.size)
                except Exception as e:
                    print(f"[GPU{gpu_id}] encode fail {p}: {e}", flush=True)
                    ok = False
                    break
            ts, (dW, dH) = enc[key]
            tss.append(ts); vtoks.append((dW // 16) * (dH // 16)); ress.append([dW, dH])
        if ok:
            prepared.append((it, tss, sum(vtoks), ress))
    del vq; torch.cuda.empty_cache()
    print(f"[GPU{gpu_id}] encoded {len(enc)} images for {len(prepared)} items ({time.time()-t0:.0f}s)", flush=True)

    # Phase 2: model + tokenizer, batched generate.
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map=device, trust_remote_code=True)
    model.eval()
    stop_ids = [tokenizer.eos_token_id]
    aend = tokenizer.convert_tokens_to_ids("<|assistant_end|>")
    if isinstance(aend, int) and aend != tokenizer.unk_token_id:
        stop_ids.append(aend)

    tasks = [(it, build_prompt(tokenizer, it, tss, build_mcq_prompt, MCQ_SYSTEM, ANSWER_INSTRUCTION), vtok, ress)
             for (it, tss, vtok, ress) in prepared]

    do_sample = args.temperature > 0
    results, bs, t0 = [], args.batch_size, time.time()
    for s in range(0, len(tasks), bs):
        batch = tasks[s:s + bs]
        encb = tokenizer([t[1] for t in batch], return_tensors="pt", padding=True,
                         add_special_tokens=False).to(device)
        gkw = dict(max_new_tokens=args.max_new_tokens, eos_token_id=stop_ids,
                   pad_token_id=tokenizer.pad_token_id)
        gkw.update(dict(do_sample=True, temperature=args.temperature) if do_sample else dict(do_sample=False))
        with torch.no_grad():
            out = model.generate(**encb, **gkw)
        gen = out[:, encb["input_ids"].shape[1]:]
        for (it, _, vtok, ress), row, in_row in zip(batch, gen, encb["input_ids"]):
            glen = len(row)
            for j, tid in enumerate(row.tolist()):
                if tid in stop_ids:
                    glen = j
                    break
            text = tokenizer.decode(row, skip_special_tokens=False).strip()
            qtype = it["qtype"]
            pred_letter = (extract_letter(text, it["n_options"] or 26) if qtype == "mcq"
                           else extract_yesno(text) if qtype == "binary" else None)
            gold = it["gold_letter"] if qtype == "mcq" else it["gold_text"]
            rec = {
                "id": it["uid"], "bench": it["bench"], "qtype": qtype, "prediction": text,
                "pred_letter": pred_letter, "gold": gold, "n_options": it["n_options"],
                "tools_called": [], "n_turns": 1, "per_turn_tokens": [int(glen)],
                "crop_coords": [], "prompt_tokens": int((in_row != tokenizer.pad_token_id).sum()),
                "visual_tokens": int(vtok), "image_resolution": ress,
                "groups": it["groups"], "seed": args.seed, "temperature": args.temperature,
            }
            rec["correct"] = bool(is_correct(rec, QTYPE_TO_MODE[qtype]))
            results.append(rec)
        if (s // bs + 1) % 20 == 0:
            done = s + len(batch)
            print(f"[GPU{gpu_id}] {done}/{len(tasks)} ({done/(time.time()-t0):.1f}/s)", flush=True)

    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[GPU{gpu_id}] wrote {len(results)} -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Track C unified eval harness")
    ap.add_argument("--metadata", required=True, help="holdout.jsonl or a benchmark metadata.jsonl")
    ap.add_argument("--config", default="configs/apertus.yaml")
    ap.add_argument("--checkpoint", default=None, help="override config model.checkpoint")
    ap.add_argument("--tools", choices=["off", "on"], default="off")
    ap.add_argument("--out-dir", default=None, help="default: metadata's directory")
    ap.add_argument("--bench", default=None, help="bench tag for records (default from schema)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-turns", type=int, default=3, help="tools-on: max assistant turns (matches RL max_assistant_turns)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    checkpoint = args.checkpoint or cfg["model"]["checkpoint"]
    meta_path = Path(args.metadata)
    dataset_dir = meta_path.parent
    out_dir = Path(args.out_dir) if args.out_dir else dataset_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = [json.loads(l) for l in open(meta_path) if l.strip()]
    if args.limit:
        raw = raw[: args.limit]
    records = [normalize_record(r, dataset_dir, args.bench or "bench") for r in raw]
    print(f"Loaded {len(records)} items from {meta_path}  (checkpoint={checkpoint})")

    if args.tools == "on":
        from inference.tool_loop import run_tools_on
        run_tools_on(records, cfg, checkpoint, out_dir, args)
        return

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        print("ERROR: no GPU (run on a compute node)")
        sys.exit(1)
    print(f"Sharding {len(records)} items across {n_gpus} GPU(s), batch_size={args.batch_size}, "
          f"temperature={args.temperature}, seed={args.seed}")

    shards = [records[g::n_gpus] for g in range(n_gpus)]
    partials = [out_dir / f"_partial_gpu{g}.jsonl" for g in range(n_gpus)]
    mp.set_start_method("spawn", force=True)
    procs = []
    for g in range(n_gpus):
        p = mp.Process(target=worker, args=(g, shards[g], cfg, checkpoint, partials[g], args))
        p.start(); procs.append(p)
    for p in procs:
        p.join()
    for g, p in enumerate(procs):
        if p.exitcode != 0:
            print(f"ERROR: worker GPU{g} exit {p.exitcode}")
            sys.exit(1)

    merged = []
    for pp in partials:
        merged += [json.loads(l) for l in open(pp) if l.strip()]
    merged.sort(key=lambda r: str(r["id"]))
    final = out_dir / "predictions.jsonl"
    with open(final, "w") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for pp in partials:
        pp.unlink(missing_ok=True)

    n_correct = sum(r["correct"] for r in merged)
    print(f"\n=== {len(merged)} predictions -> {final} ===")
    print(f"raw harness accuracy (un-grouped): {n_correct}/{len(merged)} = "
          f"{n_correct/max(1,len(merged)):.4f}  (authoritative scoring via score_eval.py)")


if __name__ == "__main__":
    main()
