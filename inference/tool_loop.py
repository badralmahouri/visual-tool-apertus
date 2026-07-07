"""Tools-ON multi-turn eval loop (standalone HF, NO Ray/SGLang) — SMOKE-TEST ONLY.

A thin local analog of data_prep/apertus_rl_dataset.py::ApertusToolAgentLoop. Driven by
inference/run_eval.py --tools on. The base img-SFT checkpoint is NOT tool-trained, so it
emits ~no tool calls — this path is validated for PLUMBING only (parser -> tool.execute ->
re-template) and becomes numerically meaningful on a cold-start SFT / RL checkpoint.

Per example (sequential, cuda:0; smoke scale): build [system,user] with the tool prompt,
then loop up to max_turns: generate -> parse <|tools_prefix|>[{tool:args}]<|tools_suffix|>
-> execute tools -> append the bracketed tool observation -> continue; stop on
display_answers / no-call / turn budget; force a letter from the last text at budget.

Standalone synthetic-call smoke test (proves the tool path without a tool-trained model):
    python inference/tool_loop.py --smoke --config configs/apertus.yaml \
        --tool-config configs/vtool_rl_tool_config.yaml --metadata results/baseline_mcqa/holdout.jsonl
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from uuid import uuid4

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.vision import encode_image, load_vq_model, smart_resize
from data_prep.prepare_vtool_rl_parse import (
    APERTUS_SYSTEM, APERTUS_INSTRUCTION, build_user_content, load_tool_schemas)
from evaluation.score_eval import extract_letter, extract_yesno, is_correct

TOOL_RE = re.compile(r"<\|tools_prefix\|>(.*?)<\|tools_suffix\|>", re.DOTALL)
DEFAULT_TOOL_CONFIG = str(PROJECT_ROOT / "configs" / "vtool_rl_tool_config.yaml")


def parse_tool_calls(text):
    """Apertus native: <|tools_prefix|>[{name:args} | {"name","arguments"}]<|tools_suffix|>."""
    out = []
    for m in TOOL_RE.findall(text):
        try:
            arr = json.loads(m)
        except Exception:
            continue
        if not isinstance(arr, list):
            arr = [arr]
        for c in arr:
            if not isinstance(c, dict):
                continue
            if "name" in c and "arguments" in c:
                out.append((str(c["name"]), c["arguments"]))
            elif len(c) == 1:
                n, a = next(iter(c.items()))
                out.append((str(n), a))
    return out


def _load_tools(tool_config):
    """Instantiate the verl tool objects + return {name: tool} and unwrapped schemas."""
    from verl.tools.utils.tool_registry import initialize_tools_from_config
    tools = initialize_tools_from_config(tool_config)
    by_name = {t.get_openai_tool_schema().function.name: t for t in tools}
    schemas = load_tool_schemas(tool_config)  # unwrapped for apply_chat_template
    return by_name, schemas


async def _run_one(it, tokenizer, model, device, vq, tools_by_name, schemas, args, inject=None):
    """One example through the multi-turn loop. Returns the rich prediction record."""
    img_path = it["image_paths"][0]
    from PIL import Image
    resized = smart_resize(Image.open(img_path).convert("RGB"), max_patches=2048)
    dW, dH = resized.size
    token_str = encode_image(resized, vq, max_patches=2048)
    user = build_user_content(token_str, it["question"], it["options"])
    base_prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": APERTUS_SYSTEM}, {"role": "user", "content": user}],
        tools=schemas, enable_thinking=True, add_generation_prompt=True, tokenize=False)

    # per-example tool instances + their create_kwargs (zoom rescales displayed->original)
    tools_kwargs = {
        "image_zoom_in_tool": {"image_path": img_path, "displayed_size": [dW, dH]},
        "line_drawing_tool": {"image_path": img_path},
        "rotate_flip_tool": {"image_path": img_path},
    }
    instances = {}
    for name, tool in tools_by_name.items():
        if name in tools_kwargs:
            iid, _ = await tool.create(instance_id=str(uuid4()), create_kwargs=tools_kwargs[name])
            instances[name] = iid

    prompt = base_prompt
    tools_called, per_turn_tokens, crop_coords = [], [], []
    final_text, n_turns = "", 0
    for turn in range(args.max_turns):
        n_turns += 1
        if inject and turn == 0:
            gen_text = inject  # synthetic assistant turn to exercise the tool path
            per_turn_tokens.append(len(tokenizer.encode(gen_text, add_special_tokens=False)))
        else:
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            gen = out[0, ids["input_ids"].shape[1]:]
            per_turn_tokens.append(int(gen.shape[0]))
            gen_text = tokenizer.decode(gen, skip_special_tokens=False)
        final_text = gen_text
        calls = parse_tool_calls(gen_text)
        ext = [(n, a) for (n, a) in calls if n != "display_answers"]
        if not calls or any(n == "display_answers" for n, _ in calls) or turn == args.max_turns - 1:
            break
        # execute external tool calls, collect bracketed observation
        obs_parts = []
        for name, raw_args in ext:
            tools_called.append(name)
            arguments = raw_args if isinstance(raw_args, dict) else (json.loads(raw_args) if isinstance(raw_args, str) else {})
            tool = tools_by_name.get(name)
            if tool is None or name not in instances:
                obs_parts.append(f"Error: unknown tool {name}")
                continue
            resp, _reward, metrics = await tool.execute(instances[name], arguments)
            obs_parts.append(resp.text or "")
            if metrics.get("bbox"):
                crop_coords.append(metrics["bbox"])
        prompt = prompt + gen_text + "[" + ",".join(obs_parts) + "]"

    for name, iid in instances.items():
        await tools_by_name[name].release(iid)

    qtype = it["qtype"]
    pred_letter = (extract_letter(final_text, it["n_options"] or 26) if qtype == "mcq"
                   else extract_yesno(final_text) if qtype == "binary" else None)
    gold = it["gold_letter"] if qtype == "mcq" else it["gold_text"]
    rec = {
        "id": it["uid"], "bench": it["bench"], "prediction": final_text,
        "pred_letter": pred_letter, "gold": gold, "n_options": it["n_options"],
        "tools_called": tools_called, "n_turns": n_turns, "per_turn_tokens": per_turn_tokens,
        "crop_coords": crop_coords, "prompt_tokens": len(tokenizer.encode(base_prompt, add_special_tokens=False)),
        "visual_tokens": (dW // 16) * (dH // 16), "image_resolution": [[dW, dH]],
        "groups": it["groups"], "seed": args.seed, "temperature": args.temperature,
    }
    mode = {"mcq": "mcq_letter", "binary": "binary_f1", "open": "vqa"}[qtype]
    rec["correct"] = bool(is_correct(rec, mode))
    return rec


def run_tools_on(records, cfg, checkpoint, out_dir, args):
    """Entry point used by run_eval.py --tools on (single GPU, sequential; smoke scale)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda:0"
    tool_config = getattr(args, "tool_config", None) or DEFAULT_TOOL_CONFIG
    tools_by_name, schemas = _load_tools(tool_config)
    vq = load_vq_model(cfg["model"]["vq_model"], device=device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map=device, trust_remote_code=True).eval()

    inject = getattr(args, "_inject", None)
    print(f"TOOLS-ON loop: {len(records)} items, max_turns={args.max_turns}, tools={list(tools_by_name)}")
    print("NOTE: base img-SFT emits ~no tool calls; this path is smoke/plumbing only until a cold-start ckpt.")
    results = [asyncio.run(_run_one(it, tokenizer, model, device, vq, tools_by_name, schemas, args, inject))
               for it in records]

    out = Path(out_dir) / "predictions.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_tool = sum(1 for r in results if r["tools_called"])
    print(f"wrote {len(results)} -> {out}  ({n_tool} used >=1 tool)")


def main():
    """Standalone smoke: inject a synthetic zoom call to prove parser->execute->re-template."""
    from inference.run_eval import normalize_record
    ap = argparse.ArgumentParser(description="Tools-ON loop smoke test")
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--config", default="configs/apertus.yaml")
    ap.add_argument("--tool-config", default=DEFAULT_TOOL_CONFIG)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out-dir", default="results/_tool_smoke")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--smoke", action="store_true", help="inject a synthetic zoom tool call")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    checkpoint = args.checkpoint or cfg["model"]["checkpoint"]
    meta = Path(args.metadata)
    raw = [json.loads(l) for l in open(meta) if l.strip()][: args.limit]
    records = [normalize_record(r, meta.parent, "smoke") for r in raw]
    if args.smoke:
        # a hand-written tool call: zoom into a fixed box, then answer A — exercises the full path
        args._inject = ('<|tools_prefix|>[{"image_zoom_in_tool": {"bbox_2d": [0, 0, 64, 64]}}]<|tools_suffix|>')
    run_tools_on(records, cfg, checkpoint, args.out_dir, args)


if __name__ == "__main__":
    main()
