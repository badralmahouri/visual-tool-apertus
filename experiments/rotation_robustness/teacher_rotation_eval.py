"""Teacher (Qwen3-VL-235B) rotation-robustness driver — tools OFF, raw perception.

Reads the run_eval unified-schema metadata jsonl produced by build_rotation_dataset.py
and, per (image, angle) row, sends the pre-rotated PNG + a PLAIN MCQ prompt with NO tool
schema to the SGLang OpenAI-compatible server, then extracts the answer letter. Writes a
predictions.jsonl in the SAME record shape as inference/run_eval.py so evaluation/score_eval.py
and analyze_rotation.py treat teacher and student identically.

Reuses data_prep.teacher_generate.image_part (base64 PNG) and evaluation.score_eval
(extract_letter, is_correct). Talks only to localhost over plain HTTP (trust_env=False).

Usage (after the SGLang server is up):
    python experiments/rotation_robustness/teacher_rotation_eval.py \
        --metadata experiments/rotation_robustness/dataset/metadata.jsonl \
        --server http://127.0.0.1:30000 --model qwen3-vl \
        --out-dir experiments/rotation_robustness/runs/teacher
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from data_prep.teacher_generate import image_part
from evaluation.score_eval import extract_letter, is_correct

SYSTEM = ("You are a careful visual assistant. Answer the multiple-choice question about the "
          "image. Respond with only the letter of the correct option.")


def build_mcq_text(question, options):
    letters = [chr(ord("A") + i) for i in range(len(options))]
    opt_lines = "\n".join(f"{l}. {o}" for l, o in zip(letters, options))
    return f"Question: {question}\nOptions:\n{opt_lines}\n\nAnswer with only the letter."


async def ask(client, url, model, img, question, options, temperature, max_tokens, timeout):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [
            {"type": "text", "text": build_mcq_text(question, options)},
            image_part(img),
        ]},
    ]
    payload = {"model": model, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    r = await client.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return (r.json()["choices"][0]["message"].get("content") or "").strip()


async def amain(args):
    import httpx

    meta_path = Path(args.metadata)
    dataset_dir = meta_path.parent
    rows = [json.loads(l) for l in open(meta_path) if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"{args.server}/v1/chat/completions"

    async with httpx.AsyncClient(trust_env=False) as client:
        model = args.model
        if model is None:
            r = await client.get(f"{args.server}/v1/models", timeout=30)
            model = r.json()["data"][0]["id"]
        print(f"Using served model: {model}; {len(rows)} rows", flush=True)

        sem = asyncio.Semaphore(args.concurrency)
        done = 0
        t0 = time.time()

        async def one(row):
            nonlocal done
            n_opt = len(row["options"])
            p = row["image_files"][0]
            img_path = Path(p) if Path(p).is_absolute() else dataset_dir / p
            rec = {
                "id": row["id"], "bench": row.get("bench", "rotexp"), "qtype": "mcq",
                "gold": row["answer_letter"], "n_options": n_opt,
                "tools_called": [], "n_turns": 1,
                "groups": row.get("groups", {}),
                "seed": args.seed, "temperature": args.temperature,
            }
            async with sem:
                try:
                    img = Image.open(img_path).convert("RGB")
                    text = await ask(client, url, model, img, row["question"], row["options"],
                                     args.temperature, args.max_tokens, args.timeout)
                    rec["prediction"] = text
                except Exception as e:
                    rec["prediction"] = ""
                    rec["error"] = repr(e)
            rec["pred_letter"] = extract_letter(rec["prediction"], n_opt)
            rec["correct"] = bool(is_correct(rec, "mcq_letter"))
            done += 1
            if done % 40 == 0:
                print(f"  {done}/{len(rows)} ({done/(time.time()-t0):.1f}/s)", flush=True)
            return rec

        results = await asyncio.gather(*[one(r) for r in rows])

    results.sort(key=lambda r: str(r["id"]))
    out = out_dir / "predictions.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ok = sum(r["correct"] for r in results)
    n_err = sum(1 for r in results if r.get("error"))
    print(f"\n=== {len(results)} predictions -> {out} ===")
    print(f"raw accuracy (un-grouped): {n_ok}/{len(results)} = {n_ok/max(1,len(results)):.4f}"
          f"  errors={n_err}")


def main():
    ap = argparse.ArgumentParser(description="Teacher rotation-robustness driver (tools OFF)")
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default=None, help="served model name (autodetect if omitted)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
