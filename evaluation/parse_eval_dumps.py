"""Parse Option-C eval dumps -> one tidy per-example JSONL + a summary table.

Each variant's verl val_only run (eval_c.slurm) dumps one file per val_file (benchmark),
in val_files order, to results/c_eval/<variant>/{0,1,2,3,4}.jsonl. We attach
bench/split/orig_res from the matching benchmark parquet (row-aligned, sanity-checked on
ground truth), and parse the trajectory for tool usage. This is the single source for
every eval plot (acc/per-split tables, tool-usage % Fig.5, zoom-vs-resolution, case studies).

Usage:
  python3 evaluation/parse_eval_dumps.py --variant coldstart
  python3 evaluation/parse_eval_dumps.py --all      # every variant under results/c_eval/
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BENCHES = ["cvbench", "blink", "mmvp", "mmmu", "pope"]  # val_files order in eval_c.slurm
SPLIT_KEY = {"cvbench": "task", "blink": "subtask", "mmmu": "subject",
             "pope": "category", "mmvp": None}
TOOLS_BLOCK = re.compile(r"<\|tools_prefix\|>(\[.*?\])<\|tools_suffix\|>", re.DOTALL)


def parse_tools(output: str):
    """Return list of {name, args, bbox} for each tool call in the trajectory."""
    calls = []
    blocks = TOOLS_BLOCK.findall(output) or re.findall(r"\[\{.*?\}\}?\]", output, re.DOTALL)
    for b in blocks:
        try:
            arr = json.loads(b)
        except Exception:
            continue
        for c in arr if isinstance(arr, list) else [arr]:
            if not isinstance(c, dict) or len(c) != 1:
                continue
            name, args = next(iter(c.items()))
            calls.append({"name": name, "args": args,
                          "bbox": args.get("bbox_2d") if isinstance(args, dict) else None})
    return calls


def parse_variant(variant: str):
    dump_dir = ROOT / "results" / "c_eval" / variant
    # Only the numeric verl dumps (0.jsonl, 1.jsonl, ...); exclude our own parsed.jsonl,
    # which would otherwise be re-ingested on every re-run and corrupt the alignment/tool stats.
    files = sorted((p for p in dump_dir.glob("*.jsonl") if p.stem.isdigit()), key=lambda p: int(p.stem))
    if not files:
        print(f"  {variant}: no dump files in {dump_dir}")
        return None
    # verl dumps ONE combined file (all benchmarks concatenated in val_files order).
    # Concatenate dump files (file order) and the expected (bench, parquet_row) sequence,
    # then align by index with a ground-truth sanity check.
    dump = [json.loads(l) for f in files for l in open(f)]
    concat = []  # (bench, parquet_row) in val_files order
    for b in BENCHES:
        for r in pq.read_table(ROOT / "data_prep" / "benchmarks_rl" / b / "val.parquet").to_pylist():
            concat.append((b, r))
    if len(dump) != len(concat):
        print(f"  WARN {variant}: dump {len(dump)} != expected {len(concat)} rows")
    n = min(len(dump), len(concat))
    gt_ok = sum(1 for i in range(n) if str(dump[i].get("gts")) == str(concat[i][1]["reward_model"]["ground_truth"]))
    aligned = gt_ok >= 0.98 * n
    if not aligned:
        print(f"  WARN {variant}: gt-alignment {gt_ok}/{n} -> dump order may not match val_files order")

    out_records = []
    agg = defaultdict(lambda: {"per_split": defaultdict(lambda: [0, 0]),
                               "tool_counts": defaultdict(int), "n_tool_use": 0, "correct": 0, "n": 0})
    for i in range(n):
        d, (bench, p) = dump[i], concat[i]
        ei = p["extra_info"]
        sc = float(d.get("score", d.get("acc", -1)))
        ok = sc > 0
        tools = parse_tools(str(d.get("output", "")))
        used = sorted({t["name"] for t in tools if t["name"] != "display_answers"})
        groups = json.loads(ei.get("groups", "{}")) if isinstance(ei.get("groups"), str) else (ei.get("groups") or {})
        sk = SPLIT_KEY.get(bench)
        split = groups.get(sk, "all") if sk else "all"
        a = agg[bench]
        a["n"] += 1; a["correct"] += ok; a["n_tool_use"] += bool(used)
        a["per_split"][split][0] += ok; a["per_split"][split][1] += 1
        for t in used:
            a["tool_counts"][t] += 1
        out_records.append({
            "variant": variant, "bench": bench, "id": ei.get("index"),
            "split": split, "gt": d.get("gts"), "correct": bool(ok), "score": sc,
            "num_tool_calls": len(tools), "tools_used": used,
            "zoom_bboxes": [t["bbox"] for t in tools if t["name"] == "image_zoom_in_tool"],
            "orig_res": ei.get("orig_res"), "displayed_res": ei.get("displayed_res"),
        })
    summary = {}
    for bench, a in agg.items():
        summary[bench] = {
            "n": a["n"], "accuracy": round(a["correct"] / a["n"], 4) if a["n"] else None,
            "tool_use_rate": round(a["n_tool_use"] / a["n"], 4) if a["n"] else None,
            "tool_calls_by_type": dict(a["tool_counts"]),
            "per_split": {k: {"acc": round(v[0] / v[1], 4), "n": v[1]} for k, v in sorted(a["per_split"].items())},
            "gt_aligned": aligned,
        }
    # write
    out_jsonl = dump_dir / "parsed.jsonl"
    with open(out_jsonl, "w") as w:
        for r in out_records:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(summary, open(dump_dir / "summary.json", "w"), indent=2)
    print(f"\n=== {variant} ===")
    for b, s in summary.items():
        print(f"  {b}: acc={s['accuracy']} tool_use={s['tool_use_rate']} "
              f"tools={s['tool_calls_by_type']} (n={s['n']})")
    print(f"  -> {out_jsonl}  +  summary.json")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    base = ROOT / "results" / "c_eval"
    variants = ([d.name for d in base.iterdir() if d.is_dir()] if args.all
                else [args.variant])
    # Merge into the existing master_table rather than overwrite it, so a single
    # --variant run (or a parallel session) can't clobber other variants' entries.
    mt_path = base / "master_table.json"
    master = json.load(open(mt_path)) if mt_path.exists() else {}
    for v in variants:
        s = parse_variant(v)
        if s:
            master[v] = {b: s[b]["accuracy"] for b in s}
    if master:
        json.dump(master, open(mt_path, "w"), indent=2)
        print("\n=== MASTER TABLE (accuracy) ===")
        print(json.dumps(master, indent=2))


if __name__ == "__main__":
    main()
