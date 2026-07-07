"""Track C unified scorer for run_eval.py predictions.

Consumes predictions.jsonl (the rich per-example record run_eval.py writes) and
produces grouped metrics + a *_stats.json summary. Modes:

  mcq_letter   accuracy on the extracted option letter (held-out, CV-Bench, BLINK, MMMU-mcq)
  binary_f1    yes/no F1 per group + avg (+ accuracy)            (POPE)
  pair         MCQ letter accuracy + PAIR accuracy by groups.pair_id (MMVP)
  vqa          normalized string match against gold (MMMU-open / fallback)

`--group-by` takes one or more record-group fields (e.g. source,frac_bin / task /
subtask / category / subject). When grouped, reports BOTH micro (overall) and
macro (mean of per-group) accuracy — CV-Bench/BLINK headline = the macro number.

Seed sweep: pass a glob matching several prediction files (one per seed) and the
headline metric is reduced to mean +/- std (ReVPT "average of 3 runs").

Usage:
    python evaluation/score_eval.py --predictions results/baseline_mcqa/predictions.jsonl \
        --mode mcq_letter --group-by source,frac_bin
    python evaluation/score_eval.py --predictions 'results/benchmarks/pope/predictions.jsonl' \
        --mode binary_f1 --group-by category
    python evaluation/score_eval.py --predictions 'results/.../seed*/predictions.jsonl' \
        --mode mcq_letter
"""

import argparse
import collections
import glob
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.compute_accuracy import normalize_answer


def extract_letter(text, k):
    """Robust MCQ letter extraction (mirrors data_prep/difficulty_filter.py:extract_letter)."""
    valid = {chr(65 + i) for i in range(k)}
    if "<|inner_suffix|>" in text:
        text = text.split("<|inner_suffix|>")[-1]
    t = re.sub(r"<\|[^|]*\|>", " ", text).upper()
    for pat in (r"\(([A-Z])\)", r"\b([A-Z])\b"):
        for c in re.findall(pat, t):
            if c in valid:
                return c
    return None


def extract_yesno(text):
    """First explicit yes/no token in the model text; None if neither."""
    t = re.sub(r"<\|[^|]*\|>", " ", text).lower()
    m = re.search(r"\b(yes|no)\b", t)
    return m.group(1) if m else None


def is_correct(rec, mode):
    """Authoritative per-example correctness recomputed from raw prediction + gold.

    mode 'auto' dispatches per-record on rec['qtype'] (for mixed sets like MMMU)."""
    if mode == "auto":
        mode = {"mcq": "mcq_letter", "binary": "binary_f1", "open": "vqa"}.get(rec.get("qtype", "mcq"), "mcq_letter")
    pred = rec.get("prediction", "") or ""
    gold = rec.get("gold")
    if mode in ("mcq_letter", "pair"):
        k = rec.get("n_options") or 26
        return extract_letter(pred, k) == (str(gold).strip().upper() if gold else None)
    if mode == "binary_f1":
        return extract_yesno(pred) == (str(gold).strip().lower() if gold else None)
    if mode == "vqa":
        golds = gold if isinstance(gold, list) else [gold]
        p = normalize_answer(pred)
        return any(normalize_answer(str(g)) == p for g in golds if g is not None)
    raise ValueError(f"unknown mode {mode}")


def _acc(flags):
    return round(sum(flags) / len(flags), 4) if flags else 0.0


def grouped(records, mode, group_fields):
    """Return per-group accuracy for each requested group field + macro average."""
    out = {}
    for gf in group_fields:
        cells = collections.defaultdict(list)
        for r in records:
            key = r.get("groups", {}).get(gf)
            if key is not None:
                cells[str(key)].append(r["_correct"])
        per = {k: {"accuracy": _acc(v), "n": len(v), "correct": int(sum(v))}
               for k, v in sorted(cells.items())}
        macro = round(sum(c["accuracy"] for c in per.values()) / len(per), 4) if per else 0.0
        out[gf] = {"per_group": per, "macro_accuracy": macro}
    return out


def pope_f1(records, group_field="category"):
    """POPE F1 (positive class = 'yes') per setting + average + accuracy."""
    cells = collections.defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "n": 0, "correct": 0})
    for r in records:
        setting = str(r.get("groups", {}).get(group_field, "all"))
        pred = extract_yesno(r.get("prediction", "") or "")
        gold = (str(r.get("gold")).strip().lower() if r.get("gold") else None)
        c = cells[setting]
        c["n"] += 1
        c["correct"] += int(pred == gold)
        if pred == "yes" and gold == "yes":
            c["tp"] += 1
        elif pred == "yes" and gold == "no":
            c["fp"] += 1
        elif pred != "yes" and gold == "yes":
            c["fn"] += 1
    per = {}
    for s, c in sorted(cells.items()):
        denom = 2 * c["tp"] + c["fp"] + c["fn"]
        f1 = round(2 * c["tp"] / denom, 4) if denom else 0.0
        per[s] = {"f1": f1, "accuracy": round(c["correct"] / c["n"], 4) if c["n"] else 0.0,
                  "n": c["n"], "tp": c["tp"], "fp": c["fp"], "fn": c["fn"]}
    avg_f1 = round(sum(v["f1"] for v in per.values()) / len(per), 4) if per else 0.0
    return {"per_setting": per, "avg_f1": avg_f1}


def pair_accuracy(records):
    """MMVP pair accuracy: a pair (groups.pair_id) is correct iff ALL its rows are correct."""
    pairs = collections.defaultdict(list)
    for r in records:
        pid = r.get("groups", {}).get("pair_id")
        if pid is not None:
            pairs[pid].append(r["_correct"])
    flags = [all(v) for v in pairs.values()]
    return {"pair_accuracy": _acc(flags), "n_pairs": len(flags),
            "per_row_accuracy": _acc([r["_correct"] for r in records])}


def score_one(path, mode, group_fields):
    records = [json.loads(l) for l in open(path) if l.strip()]
    for r in records:
        r["_correct"] = bool(is_correct(r, mode))
    overall = _acc([r["_correct"] for r in records])
    stats = {"mode": mode, "n": len(records), "overall_accuracy": overall,
             "predictions_file": str(path), "timestamp": datetime.now().isoformat()}
    if group_fields:
        stats["grouped"] = grouped(records, mode, group_fields)
    if mode == "binary_f1":
        stats["pope"] = pope_f1(records)
        stats["headline"] = stats["pope"]["avg_f1"]
    elif mode == "pair":
        stats["pair"] = pair_accuracy(records)
        stats["headline"] = stats["pair"]["pair_accuracy"]
    else:
        # CV-Bench/BLINK headline = macro over the (single) group field, else overall.
        if group_fields and len(group_fields) == 1:
            stats["headline"] = stats["grouped"][group_fields[0]]["macro_accuracy"]
        else:
            stats["headline"] = overall
    return records, stats


def main():
    ap = argparse.ArgumentParser(description="Track C unified scorer")
    ap.add_argument("--predictions", required=True, help="path or glob (multiple = seed sweep)")
    ap.add_argument("--mode", required=True, choices=["mcq_letter", "binary_f1", "pair", "vqa", "auto"])
    ap.add_argument("--group-by", default="", help="comma-separated record group fields")
    ap.add_argument("--output", default=None, help="stats json (default: <predictions_dir>/stats.json)")
    args = ap.parse_args()

    group_fields = [g for g in args.group_by.split(",") if g]
    paths = sorted(glob.glob(args.predictions))
    if not paths:
        print(f"ERROR: no predictions match {args.predictions}")
        sys.exit(1)

    all_stats = []
    for p in paths:
        records, stats = score_one(p, args.mode, group_fields)
        all_stats.append(stats)
        # persist per-example scores next to each predictions file
        sp = Path(p).parent / "scores.jsonl"
        with open(sp, "w") as f:
            for r in records:
                f.write(json.dumps({"id": r.get("id"), "correct": r["_correct"],
                                    "pred_letter": r.get("pred_letter"), "gold": r.get("gold"),
                                    "groups": r.get("groups", {})}, ensure_ascii=False) + "\n")

    if len(all_stats) == 1:
        summary = all_stats[0]
    else:
        heads = [s["headline"] for s in all_stats]
        mean = sum(heads) / len(heads)
        std = math.sqrt(sum((h - mean) ** 2 for h in heads) / len(heads))
        summary = {"mode": args.mode, "n_seeds": len(all_stats),
                   "headline_mean": round(mean, 4), "headline_std": round(std, 4),
                   "per_seed": all_stats}

    out = Path(args.output) if args.output else Path(paths[0]).parent / "stats.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"mode={args.mode}  files={len(paths)}")
    if len(all_stats) == 1:
        print(f"  overall_accuracy={summary['overall_accuracy']}  headline={summary['headline']}")
        for gf, g in summary.get("grouped", {}).items():
            print(f"  by {gf}: macro={g['macro_accuracy']}  " +
                  " ".join(f"{k}={v['accuracy']}({v['n']})" for k, v in g["per_group"].items()))
        if "pope" in summary:
            print(f"  POPE avg_f1={summary['pope']['avg_f1']}  " +
                  " ".join(f"{k}:f1={v['f1']}" for k, v in summary["pope"]["per_setting"].items()))
        if "pair" in summary:
            print(f"  pair_accuracy={summary['pair']['pair_accuracy']} ({summary['pair']['n_pairs']} pairs)")
    else:
        print(f"  headline {summary['headline_mean']} +/- {summary['headline_std']} over {summary['n_seeds']} seeds")
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
