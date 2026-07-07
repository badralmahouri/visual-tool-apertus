"""Track C image-perception gate — "did training break image-reading?"

Compares a candidate checkpoint's accuracy on the PERCEPTION SUBSET of the held-out 500
against a frozen base reference. Uses OUR OWN held-out data only — NEVER a benchmark — so
running it every checkpoint can't contaminate the reported suite.

Perception subset = the held-out questions that most directly test reading the image:
  SAT spatial + SAT count  +  GQA verify/* (yes/no about image content).
History: a prior Megatron CoF SFT silently destroyed image-reading; this is the detector
(the fix — freezing image-token embedding rows 131272-262343 — is Track B's job).

It reads run_eval predictions.jsonl (no model run of its own). Two modes:
  --make-reference   compute the subset metric on the BASE predictions -> base_reference.json
  (default)          compute it on a CANDIDATE predictions file, compare to the reference,
                     PASS/FAIL on a regression threshold, write gate_result.json, exit 1 on FAIL.

Usage:
    # freeze the base reference (once, after the base holdout run)
    python evaluation/perception_gate.py --predictions results/baseline_mcqa/predictions.jsonl \
        --make-reference --out results/perception_gate/base_reference.json
    # gate a candidate checkpoint's holdout predictions
    python evaluation/perception_gate.py --predictions results/perception_gate/<ckpt>/predictions.jsonl \
        --base-ref results/perception_gate/base_reference.json --out results/perception_gate/<ckpt>/gate_result.json
"""

import argparse
import collections
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.score_eval import is_correct


def is_perception(qtype):
    qtype = qtype or ""
    return qtype in {"spatial", "count"} or qtype.startswith("verify")


def subset_metric(predictions_path):
    recs = [json.loads(l) for l in open(predictions_path) if l.strip()]
    sub = [r for r in recs if is_perception(r.get("groups", {}).get("qtype"))]
    flags = [is_correct(r, "mcq_letter") for r in sub]
    by_qtype = collections.defaultdict(list)
    for r, c in zip(sub, flags):
        by_qtype[r.get("groups", {}).get("qtype")].append(c)
    return {
        "perception_accuracy": round(sum(flags) / len(flags), 4) if flags else 0.0,
        "n": len(sub),
        "by_qtype": {k: {"accuracy": round(sum(v) / len(v), 4), "n": len(v)}
                     for k, v in sorted(by_qtype.items())},
        "predictions_file": str(predictions_path),
    }


def main():
    ap = argparse.ArgumentParser(description="Image-perception gate (held-out perception subset)")
    ap.add_argument("--predictions", required=True, help="run_eval predictions.jsonl on the held-out 500")
    ap.add_argument("--make-reference", action="store_true", help="write this as the frozen base reference")
    ap.add_argument("--base-ref", default="results/perception_gate/base_reference.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--delta", type=float, default=0.05, help="max absolute accuracy drop allowed")
    ap.add_argument("--rel-floor", type=float, default=0.70, help="candidate must stay >= floor*base")
    args = ap.parse_args()

    m = subset_metric(args.predictions)

    if args.make_reference:
        out = Path(args.out or args.base_ref)
        out.parent.mkdir(parents=True, exist_ok=True)
        m["timestamp"] = datetime.now().isoformat()
        with open(out, "w") as f:
            json.dump(m, f, indent=2)
        print(f"BASE REFERENCE perception_accuracy={m['perception_accuracy']} (n={m['n']}) -> {out}")
        for q, v in m["by_qtype"].items():
            print(f"  {q}: {v['accuracy']} ({v['n']})")
        return

    base = json.load(open(args.base_ref))
    b, c = base["perception_accuracy"], m["perception_accuracy"]
    passed = (c >= b - args.delta) and (c >= b * args.rel_floor)
    result = {
        "verdict": "PASS" if passed else "FAIL",
        "base_perception_accuracy": b, "candidate_perception_accuracy": c,
        "delta": round(c - b, 4), "allowed_drop": args.delta, "rel_floor": args.rel_floor,
        "n": m["n"], "candidate_by_qtype": m["by_qtype"],
        "candidate_predictions": args.predictions, "timestamp": datetime.now().isoformat(),
    }
    out = Path(args.out or (Path(args.predictions).parent / "gate_result.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"PERCEPTION GATE: {result['verdict']}  base={b}  candidate={c}  delta={result['delta']}  -> {out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
