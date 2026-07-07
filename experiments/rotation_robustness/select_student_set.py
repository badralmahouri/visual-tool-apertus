"""Select the student's rotation-probe set: items the BASE student answers correctly at 0 deg
ACROSS ALL circular option orders (position-invariant correct = genuine understanding).

Reads a run_eval predictions.jsonl produced on a curation metadata (angle 0, option-rotated),
computes per base_item the fraction of option-shifts answered correctly, and lists/writes the
passers (frac >= --min-frac, default 1.0). Prefer these for the probe so there is real upright
competence whose collapse under image rotation can be measured.

Usage:
  python .../select_student_set.py --predictions .../runs/curate/predictions.jsonl --min-frac 1.0
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def source_questions(pool_jsonl=None):
    idx = {}
    for bench in ("cvbench", "blink"):
        for l in open(PROJECT_ROOT / "data_prep" / bench / "metadata.jsonl"):
            if l.strip():
                r = json.loads(l)
                idx[r["id"]] = r
    if pool_jsonl:
        for l in open(pool_jsonl):
            if l.strip():
                r = json.loads(l)
                r.setdefault("answer_text", r["options"][int(r.get("answer_idx", 0))])
                idx[r["id"]] = r
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--min-frac", type=float, default=1.0)
    ap.add_argument("--pool-jsonl", default=None, help="extra source jsonl for question text (e.g. GQA pool)")
    ap.add_argument("--out", default=None, help="write passer ids here (default: alongside predictions)")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.predictions) if l.strip()]
    by_item = defaultdict(list)
    for r in recs:
        g = r.get("groups", {})
        if g.get("angle") == 0:
            by_item[g["base_item"]].append(bool(r.get("correct")))
    src = source_questions(args.pool_jsonl)

    rows = []
    for it, flags in by_item.items():
        frac = sum(flags) / len(flags)
        q = src.get(it, {})
        rows.append((frac, it, q.get("answer_text"), len(q.get("options") or []),
                     q.get("question", "")[:60]))
    rows.sort(key=lambda x: (-x[0], x[1]))

    from collections import Counter
    dist = Counter(round(r[0], 3) for r in rows)
    passers = [r for r in rows if r[0] >= args.min_frac]
    print(f"pool items: {len(rows)}  |  frac distribution: {dict(sorted(dist.items()))}")
    print(f"passers (frac >= {args.min_frac}): {len(passers)}")
    print(f"{'frac':>5} {'id':22} {'cnt':>3} {'nopt':>4}  question")
    for frac, it, cnt, nopt, q in passers:
        print(f"{frac:5.2f} {it:22} {str(cnt):>3} {nopt:>4}  {q}")

    out = Path(args.out) if args.out else Path(args.predictions).parent / "passers.txt"
    with open(out, "w") as f:
        for frac, it, cnt, nopt, q in passers:
            f.write(f"{it}\n")
    print(f"\nwrote {len(passers)} passer ids -> {out}")


if __name__ == "__main__":
    main()
