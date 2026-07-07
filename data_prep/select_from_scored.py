"""Select a custom MCQ subset from a difficulty-filter scored.jsonl.

scored.jsonl holds every scored MCQ with its pass-rate `filter.frac` (kept AND
dropped). This picks an exact number of items PER frac bucket (optionally per
source), with no re-inference — so the difficulty distribution of the training
pool can be dialed precisely and reproducibly.

Examples:
    # keep all of every bucket except drop frac=1.0:
    python data_prep/select_from_scored.py --scored .../scored.jsonl --out .../selected.jsonl \
        --keep 1.0=0 --default all

    # keep all 2444 of frac=0, cap the 0.5 spike to 8000, drop frac=1.0, balanced per source:
    python data_prep/select_from_scored.py --scored .../scored.jsonl --out .../selected.jsonl \
        --keep 0.0=all 0.5=8000 1.0=0 --default all --per-source
"""

import argparse
import collections
import json
import random
from pathlib import Path


def parse_spec(items):
    spec = {}
    for it in items or []:
        k, v = it.split("=")
        spec[round(float(k), 3)] = v  # value: an int count or "all"
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True, help="path to scored.jsonl")
    ap.add_argument("--out", required=True, help="output selected.jsonl")
    ap.add_argument("--keep", nargs="*", help='per-bucket spec: e.g. 0.0=2000 0.5=8000 1.0=0 (int or "all")')
    ap.add_argument("--default", default="all", help='spec for unlisted buckets: "all", "0", or an int count')
    ap.add_argument("--per-source", action="store_true", help="apply --keep counts separately to sat and gqa")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = [json.loads(l) for l in open(args.scored) if l.strip()]
    spec = parse_spec(args.keep)

    def bucketize(rs):
        b = collections.defaultdict(list)
        for r in rs:
            b[round(r["filter"]["frac"], 3)].append(r)
        return b

    def take(bucket_rows, frac):
        v = spec.get(frac, args.default)
        n = len(bucket_rows) if v == "all" else min(int(v), len(bucket_rows))
        rng.shuffle(bucket_rows)
        return bucket_rows[:n]

    selected = []
    if args.per_source:
        for src in ("sat", "gqa"):
            for frac, brs in bucketize([r for r in rows if r["source"] == src]).items():
                selected += take(brs, frac)
    else:
        for frac, brs in bucketize(rows).items():
            selected += take(brs, frac)

    rng.shuffle(selected)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fr = collections.Counter(round(r["filter"]["frac"], 3) for r in selected)
    sr = collections.Counter(r["source"] for r in selected)
    print(f"scored input: {len(rows)}  ->  selected: {len(selected)}  -> {out}")
    print(f"frac distribution: {dict(sorted(fr.items()))}")
    print(f"source split: {dict(sr)}")


if __name__ == "__main__":
    main()
