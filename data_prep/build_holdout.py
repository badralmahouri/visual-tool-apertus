"""Track C / C1: build the FIXED held-out validation slice.

Carves ~500 items from the RICH RL pool (data_prep/coldstart_rich/rl_ids.txt, NOT
full_pool directly) so the slice is a strict subset of what Track A trains on and
excluding it is meaningful. Stratified HYBRID scheme:

  - exact 250 SAT / 250 GQA (source balance is the headline axis),
  - within each source, allocate across THAT source's frac bins (frac bins are
    source-dependent: GQA in {0,.25,.5,.75}, SAT in {0,.2,.4,.5,.6,.8}) with a
    per-cell FLOOR so rare bins (SAT 0.6/0.8) stay readable, remainder distributed
    proportional to cell size.

The 500 ids are FROZEN (seeded; re-running reproduces them). Outputs:
  results/baseline_mcqa/holdout_ids.txt     one id per line, sorted
  results/baseline_mcqa/holdout.jsonl       full pool records for the 500
  results/baseline_mcqa/holdout_strata.json realized per-cell counts + scheme + seed

holdout_ids.txt is handed to Track A to EXCLUDE from RL training.

Usage (CPU, login node):
    python data_prep/build_holdout.py
    python data_prep/build_holdout.py --n-per-source 250 --floor 15 --seed 42
"""

import argparse
import collections
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_pool(pool_path):
    pool = {}
    with open(pool_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                pool[rec["id"]] = rec
    return pool


def allocate(cells, target, floor):
    """Hybrid allocation over {bin: size}: floor per non-empty cell, remainder
    proportional to cell size (largest-remainder rounding), clamped to availability."""
    floors = {b: min(floor, s) for b, s in cells.items()}
    rem = target - sum(floors.values())
    if rem < 0:
        # More cells*floor than target: keep proportional floors only (degenerate, not hit here).
        scale = target / sum(floors.values())
        alloc = {b: int(floors[b] * scale) for b in cells}
        return _clamp_to_target(alloc, cells, target)
    total = sum(cells.values())
    raw = {b: rem * cells[b] / total for b in cells}
    base = {b: int(raw[b]) for b in cells}
    leftover = rem - sum(base.values())
    for b in sorted(cells, key=lambda b: raw[b] - base[b], reverse=True)[:leftover]:
        base[b] += 1
    alloc = {b: floors[b] + base[b] for b in cells}
    return _clamp_to_target(alloc, cells, target)


def _clamp_to_target(alloc, cells, target):
    """Clamp each cell to its availability; redistribute overflow to cells with headroom."""
    overflow = 0
    for b in cells:
        if alloc[b] > cells[b]:
            overflow += alloc[b] - cells[b]
            alloc[b] = cells[b]
    while overflow > 0:
        cand = [b for b in cells if alloc[b] < cells[b]]
        if not cand:
            break
        cand.sort(key=lambda b: cells[b] - alloc[b], reverse=True)
        alloc[cand[0]] += 1
        overflow -= 1
    return alloc


def main():
    import random

    ap = argparse.ArgumentParser(description="Build the frozen held-out validation slice (Track C / C1)")
    ap.add_argument("--rl-ids", default=str(PROJECT_ROOT / "data_prep" / "coldstart_rich" / "rl_ids.txt"))
    ap.add_argument("--pool", default=str(PROJECT_ROOT / "data_prep" / "pool" / "full_pool.jsonl"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "baseline_mcqa"))
    ap.add_argument("--n-per-source", type=int, default=250, help="exact items per source (SAT, GQA)")
    ap.add_argument("--floor", type=int, default=15, help="min items per non-empty (source,frac) cell")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rl_ids = [l.strip() for l in open(args.rl_ids) if l.strip()]
    pool = load_pool(args.pool)

    missing = [i for i in rl_ids if i not in pool]
    if missing:
        print(f"ERROR: {len(missing)} rl_ids not found in pool (e.g. {missing[:3]})")
        sys.exit(1)

    # Group candidate ids by (source, frac_bin).
    by_cell = collections.defaultdict(list)
    by_source = collections.defaultdict(dict)  # source -> {frac_bin: size}
    for i in rl_ids:
        rec = pool[i]
        src = rec["source"]
        fb = round(rec["filter"]["frac"], 3)
        by_cell[(src, fb)].append(i)
        by_source[src][fb] = by_source[src].get(fb, 0) + 1

    selected, realized = [], {}
    for src in sorted(by_source):
        alloc = allocate(by_source[src], args.n_per_source, args.floor)
        realized[src] = {}
        for fb in sorted(alloc):
            members = sorted(by_cell[(src, fb)])  # stable order before seeded shuffle
            rng.shuffle(members)
            take = members[: alloc[fb]]
            selected.extend(take)
            realized[src][str(fb)] = len(take)
        got = sum(realized[src].values())
        if got != args.n_per_source:
            print(f"WARN: {src} allocated {got} != target {args.n_per_source}")

    selected = sorted(set(selected))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "holdout_ids.txt", "w") as f:
        for i in selected:
            f.write(i + "\n")
    with open(out_dir / "holdout.jsonl", "w") as f:
        for i in selected:
            f.write(json.dumps(pool[i], ensure_ascii=False) + "\n")

    frac_dist = collections.Counter(round(pool[i]["filter"]["frac"], 3) for i in selected)
    src_dist = collections.Counter(pool[i]["source"] for i in selected)
    qtype_dist = collections.Counter(pool[i]["qtype"] for i in selected)
    strata = {
        "scheme": "hybrid: exact n_per_source, floor per (source,frac) cell, remainder proportional",
        "seed": args.seed,
        "n_per_source": args.n_per_source,
        "floor": args.floor,
        "n_total": len(selected),
        "source_universe_size": {s: sum(d.values()) for s, d in by_source.items()},
        "realized_per_cell": realized,
        "frac_distribution": {str(k): v for k, v in sorted(frac_dist.items())},
        "source_distribution": dict(src_dist),
        "qtype_distribution": dict(qtype_dist),
    }
    with open(out_dir / "holdout_strata.json", "w") as f:
        json.dump(strata, f, indent=2)

    print(f"Held-out slice: {len(selected)} ids -> {out_dir}")
    print(f"  by source: {dict(src_dist)}")
    print(f"  by frac:   {dict(sorted(frac_dist.items()))}")
    print(f"  wrote holdout_ids.txt, holdout.jsonl, holdout_strata.json")


if __name__ == "__main__":
    main()
