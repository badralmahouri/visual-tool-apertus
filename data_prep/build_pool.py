"""Build the final training pool from the difficulty-filter scored.jsonl.

Keep rule: keep all passband (0<frac<1) + ALL frac=0; drop frac=1.0 (base solves
those position-invariantly -> no RL headroom).

Lean by design: items already carry `qtype` (routing signal for cold-start) and
`filter.frac` (cold-start eligibility = frac>0). No extra flags added.

Cold-start draws ~2.5k candidates from the frac>0 (passband) items, keeps correct
ones, selects 1.5k @ 70/30 tool/direct + ~50/50 SAT/GQA. RL = pool minus the ids
actually used for cold-start (so RL keeps all 2,444 frac=0).
"""

import collections
import json
from pathlib import Path

SCORED = Path("data_prep/filtered_scored/scored.jsonl")
OUT = Path("data_prep/pool")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    rows = [json.loads(l) for l in open(SCORED) if l.strip()]
    pool = [r for r in rows if r["filter"]["frac"] < 1.0]

    with open(OUT / "full_pool.jsonl", "w") as f:
        for r in pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def src(rs):
        return dict(collections.Counter(r["source"] for r in rs).most_common())

    frac = {str(k): v for k, v in sorted(collections.Counter(round(r["filter"]["frac"], 3) for r in pool).items())}
    elig = [r for r in pool if r["filter"]["frac"] > 0]
    f0 = [r for r in pool if r["filter"]["frac"] == 0]
    stats = {
        "pool_total": len(pool), "source": src(pool), "frac_distribution": frac,
        "cold_start_eligible_frac_gt_0": len(elig), "eligible_source": src(elig),
        "frac0_rl_only": len(f0), "frac0_source": src(f0),
    }
    json.dump(stats, open(OUT / "pool_stats.json", "w"), indent=2)
    print(f"pool {len(pool)}  source={src(pool)}")
    print(f"eligible (frac>0) {len(elig)}  source={src(elig)}")
    print(f"frac=0 (RL-only) {len(f0)}  source={src(f0)}")
    print(f"frac dist: {frac}")
    print(f"wrote {OUT/'full_pool.jsonl'} + pool_stats.json")


if __name__ == "__main__":
    main()
