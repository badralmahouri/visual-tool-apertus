"""RL training-dynamics: per-step GRPO group reward-variance trajectory.

For each RL run, groups the per-step rollout dumps (slurm/rl_rollouts/<exp>/<step>.jsonl)
by prompt and measures the fraction of GRPO groups whose n rollouts got IDENTICAL reward
(zero within-group variance -> zero advantage -> no gradient). A run that mode-collapses to
a single answer shows the flat fraction rising toward 1.0 with a large all-negative (stuck)
share. Evidence for the "cold-start stabilizes RL" finding: cold-start-initialized runs
(full, cold-start ablations) stay healthy; from-base runs (vanilla, r1zero) collapse.

  python3 evaluation/rl_flat_group_trajectory.py                 # all runs under rl_rollouts/
  python3 evaluation/rl_flat_group_trajectory.py --exps apertus8b_grpo_full_v1 ...

Writes results/rl_dynamics/flat_group_trajectory.json (full per-step data, retunable).
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLLOUTS = ROOT / "slurm" / "rl_rollouts"


def step_stats(path: Path):
    groups = {}
    for line in open(path):
        r = json.loads(line)
        k = hashlib.md5(r["input"].encode()).hexdigest()
        groups.setdefault(k, []).append(float(r["score"]))
    n = len(groups)
    flat = [v for v in groups.values() if len(set(v)) == 1]
    allneg = [v for v in flat if v[0] < 0]
    allpos = [v for v in flat if v[0] > 0]
    sizes = [len(v) for v in groups.values()]
    return {
        "n_groups": n,
        "mean_group_size": round(sum(sizes) / n, 2) if n else None,
        "flat_frac": round(len(flat) / n, 4) if n else None,       # no gradient
        "allneg_frac": round(len(allneg) / n, 4) if n else None,   # stuck-wrong (collapse marker)
        "allpos_frac": round(len(allpos) / n, 4) if n else None,   # mastered (healthy)
        "varied_frac": round((n - len(flat)) / n, 4) if n else None,  # has gradient
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="*", default=None)
    args = ap.parse_args()
    exps = args.exps or sorted(d.name for d in ROLLOUTS.iterdir() if d.is_dir())
    out = {}
    for exp in exps:
        d = ROLLOUTS / exp
        steps = sorted(int(p.stem) for p in d.glob("*.jsonl") if p.stem.isdigit())
        if not steps:
            print(f"  {exp}: no step dumps")
            continue
        out[exp] = {str(s): step_stats(d / f"{s}.jsonl") for s in steps}
        show = [s for s in (1, 50, 100, 150, 200) if str(s) in out[exp]]
        print(f"=== {exp} ({len(steps)} steps) — flat_frac / allneg / varied ===")
        for s in show:
            r = out[exp][str(s)]
            print(f"  step_{s:<3d} flat={r['flat_frac']:.3f}  stuck-neg={r['allneg_frac']:.3f}  "
                  f"varied={r['varied_frac']:.3f}")
    outdir = ROOT / "results" / "rl_dynamics"
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outdir / "flat_group_trajectory.json", "w"), indent=1)
    print(f"\n-> {outdir / 'flat_group_trajectory.json'}")


if __name__ == "__main__":
    main()
