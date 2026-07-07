"""Select the final ~1,500 cold-start trajectories from the over-generated correct pool.

Reads the full pool (for frac/source + the RL split) and the generated attempts (sweep +
reused pilot), keeps correct & eligible (frac>0) trajectories, and SELECTS per spec:
  - 70/30 tool-using / direct  (default 1,050 tool / 450 direct)
  - ~50/50 SAT/GQA (natural fit: 750 SAT-tool + 300 GQA-tool + 450 GQA-direct; all direct are GQA)
  - per-tool floors within tool-using: ZoomIn & LineDrawing >=100 each; Rotate best-effort >=50
SELECTION = SELECTION, never deletion: every correct trajectory stays on disk; this only
records which ids are chosen.

Outputs (to --out-dir):
  coldstart_ids.txt        the selected cold-start question ids (one per line)
  rl_ids.txt               full_pool ids MINUS cold-start (keeps all frac=0 + unused passband)
  coldstart_selection.json the manifest (counts, rationale, shortfalls)
  coldstart_report.json    frac-distribution + SAT/GQA + tool-usage of the final set (for the writeup)

Re-dial any time (no GPU, no teacher):
  python data_prep/select_coldstart.py
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZOOM, LINE, ROT = "image_zoom_in_tool", "line_drawing_tool", "rotate_flip_tool"


def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def select_tool_with_floors(sat_pool, gqa_pool, n_sat, n_gqa, floors, rng):
    """Pick n_sat SAT + n_gqa GQA tool-using trajectories, enforcing per-tool floors across the union."""
    pools = {"sat": list(sat_pool), "gqa": list(gqa_pool)}
    for p in pools.values():
        rng.shuffle(p)
    target = {"sat": n_sat, "gqa": n_gqa}
    chosen, src_count = {}, {"sat": 0, "gqa": 0}
    # floor pass: ensure each tool's floor, drawing from sources with remaining quota
    for tool, fl in floors.items():
        have = sum(tool in r.get("tools_invoked", []) for r in chosen.values())
        for s in ("sat", "gqa"):
            for r in pools[s]:
                if have >= fl:
                    break
                if r["id"] in chosen or src_count[s] >= target[s]:
                    continue
                if tool in r.get("tools_invoked", []):
                    chosen[r["id"]] = r
                    src_count[s] += 1
                    have += 1
    # fill pass: fill remaining source quotas
    for s in ("sat", "gqa"):
        for r in pools[s]:
            if src_count[s] >= target[s]:
                break
            if r["id"] not in chosen:
                chosen[r["id"]] = r
                src_count[s] += 1
    return list(chosen.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data_prep/pool/full_pool.jsonl")
    ap.add_argument("--attempts", default="data_prep/coldstart_sweep/attempts.jsonl,data_prep/coldstart_pilot/attempts.jsonl")
    ap.add_argument("--out-dir", default="data_prep/coldstart")
    ap.add_argument("--n-sat-tool", type=int, default=750)
    ap.add_argument("--n-gqa-tool", type=int, default=300)
    ap.add_argument("--n-gqa-direct", type=int, default=450)
    ap.add_argument("--floor-zoom", type=int, default=100)
    ap.add_argument("--floor-line", type=int, default=100)
    ap.add_argument("--floor-rotate", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pool = load_jsonl(PROJECT_ROOT / args.pool)
    pool_ids = [r["id"] for r in pool]
    frac = {r["id"]: (r.get("filter", {}).get("frac") or 0) for r in pool}
    elig = {i for i in pool_ids if frac[i] > 0}

    # merge attempts by id (prefer a correct record)
    by_id = {}
    for path in args.attempts.split(","):
        for r in load_jsonl(PROJECT_ROOT / path.strip()):
            cur = by_id.get(r["id"])
            if cur is None or (r.get("correct") and not cur.get("correct")):
                by_id[r["id"]] = r
    correct = [r for r in by_id.values() if r.get("correct") and r["id"] in elig]

    sat_tool = [r for r in correct if r["source"] == "sat" and r.get("tools_invoked")]
    gqa_tool = [r for r in correct if r["source"] == "gqa" and r.get("tools_invoked")]
    gqa_direct = [r for r in correct if r["source"] == "gqa" and not r.get("tools_invoked")]
    avail = {"sat_tool": len(sat_tool), "gqa_tool": len(gqa_tool), "gqa_direct": len(gqa_direct),
             "correct_total": len(correct)}

    floors = {ZOOM: args.floor_zoom, LINE: args.floor_line, ROT: args.floor_rotate}
    tool_sel = select_tool_with_floors(sat_tool, gqa_tool, args.n_sat_tool, args.n_gqa_tool, floors, rng)
    direct_sel = list(gqa_direct)
    rng.shuffle(direct_sel)
    direct_sel = direct_sel[: args.n_gqa_direct]
    selected = tool_sel + direct_sel
    sel_ids = [r["id"] for r in selected]
    sel_set = set(sel_ids)

    # ---- report ----
    def tool_counts(recs):
        c = Counter()
        for r in recs:
            for t in r.get("tools_invoked", []):
                c[t] += 1
        return dict(c)

    shortfalls = {}
    n_sat_sel = len([r for r in tool_sel if r["source"] == "sat"])
    n_gqa_sel = len([r for r in tool_sel if r["source"] == "gqa"])
    for label, got, want in [("sat_tool", n_sat_sel, args.n_sat_tool),
                             ("gqa_tool", n_gqa_sel, args.n_gqa_tool),
                             ("gqa_direct", len(direct_sel), args.n_gqa_direct)]:
        if got < want:
            shortfalls[label] = {"got": got, "want": want}
    floor_counts = tool_counts(tool_sel)
    for tool, fl in floors.items():
        if floor_counts.get(tool, 0) < fl:
            shortfalls.setdefault("floors", {})[tool] = {"got": floor_counts.get(tool, 0), "want": fl}

    rl_ids = [i for i in pool_ids if i not in sel_set]
    report = {
        "n_coldstart": len(selected), "n_rl": len(rl_ids),
        "tool_using": len(tool_sel), "direct": len(direct_sel),
        "tool_direct_ratio": f"{len(tool_sel)}/{len(direct_sel)}",
        "by_source": dict(Counter(r["source"] for r in selected)),
        "tool_usage_in_tool_using": floor_counts,
        "coldstart_frac_distribution": dict(sorted(Counter(frac[i] for i in sel_ids).items())),
        "rl_frac_distribution": dict(sorted(Counter(frac[i] for i in rl_ids).items())),
        "availability_correct_eligible": avail,
        "shortfalls": shortfalls or "none",
    }

    out = PROJECT_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "coldstart_ids.txt").write_text("\n".join(sel_ids) + "\n")
    (out / "rl_ids.txt").write_text("\n".join(rl_ids) + "\n")
    (out / "coldstart_selection.json").write_text(json.dumps(
        {"n_coldstart": len(sel_ids), "n_rl": len(rl_ids), "targets": vars(args),
         "coldstart_ids": sel_ids}, indent=2))
    (out / "coldstart_report.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print(f"\ncold-start: {len(sel_ids)} ids -> {out/'coldstart_ids.txt'}")
    print(f"RL = full_pool - cold-start: {len(rl_ids)} ids -> {out/'rl_ids.txt'}")
    if shortfalls:
        print(f"\nSHORTFALLS (need top-up): {json.dumps(shortfalls)}")


if __name__ == "__main__":
    main()
