"""Analyze the rotation-robustness probe: debiased accuracy vs image-rotation angle per model.

Each runs/<model>/predictions.jsonl has one row per (base_item, image_angle, option_shift).
We aggregate per (item, angle) by AVERAGING over the circular option shifts (this is the
option-bias-corrected per-item accuracy), then macro-average over items for the per-angle curve.
Models may use DIFFERENT item sets (e.g. the student's curated set vs the teachers' set); the
per-angle curve and retention are within-model, so they remain comparable as "robustness".

Outputs:
  analysis/rotation_curve_data.json   per-model angle accuracy + acc-by-distance + item set size
  analysis/collapse_metrics.json      retention / first-collapse / clean-vs-diagonal / drop@180
                                      + debiased correct-at-0 fraction per item
  report/figures/fig_rotation_robustness.{pdf,png}   (with --figures)

Usage: python experiments/rotation_robustness/analyze_rotation.py --recompute --figures
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.score_eval import is_correct

EXP_DIR = Path(__file__).resolve().parent
RUNS_DIR = EXP_DIR / "runs"
ANALYSIS_DIR = EXP_DIR / "analysis"
FIG_DIR = PROJECT_ROOT / "report" / "figures"
ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
COLLAPSE_FRAC = 0.5

DISPLAY = {   # dir-name -> (label, color)
    "teacher": ("Qwen3-VL-235B teacher (counting)", "#1b6ca8"),
    "qwen25vl7b": ("Qwen2.5-VL-7B (counting)", "#2ca089"),
    "student_base": ("Apertus-8B base (counting)", "#c0392b"),
    "student_gqa": ("Apertus-8B base (identity)", "#e67e22"),
    "student_coldstart": ("Apertus-8B cold-start", "#e08e0b"),
    "student_rl": ("Apertus-8B RL", "#6a4fb3"),
}


def _mean(v):
    return sum(v) / len(v) if v else 0.0


CURATION_RUNS = {"curate_pool", "curate_gqa"}  # angle-0-only selection passes; not robustness curves


def load_runs():
    models = {}
    for pred in sorted(RUNS_DIR.glob("*/predictions.jsonl")):
        if pred.parent.name in CURATION_RUNS:
            continue
        recs = [json.loads(l) for l in open(pred) if l.strip()]
        angles_present = {r.get("groups", {}).get("angle") for r in recs}
        if angles_present <= {0}:   # skip any angle-0-only run
            continue
        for r in recs:
            r["_correct"] = bool(is_correct(r, "mcq_letter"))
        models[pred.parent.name] = recs
    return models


def cells(recs):
    """(item, angle) -> mean correctness over option shifts."""
    acc = defaultdict(list)
    for r in recs:
        g = r.get("groups", {})
        a = g.get("angle")
        if a in ANGLES:
            acc[(g.get("base_item"), a)].append(r["_correct"])
    return {k: _mean(v) for k, v in acc.items()}, sorted({k[0] for k in acc})


def compute(models):
    curves, precheck, itemsets = {}, {}, {}
    for name, recs in models.items():
        cell, items = cells(recs)
        itemsets[name] = items
        by_angle = {}
        for a in ANGLES:
            per_item = [cell[(it, a)] for it in items if (it, a) in cell]
            by_angle[a] = {"accuracy": round(_mean(per_item), 4), "n_items": len(per_item)}
        curves[name] = by_angle
        precheck[name] = {it: round(cell[(it, 0)], 4) for it in items if (it, 0) in cell}
    return curves, precheck, itemsets


def acc_by_distance(curve):
    groups = {0: [0], 45: [45, 315], 90: [90, 270], 135: [135, 225], 180: [180]}
    return {d: round(_mean([curve[a]["accuracy"] for a in angs]), 4) for d, angs in groups.items()}


def collapse_metrics(curves):
    out = {}
    for name, curve in curves.items():
        acc0 = curve[0]["accuracy"]
        alla = [curve[a]["accuracy"] for a in ANGLES]
        dist = acc_by_distance(curve)
        clean = [curve[a]["accuracy"] for a in (90, 180, 270)]
        diag = [curve[a]["accuracy"] for a in (45, 135, 225, 315)]
        first = next((d for d in (45, 90, 135, 180) if acc0 > 0 and dist[d] < COLLAPSE_FRAC * acc0), None)
        worst = min(ANGLES, key=lambda a: curve[a]["accuracy"])
        out[name] = {
            "acc_at_0": acc0, "mean_acc_all_angles": round(_mean(alla), 4),
            "retention": round(_mean(alla) / acc0, 4) if acc0 > 0 else None,
            "clean_90_180_270_mean": round(_mean(clean), 4),
            "diagonal_45s_mean": round(_mean(diag), 4),
            "drop_at_180": round(acc0 - curve[180]["accuracy"], 4),
            "first_collapse_distance_deg": first,
            "worst_angle_deg": worst, "worst_acc": curve[worst]["accuracy"],
            "acc_by_distance": dist,
        }
    return out


def order(models):
    known = [k for k in DISPLAY if k in models]
    return known + sorted(k for k in models if k not in DISPLAY)


def make_figures(models, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = order(models)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    nopts = [r.get("n_options") or 4 for r in next(iter(models.values()))]
    chance = float(np.mean([1.0 / max(2, k) for k in nopts])) if nopts else 0.25

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    for name in names:
        disp, color = DISPLAY.get(name, (name, None))
        ys = [curves[name][a]["accuracy"] for a in ANGLES]
        axA.plot(ANGLES, ys, marker="o", label=disp, color=color, linewidth=2)
    axA.axhline(chance, ls="--", color="grey", lw=1, label=f"chance ~{chance:.2f}")
    axA.set_xticks(ANGLES); axA.set_xlabel("image rotation angle (degrees)")
    axA.set_ylabel("option-bias-corrected accuracy"); axA.set_ylim(-0.02, 1.02)
    axA.set_title("Rotation robustness (tools off, option-rotated)")
    axA.grid(alpha=0.25); axA.legend(fontsize=8, loc="best")

    rows, ylabels = [], []
    for name in names:
        cell, items = cells(models[name])
        for it in items:
            rows.append([cell.get((it, a), 0.0) for a in ANGLES])
        tag = DISPLAY.get(name, (name,))[0].split(" ")[0]
        ylabels += [f"{tag}:{it.replace('cvbench_','cv').replace('blink_Counting_','bk')}" for it in items]
    if rows:
        axB.imshow(np.array(rows), aspect="auto", cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest")
        axB.set_xticks(range(len(ANGLES))); axB.set_xticklabels(ANGLES, fontsize=7)
        axB.set_yticks(range(len(ylabels))); axB.set_yticklabels(ylabels, fontsize=4)
        axB.set_xlabel("image rotation angle (degrees)")
        axB.set_title("Per-item accuracy (green=correct, avg over option orders)")
        acc = 0
        for name in names:
            acc += len(cells(models[name])[1])
            axB.axhline(acc - 0.5, color="black", lw=1)
    fig.suptitle("Recognition accuracy vs. image rotation — teachers vs. base student (option-bias-corrected)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_rotation_robustness.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figures -> {FIG_DIR / 'fig_rotation_robustness.pdf'} (+ .png)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    models = load_runs()
    if not models:
        raise SystemExit(f"no runs under {RUNS_DIR}/*/predictions.jsonl")
    curves, precheck, itemsets = compute(models)
    metrics = collapse_metrics(curves)

    (ANALYSIS_DIR / "rotation_curve_data.json").write_text(json.dumps(
        {"angles": ANGLES, "models": order(models),
         "item_set_sizes": {k: len(v) for k, v in itemsets.items()}, "curves": curves}, indent=2))
    weak0 = {}
    for name, pc in precheck.items():
        weak0[name] = sorted(it for it, f in pc.items() if f < 1.0)
    (ANALYSIS_DIR / "collapse_metrics.json").write_text(json.dumps(
        {"collapse_threshold_frac": COLLAPSE_FRAC, "metrics": metrics,
         "correct_at_0_frac_by_item": precheck, "items_not_fully_correct_at_0": weak0}, indent=2))

    for name in order(models):
        m = metrics[name]
        print(f"  {name:22s} n={len(itemsets[name]):2d} acc@0={m['acc_at_0']:.3f} retention={m['retention']} "
              f"clean={m['clean_90_180_270_mean']:.3f} diag={m['diagonal_45s_mean']:.3f} "
              f"drop@180={m['drop_at_180']:.3f} first_collapse={m['first_collapse_distance_deg']}")
    print(f"wrote analysis -> {ANALYSIS_DIR}")
    if args.figures:
        make_figures(models, curves)


if __name__ == "__main__":
    main()
