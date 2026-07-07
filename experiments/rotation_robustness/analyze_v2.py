"""v2 rotation-robustness analysis — shared 150-item pool (count / identity / ocr),
per-model retention computed on each model's OWN correct-at-0 subset, with bootstrap CIs.

Each runs/v2_<model>/predictions.jsonl has one row per (item, angle, option_shift). Aggregate
per (item, angle) by averaging over option shifts (option-bias-corrected). A model's "known" set
in a category = items it answers correctly at 0 deg across ALL option shifts (cell==1.0). Retention
per item = mean accuracy over the 8 angles (acc@0=1 for known items). Report mean retention per
(model, category) with a 95% bootstrap CI over known items, plus per-angle curves and drop@180.

Usage: python experiments/rotation_robustness/analyze_v2.py --figures
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.score_eval import is_correct

EXP = Path(__file__).resolve().parent
RUNS = EXP / "runs"
ANALYSIS = EXP / "analysis"
FIG_DIR = PROJECT_ROOT / "report" / "figures"
ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
CATS = ["count", "identity", "ocr"]
DISPLAY = {
    "v2_teacher": ("Qwen3-VL-235B", "#1b6ca8"),
    "v2_qwen25vl7b": ("Qwen2.5-VL-7B", "#2ca089"),
    "v2_student_base": ("Apertus-8B base", "#c0392b"),
}
random.seed(0)


def _mean(v):
    return sum(v) / len(v) if v else 0.0


def load():
    models = {}
    for pred in sorted(RUNS.glob("v2_*/predictions.jsonl")):
        recs = [json.loads(l) for l in open(pred) if l.strip()]
        for r in recs:
            r["_c"] = bool(is_correct(r, "mcq_letter"))
        models[pred.parent.name] = recs
    return models


def cells(recs):
    """(category, item, angle) -> mean correctness over option shifts."""
    acc = defaultdict(list)
    for r in recs:
        g = r["groups"]
        if g.get("angle") in ANGLES:
            acc[(g.get("category"), g["base_item"], g["angle"])].append(r["_c"])
    return {k: _mean(v) for k, v in acc.items()}


def boot_ci(per_item_ret, B=2000):
    if len(per_item_ret) < 2:
        return (per_item_ret[0] if per_item_ret else None, per_item_ret[0] if per_item_ret else None)
    n = len(per_item_ret)
    means = []
    for _ in range(B):
        s = [per_item_ret[int(random.random() * n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    return (round(means[int(0.025 * B)], 3), round(means[int(0.975 * B)], 3))


def analyze(models):
    out = {}
    for name, recs in models.items():
        cell = cells(recs)
        items_by_cat = defaultdict(set)
        for (cat, it, a) in cell:
            items_by_cat[cat].add(it)
        out[name] = {}
        for cat in CATS:
            known = [it for it in items_by_cat.get(cat, ()) if cell.get((cat, it, 0), 0) == 1.0]
            per_item_ret = [_mean([cell[(cat, it, a)] for a in ANGLES]) for it in known]
            curve = {a: round(_mean([cell[(cat, it, a)] for it in known]), 4) for a in ANGLES} if known else {}
            ret = round(_mean(per_item_ret), 4) if known else None
            out[name][cat] = {
                "n_pool": len(items_by_cat.get(cat, ())), "n_known_at_0": len(known),
                "retention": ret, "retention_ci95": boot_ci(per_item_ret) if known else None,
                "acc_by_angle": curve, "drop_at_180": round(1.0 - curve[180], 4) if known else None,
            }
    return out


def make_fig(models, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = [n for n in DISPLAY if n in models] + [n for n in models if n not in DISPLAY]
    # 2x2 layout (retention + 3 angle-curve panels) so each panel is large enough to read
    fig = plt.figure(figsize=(10, 7.5))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.16)
    axbar = fig.add_subplot(gs[0, 0])
    curve_cells = [gs[0, 1], gs[1, 0], gs[1, 1]]

    # Panel A: retention by category, grouped bars per model, CI error bars
    x = np.arange(len(CATS)); w = 0.8 / max(1, len(names))
    for j, name in enumerate(names):
        disp, color = DISPLAY.get(name, (name, None))
        ys, los, his = [], [], []
        for cat in CATS:
            c = res[name][cat]; r = c["retention"]
            ys.append(r if r is not None else 0)
            ci = c["retention_ci95"] or (r, r)
            los.append((r - ci[0]) if r is not None else 0); his.append((ci[1] - r) if r is not None else 0)
        bars = axbar.bar(x + j * w, ys, w, label=disp, color=color, yerr=[los, his], capsize=3)
        for cat, b in zip(CATS, bars):
            nk = res[name][cat]["n_known_at_0"]
            axbar.text(b.get_x() + b.get_width() / 2, 0.02, f"n={nk}", ha="center", va="bottom",
                       fontsize=9, rotation=90, color="white")
    axbar.set_xticks(x + w * (len(names) - 1) / 2); axbar.set_xticklabels(CATS, fontsize=11)
    axbar.tick_params(axis="y", labelsize=11)
    axbar.set_ylabel("retention (acc over angles / acc@0)", fontsize=12); axbar.set_ylim(0, 1.05)
    axbar.set_title("Retention by task", fontsize=14, fontweight="bold"); axbar.legend(fontsize=10)
    axbar.grid(axis="y", alpha=0.25)

    # Panels B-D: per-category per-angle curves
    for k, cat in enumerate(CATS):
        ax = fig.add_subplot(curve_cells[k])
        for name in names:
            c = res[name][cat]
            if not c["acc_by_angle"]:
                continue
            disp, color = DISPLAY.get(name, (name, None))
            ys = [c["acc_by_angle"][a] for a in ANGLES]
            ax.plot(ANGLES, ys, marker="o", color=color, lw=2, label=f'{disp} (n={c["n_known_at_0"]})')
        ax.set_xticks(ANGLES); ax.set_ylim(-0.02, 1.02); ax.set_xlabel("angle (deg)", fontsize=12)
        ax.tick_params(labelsize=10.5)
        ax.set_title(cat, fontsize=14, fontweight="bold"); ax.grid(alpha=0.25); ax.legend(fontsize=9.5)
        ax.set_ylabel("accuracy on known items", fontsize=12)
    fig.suptitle("Rotation robustness by task (base models)", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_rotation_robustness_v2.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_DIR/'fig_rotation_robustness_v2.pdf'} (+ .png)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args()
    models = load()
    if not models:
        raise SystemExit(f"no v2_* runs under {RUNS}")
    res = analyze(models)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    (ANALYSIS / "v2_metrics.json").write_text(json.dumps(res, indent=2))
    print(f"{'model':18} {'cat':9} {'n_pool':>6} {'n_known':>7} {'retention':>10} {'ci95':>16} {'drop@180':>9}")
    for name in ([n for n in DISPLAY if n in models] + [n for n in models if n not in DISPLAY]):
        for cat in CATS:
            c = res[name][cat]
            print(f"{name:18} {cat:9} {c['n_pool']:>6} {c['n_known_at_0']:>7} "
                  f"{str(c['retention']):>10} {str(c['retention_ci95']):>16} {str(c['drop_at_180']):>9}")
    print(f"wrote {ANALYSIS/'v2_metrics.json'}")
    if args.figures:
        make_fig(models, res)


if __name__ == "__main__":
    main()
