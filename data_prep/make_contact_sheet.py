"""Build an inspectable contact sheet from teacher-generated trajectories.

Re-derivable (pure PIL, no GPU/torch/server): reads <out>/attempts.jsonl and the
saved per-turn images, draws each tool call's arguments OVERLAID on the downscaled
main image (zoom bbox rectangle / line points / rotate label), and renders one HTML
row per trajectory so the manipulations can be judged against the reasoning/hint.

This is the manual-inspection surface for the pilot gate. Rebuild any time:
  python data_prep/make_contact_sheet.py --out data_prep/coldstart_pilot
"""

import argparse
import base64
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OVERLAY_COLORS = {"image_zoom_in_tool": "lime", "line_drawing_tool": "cyan", "rotate_flip_tool": "orange"}


def build_overlay(out_dir: Path, rec: dict) -> str | None:
    """Draw all tool-call args onto a copy of the main image; save and return rel path."""
    main_rel = rec.get("main_image")
    if not main_rel:
        return None
    main_path = out_dir / main_rel
    if not main_path.exists():
        return None
    img = Image.open(main_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    i = 0
    for t in rec.get("turns", []):
        if t.get("action") != "tool":
            continue
        tool = t.get("tool")
        color = OVERLAY_COLORS.get(tool, "red")
        meta = t.get("meta", {})
        if tool == "image_zoom_in_tool":
            bb = meta.get("bbox_displayed") or t.get("args", {}).get("bbox_2d")
            if bb and len(bb) == 4:
                draw.rectangle([float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])],
                               outline=color, width=3)
                draw.text((float(bb[0]) + 2, float(bb[1]) + 2), f"zoom{i}", fill=color)
        elif tool == "line_drawing_tool":
            pts = meta.get("points") or t.get("args", {}).get("points")
            if pts and len(pts) >= 2:
                flat = [(float(p[0]), float(p[1])) for p in pts]
                draw.line(flat, fill=color, width=3)
                for p in flat:
                    draw.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], outline=color, width=2)
                draw.text((flat[0][0] + 2, flat[0][1] + 2), f"line{i}", fill=color)
        elif tool == "rotate_flip_tool":
            ops = meta.get("operations") or t.get("args", {})
            draw.text((4, 4 + 14 * i), f"rotate{i}: {ops}", fill=color)
        i += 1
    rel = f"images/{rec['id']}/overlay.png"
    (out_dir / "images" / rec["id"]).mkdir(parents=True, exist_ok=True)
    img.save(out_dir / rel)
    return rel


def img_tag(rel, cap, out_dir, embed, h=300):
    src = html.escape(rel)
    if embed:
        p = out_dir / rel
        if p.exists():
            src = "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
    return (f'<figure><img src="{src}" style="max-height:{h}px;border:1px solid #ccc">'
            f'<figcaption>{html.escape(cap)}</figcaption></figure>')


def render(out_dir: Path, recs: list[dict], embed: bool = False) -> str:
    rows = []
    for rec in recs:
        rid = rec.get("id", "?")
        ok = rec.get("correct")
        badge = "✅" if ok else "❌"
        overlay = build_overlay(out_dir, rec)
        imgs = []
        if overlay:
            imgs.append(img_tag(overlay, "main + tool overlays", out_dir, embed))
        for t in rec.get("turns", []):
            if t.get("action") == "tool" and t.get("produced_image"):
                imgs.append(img_tag(t["produced_image"], f"{t['tool']} result", out_dir, embed))
        turn_html = []
        for j, t in enumerate(rec.get("turns", [])):
            think = html.escape(t.get("thoughts") or "—")
            act = t.get("action")
            if act == "tool":
                detail = f"<b>{t['tool']}</b> args={html.escape(json.dumps(t.get('args')))}"
            elif act == "answer":
                detail = f"<b>answer</b> = {t.get('letter')}"
            else:
                detail = f"<i>{act}</i> {html.escape(str(t.get('reason') or t.get('error') or ''))}"
            hint = "" if t.get("hint_present") else " <span style='color:red'>[NO HINT]</span>"
            turn_html.append(f"<li>turn{j}: <think>{think}</think>{hint}<br>{detail}</li>")
        header = (f"<b>{badge} {html.escape(rid)}</b> · {rec.get('source')}/{rec.get('qtype')} · "
                  f"bucket={rec.get('bucket')} · variant={rec.get('variant')}/{rec.get('nudge')} · "
                  f"gold={rec.get('answer_letter')} pred={rec.get('final_letter')} · "
                  f"tools={rec.get('tools_invoked')}")
        opts = "; ".join(f"{chr(65+i)}. {html.escape(str(o))}" for i, o in enumerate(rec.get("options", [])))
        q = html.escape(rec.get("question", ""))
        fail = rec.get("fail_reason") or rec.get("fatal_error")
        fail_html = f"<div style='color:#a00'>fail: {html.escape(str(fail))}</div>" if fail else ""
        rows.append(
            f"<div class='traj'><div class='hdr'>{header}</div>"
            f"<div class='q'>Q: {q}<br>Opts: {opts}</div>{fail_html}"
            f"<div class='imgs'>{''.join(imgs)}</div>"
            f"<ul class='turns'>{''.join(turn_html)}</ul></div>")
    css = ("body{font-family:sans-serif;margin:16px} .traj{border-bottom:2px solid #444;padding:12px 0}"
           ".imgs{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end} figure{margin:0}"
           "figcaption{font-size:11px;color:#666;text-align:center} .hdr{font-size:14px}"
           ".q{color:#333;margin:4px 0} .turns{font-size:13px} think{color:#06c}")
    return f"<!doctype html><meta charset=utf-8><style>{css}</style><body>{''.join(rows)}</body>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_prep/coldstart_pilot")
    ap.add_argument("--source", default="attempts.jsonl", help="attempts.jsonl (all) or trajectories.jsonl (kept)")
    ap.add_argument("--embed", action="store_true",
                    help="base64-embed all images inline -> one self-contained .html (open/download directly)")
    ap.add_argument("--sample", type=int, default=0,
                    help="render a random N-sample (0 = all); always includes any rotate examples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = PROJECT_ROOT / args.out
    recs = [json.loads(l) for l in open(out_dir / args.source)]
    if args.sample and args.sample < len(recs):
        import random
        rng = random.Random(args.seed)
        rot = [r for r in recs if "rotate_flip_tool" in r.get("tools_invoked", [])]
        rot_ids = {r["id"] for r in rot}
        rest = [r for r in recs if r["id"] not in rot_ids]
        recs = rot + rng.sample(rest, max(0, args.sample - len(rot)))
    # correct first within each variant, for easier eyeballing
    recs.sort(key=lambda r: (r.get("variant") or "", not r.get("correct")))
    html_str = render(out_dir, recs, embed=args.embed)
    dest = out_dir / ("contact_sheet_embedded.html" if args.embed else "contact_sheet.html")
    dest.write_text(html_str)
    mb = len(html_str) / 1e6
    print(f"Wrote {dest} ({len(recs)} trajectories, {mb:.1f} MB)")


if __name__ == "__main__":
    main()
