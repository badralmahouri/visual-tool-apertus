"""Pretty-print the full text trajectory for one cold-start sample.

Usage:
  python data_prep/show_trajectory.py gqa_11650117
  python data_prep/show_trajectory.py gqa_11650117 --out data_prep/coldstart_pilot --raw
  python data_prep/show_trajectory.py --list            # list available ids
"""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id", nargs="?", help="sample id, e.g. gqa_11650117")
    ap.add_argument("--out", default="data_prep/coldstart_pilot")
    ap.add_argument("--source", default="attempts.jsonl")
    ap.add_argument("--raw", action="store_true", help="also print the model's literal output per turn")
    ap.add_argument("--list", action="store_true", help="just list ids + correctness")
    args = ap.parse_args()

    path = PROJECT_ROOT / args.out / args.source
    rows = [json.loads(l) for l in open(path)]
    if args.list:
        for r in rows:
            print(f"  {r['id']:18s} {r['variant']:7s} gold={r['answer_letter']} pred={r.get('final_letter')} "
                  f"correct={r.get('correct')} tools={r.get('tools_invoked')}")
        return
    rec = next((r for r in rows if r["id"] == args.id), None)
    if rec is None:
        print(f"id {args.id!r} not found in {path}; try --list")
        return

    L = [chr(ord("A") + i) for i in range(len(rec["options"]))]
    print("=" * 90)
    print(f"{rec['id']}  |  {rec['source']}/{rec.get('qtype')}  |  {rec['variant']}/{rec.get('nudge')}  |  "
          f"gold={rec['answer_letter']} pred={rec.get('final_letter')} correct={rec.get('correct')}")
    print(f"displayed {rec.get('displayed_size')}  (original {rec.get('original_size')})")
    if rec.get("fail_reason"):
        print(f"fail_reason: {rec['fail_reason']}")
    print("-" * 90)
    print(f"Q: {rec['question']}")
    for l, o in zip(L, rec["options"]):
        print(f"   {l}. {o}")
    print(f"USER shows the downscaled main image ({rec.get('main_image')})")
    print("-" * 90)
    for i, t in enumerate(rec.get("turns", [])):
        act = t.get("action")
        print(f"TURN {i}  [{act}{('/' + t['tool']) if t.get('tool') else ''}]")
        if t.get("thoughts"):
            print(f"   reason: {t['thoughts']}")
        if act in ("tool", "tool_rejected", "tool_error"):
            print(f"   tool: {t.get('tool')}  args: {json.dumps(t.get('args'))}")
            if t.get("meta"):
                print(f"   exec: {json.dumps(t.get('meta'))}")
            if t.get("error"):
                print(f"   ERROR: {t['error']}")
            if t.get("produced_image"):
                print(f"   -> returned image: {t['produced_image']}  (fed back to the teacher)")
        if act == "answer":
            ans = (t.get("args") or {}).get("answers") if t.get("tool") == "display_answers" else t.get("letter")
            print(f"   FINAL: display_answers({ans})  -> letter {t.get('letter')}")
        if args.raw and t.get("raw"):
            print(f"   raw: {t['raw']!r}")
    print("=" * 90)


if __name__ == "__main__":
    main()
