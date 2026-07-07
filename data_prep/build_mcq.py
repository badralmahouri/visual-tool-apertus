"""Layer 3: normalize SAT + GQA raw.jsonl into a unified MCQ schema.

SAT is already MCQ (answers + correct_answer) -> trivial normalize.
GQA is free-form; convert by structural type:
  - verify / logical / compare  -> 2-option yes/no.
  - choose                      -> 2-option from the `choose <attr>` semantic op
                                   argument "OPT1|OPT2" (reliable; the question
                                   text places the two choices unpredictably).
  - query (open)                -> K=3 distractors sampled from the same
                                   groups.global answer-vocabulary (built over the
                                   FULL GQA instructions for coverage).

Unified MCQ record:
  {id, source, image_path(abs), question, options[list], answer_idx, answer_letter,
   qtype(routing), meta}

Run on the login node (needs the GQA instructions cache for the vocab):
    python data_prep/build_mcq.py --k 3
"""

import argparse
import collections
import json
import random
import re
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ARTICLES = {"the", "a", "an"}
_ID_SUFFIX = re.compile(r"\s*\(\d+\)\s*$")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower().strip(".?!,")).strip()


def derive_sat_qtype(q: str) -> str:
    ql = q.lower()
    if "how many" in ql or "number of" in ql:
        return "count"
    spatial = ["left", "right", "above", "below", "behind", "in front", "closer",
               "farther", "nearest", "which side", "facing", "top", "bottom"]
    if any(k in ql for k in spatial):
        return "spatial"
    return "other"


def sat_to_mcq(row, src_dir: Path, rng):
    opts = list(row["answers"])
    ca = row["correct_answer"]
    if ca not in opts:
        return None, "correct_not_in_answers"
    return _mk(row["id"], "sat", src_dir / row["image_path"], row["question"],
               opts, opts.index(ca), derive_sat_qtype(row["question"]), {}, rng), None


def parse_choose_options(semantic):
    for op in semantic or []:
        if (op.get("operation") or "").startswith("choose"):
            arg = op.get("argument") or ""
            if "|" not in arg:
                return None
            left, right = arg.split("|", 1)
            o1 = _ID_SUFFIX.sub("", left.split(",")[-1]).strip()    # drop "subject," prefix
            o2 = _ID_SUFFIX.sub("", right.split(",")[0]).strip()    # drop ",s (objid)" suffix
            if not o1 or not o2 or o1.lower() == o2.lower():
                return None
            return o1, o2
    return None


def _choose_match(o1, o2, answer):
    a = norm(answer)
    def m(o):
        no = norm(o)
        return a == no or a in no.split()
    if m(o1) and not m(o2):
        return 0
    if m(o2) and not m(o1):
        return 1
    return None


def gqa_to_mcq(row, vocab, rng, k, src_dir: Path):
    s = (row.get("types") or {}).get("structural")
    qtype = f"{s}/{(row.get('types') or {}).get('semantic')}"
    meta = {"groups": row.get("groups"), "types": row.get("types")}

    if s in ("verify", "logical", "compare"):
        a = norm(row["answer"])
        if a not in ("yes", "no"):
            return None, "binary_answer_not_yesno"
        return _mk(row["id"], "gqa", src_dir / row["image_path"], row["question"],
                   ["yes", "no"], 0 if a == "yes" else 1, qtype, meta, rng), None

    if s == "choose":
        ch = parse_choose_options(row.get("semantic"))
        if ch is None:
            return None, "choose_no_semantic"
        o1, o2 = ch
        idx = _choose_match(o1, o2, row["answer"])
        if idx is None:
            return None, "choose_answer_unmatched"
        return _mk(row["id"], "gqa", src_dir / row["image_path"], row["question"],
                   [o1, o2], idx, qtype, meta, rng), None

    if s == "query":
        g = (row.get("groups") or {}).get("global")
        if not g:
            return None, "query_null_global"
        pool = vocab.get(g)
        if not pool:
            return None, "query_global_no_vocab"
        na = norm(row["answer"])
        cands = [x for x in pool if norm(x) != na]
        if len(cands) < k:
            return None, "query_insufficient_distractors"
        opts = [row["answer"]] + rng.sample(cands, k)  # _mk shuffles
        return _mk(row["id"], "gqa", src_dir / row["image_path"], row["question"],
                   opts, 0, qtype, meta, rng), None

    return None, f"unknown_structural:{s}"


def _mk(id_, source, image_path: Path, question, options, answer_idx, qtype, meta, rng):
    # Shuffle option order centrally so the correct answer is not in a fixed slot.
    # SAT stores correct-first (always A) and GQA choose/query list the true value
    # first; without this the stored data has a strong "pick A" positional leak that
    # would reach the cold-start teacher / RL student (Layers 5-6), which consume
    # this stored order. The difficulty filter (Layer 4) rotates options on top.
    ans = options[answer_idx]
    opts = list(options)
    rng.shuffle(opts)
    ai = opts.index(ans)
    return {
        "id": id_,
        "source": source,
        "image_path": str(image_path.resolve()),
        "question": question,
        "options": opts,
        "answer_idx": ai,
        "answer_letter": chr(65 + ai),
        "qtype": qtype,
        "meta": meta,
    }


def build_gqa_global_vocab():
    from datasets import load_dataset
    print("Building GQA query distractor vocab from full instructions ...")
    instr = load_dataset("lmms-lab/GQA", "train_balanced_instructions", split="train").flatten()
    vocab = collections.defaultdict(set)
    for s, g, a in zip(instr["types.structural"], instr["groups.global"], instr["answer"]):
        if s == "query" and g is not None:
            vocab[g].add(a)
    return {g: sorted(v) for g, v in vocab.items()}


def _read_jsonl(p: Path):
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(description="Build unified MCQ from SAT + GQA raw")
    ap.add_argument("--sat-dir", default=str(SCRIPT_DIR / "sat"))
    ap.add_argument("--gqa-dir", default=str(SCRIPT_DIR / "gqa"))
    ap.add_argument("--out-dir", default=str(SCRIPT_DIR / "mcq"))
    ap.add_argument("--k", type=int, default=3, help="distractors per open GQA question")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # SAT
    sat_dir = Path(args.sat_dir)
    sat_out, sat_drop, optlen, qtypes = [], collections.Counter(), collections.Counter(), collections.Counter()
    for row in _read_jsonl(sat_dir / "raw.jsonl"):
        mcq, reason = sat_to_mcq(row, sat_dir, rng)
        if mcq is None:
            sat_drop[reason] += 1
            continue
        sat_out.append(mcq); optlen[len(mcq["options"])] += 1; qtypes[mcq["qtype"]] += 1
    with open(out / "sat_mcq.jsonl", "w") as f:
        for m in sat_out:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"\nSAT: in={len(sat_out)+sum(sat_drop.values())} -> mcq={len(sat_out)} dropped={dict(sat_drop)}")
    print(f"  option-count: {dict(sorted(optlen.items()))}  qtype: {dict(qtypes)}")

    # GQA
    vocab = build_gqa_global_vocab()
    gqa_dir = Path(args.gqa_dir)
    gqa_out, gqa_drop, gqa_optlen, struct_in, struct_out = [], collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for row in _read_jsonl(gqa_dir / "raw.jsonl"):
        s = (row.get("types") or {}).get("structural")
        struct_in[s] += 1
        mcq, reason = gqa_to_mcq(row, vocab, rng, args.k, gqa_dir)
        if mcq is None:
            gqa_drop[reason] += 1
            continue
        gqa_out.append(mcq); gqa_optlen[len(mcq["options"])] += 1; struct_out[s] += 1
    with open(out / "gqa_mcq.jsonl", "w") as f:
        for m in gqa_out:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"\nGQA: in={sum(struct_in.values())} -> mcq={len(gqa_out)} dropped={dict(gqa_drop)}")
    print(f"  structural in : {dict(struct_in)}")
    print(f"  structural out: {dict(struct_out)}")
    print(f"  option-count: {dict(sorted(gqa_optlen.items()))}")

    # Answer-position diagnostic: confirm no positional leak after central shuffle.
    def pos_hist(rows, pred=lambda m: True):
        c = collections.Counter(m["answer_letter"] for m in rows if pred(m))
        tot = sum(c.values()) or 1
        return {k: f"{v} ({100*v/tot:.0f}%)" for k, v in sorted(c.items())}
    print("\n=== answer-position distribution (post-shuffle) ===")
    print("  SAT all      :", pos_hist(sat_out))
    print("  GQA choose   :", pos_hist(gqa_out, lambda m: m["qtype"].startswith("choose")))
    print("  GQA query    :", pos_hist(gqa_out, lambda m: m["qtype"].startswith("query")))
    print("  GQA yes/no   :", pos_hist(gqa_out, lambda m: m["qtype"].split("/")[0] in ("verify", "logical", "compare")))

    print("\n=== sample MCQs ===")
    for m in (sat_out[:2] + gqa_out[:6]):
        print(f"  [{m['source']}/{m['qtype']}] {m['question'][:70]}")
        print(f"     options={m['options']}  answer={m['answer_letter']}:{m['options'][m['answer_idx']]}")
    print(f"\nWrote {out/'sat_mcq.jsonl'} ({len(sat_out)}) and {out/'gqa_mcq.jsonl'} ({len(gqa_out)})")


if __name__ == "__main__":
    main()
