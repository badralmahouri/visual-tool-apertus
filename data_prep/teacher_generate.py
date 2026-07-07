"""Cold-start teacher trajectory generation (Layer 5).

Drives a Qwen3-VL teacher (served by SGLang, OpenAI-compatible /v1/chat/completions)
to solve difficulty-filtered MCQs with multi-turn tool use, UNDER the Apertus
student's limits, and saves correct trajectories as cold-start imitation targets.

Faithfulness (the student's view):
  - the teacher sees the SAME downscaled main image the student will see
    (tt.downscale_main = smart_resize), and emits bbox/point coords in that
    displayed pixel space;
  - tools are executed by data_prep/teacher_tools.py (pixels, no IBQ): ZoomIn
    crops the ORIGINAL full-res; LineDrawing/RotateFlip transform the displayed
    main image (each tool re-reads its fixed base, mirroring the live verl wiring);
  - the produced image is downscaled to the live tool's max_patches and fed back.

Emission = Apertus-shaped free-text (intermediate only): each turn is
  <think>..hint..</think> + ONE <tool_call>{json}</tool_call>  OR  <answer>LETTER</answer>.
The later cold-start SFT parse renders the exact Apertus convention (display_answers,
<|tools_prefix|>, ...). We keep only trajectories whose <answer> letter == gold.

Persistence (per CLAUDE.md — keep everything):
  <out>/trajectories.jsonl  kept (correct) rich trajectories
  <out>/attempts.jsonl      ALL attempts incl. incorrect/malformed (+ reason)
  <out>/images/<id>/...     downscaled main + every produced tool image
  <out>/pilot_stats.json    counts/yields/rates

Usage:
  python data_prep/teacher_generate.py --selftest          # parser self-test, no server
  python data_prep/teacher_generate.py --n 6  --out data_prep/coldstart_smoke   # smoke
  python data_prep/teacher_generate.py --n 100 --out data_prep/coldstart_pilot  # pilot (70/30)
"""

import argparse
import asyncio
import base64
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import data_prep.teacher_tools as tt

# --- question -> favored-tool bucket (route-to-favoring; don't trust the teacher) ---
ZOOM_QTYPES = {"count", "query/attr", "verify/attr", "verify/obj", "logical/obj"}
LINE_QTYPES = {"spatial", "query/rel", "choose/rel", "verify/rel", "compare/attr"}
DIRECT_QTYPES = {"other", "query/global", "verify/global", "choose/global", "query/cat", "choose/cat"}
# Rotate has no naturally-favoring qtype; for the pilot we exercise it on SAT
# visual questions where orientation could plausibly matter (a real "rare tool" finding).
ROTATE_QTYPES = {"spatial", "other", "count"}


def bucket_of(qtype: str) -> str:
    if qtype in ZOOM_QTYPES:
        return "zoom"
    if qtype in LINE_QTYPES:
        return "line"
    if qtype in DIRECT_QTYPES:
        return "direct"
    return "zoom"  # fallback: detail inspection is the safe default


def route(source: str, qtype: str) -> str:
    """Cold-start routing (full_pool): (source, qtype) -> 'zoom' | 'line' | 'direct'.

    SAT: count/other -> zoom, spatial -> line (spec: line/zoom). SAT is never direct.
    GQA: verify/logical/compare -> direct; */global -> direct; */rel -> line; */attr|cat|obj -> zoom.
    'choose/*' (not in the spec) is mapped by analogy to its head's second component.
    """
    qtype = qtype or ""
    if source == "sat":
        return "line" if qtype == "spatial" else "zoom"
    head, _, cat = qtype.partition("/")
    if head in ("verify", "logical", "compare"):
        return "direct"
    if cat == "global":
        return "direct"
    if cat == "rel":
        return "line"
    return "zoom"  # attr / cat / obj


# --- prompts -------------------------------------------------------------
ROTATE_OPS_HINT = ("rotate_90, rotate_180, rotate_270, rotate_45/135/225/315 (and "
                   "rotate_30/60/120/150/210/240/300/330), flip_horizontal, flip_vertical, "
                   "transpose, transverse")

# Verbosity of the per-action `reason` hint. Concise (default) vs ReVPT-style richer CoT (--rich).
REASON_CONCISE = "one short sentence stating why you take this action"
REASON_RICH = ("two to three sentences — first briefly describe what you observe in the relevant "
               "region of the image, then explain why this action (or, for display_answers, this "
               "answer) follows from it")

TOOL_SPEC = (
    "You solve the question by calling tools. Each turn, output EXACTLY one tool call as JSON and "
    "nothing else:\n"
    '<tool_call>{{"name": "<tool>", "arguments": {{<args>}}}}</tool_call>\n'
    "EVERY tool takes a \"reason\" argument: {reason_instr} "
    "(for display_answers, why this is the answer, or why no tool was needed).\n\n"
    "Tools:\n"
    "1. image_zoom_in_tool — args {{\"bbox_2d\": [x1,y1,x2,y2], \"reason\": \"...\"}} — crop and magnify "
    "a region to inspect small or distant detail.\n"
    "2. line_drawing_tool — args {{\"points\": [[x1,y1],[x2,y2],...], \"reason\": \"...\", \"color\": "
    "\"red\", \"width\": 4}} — draw connected segments to mark geometry, align values, or compare positions.\n"
    "3. rotate_flip_tool — args {{\"operation\": \"<op>\", \"reason\": \"...\"}} where <op> is one of: "
    + ROTATE_OPS_HINT + ".\n"
    "4. display_answers — args {{\"answers\": [\"X\"], \"reason\": \"...\"}} — give your FINAL answer as "
    "the single option letter X. Calling this ENDS the task.\n\n"
    "All bbox_2d and points coordinates use a NORMALIZED 0-1000 scale: (0,0)=top-left, "
    "(1000,1000)=bottom-right, regardless of pixel size.\n"
    "Use at most TWO image-tool calls (zoom/line/rotate); then call display_answers. Call "
    "display_answers immediately if no tool is needed."
)

# NOT passed through .format() — braces are literal (real JSON).
FORMAT_SPEC = (
    "Respond with exactly one <tool_call> per turn and nothing else. After each image-tool result, "
    "either call one more image tool or call display_answers to finish."
)

FEWSHOT = (
    "Example:\n"
    "USER: Question: What color is the small sign on the pole?\nOptions:\nA. red\nB. blue\n"
    'ASSISTANT: <tool_call>{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [610, 120, 700, 210], '
    '"reason": "the sign is too small to read at this size"}}</tool_call>\n'
    "USER: Result of image_zoom_in_tool: <the zoomed image>\n"
    'ASSISTANT: <tool_call>{"name": "display_answers", "arguments": {"answers": ["B"], '
    '"reason": "the zoomed sign is clearly blue"}}</tool_call>'
)

# Richer ReVPT-style demonstration: 2-3 sentence reasons (observe -> justify).
FEWSHOT_RICH = (
    "Example:\n"
    "USER: Question: What color is the small sign on the pole?\nOptions:\nA. red\nB. blue\n"
    'ASSISTANT: <tool_call>{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [610, 120, 700, 210], '
    '"reason": "There is a small sign mounted on the pole on the right side of the image, but at this '
    'resolution its text and color are not legible. Zooming into that region should let me read it '
    'clearly before deciding."}}</tool_call>\n'
    "USER: Result of image_zoom_in_tool: <the zoomed image>\n"
    'ASSISTANT: <tool_call>{"name": "display_answers", "arguments": {"answers": ["B"], '
    '"reason": "In the magnified crop the sign has a solid blue background with white lettering, and '
    'there is no red anywhere on it. The sign is therefore blue."}}</tool_call>'
)

PUSH_LINE = ("Prefer to verify your answer with a tool when it could help you see the relevant "
             "detail, geometry, or orientation more clearly.")
NEUTRAL_LINE = ("Answer DIRECTLY, without any tool, unless it is genuinely impossible to determine the "
                "answer from the image as shown. Most questions about the overall scene, object "
                "categories, or yes/no facts can be answered directly — when you can, call "
                "display_answers immediately and do not use a tool.")

NUDGE = {
    "zoom": "Note: the answer may hinge on a small or distant detail — zooming in could help.",
    "line": "Note: the answer may hinge on relative positions or alignment — drawing lines could help.",
    "rotate": "Note: some content may be tilted, sideways, or mirrored — rotating/flipping could help.",
}


def build_system(W: int, H: int, push: bool, rich: bool = False) -> str:
    bias = PUSH_LINE if push else NEUTRAL_LINE
    reason_instr = REASON_RICH if rich else REASON_CONCISE
    fewshot = FEWSHOT_RICH if rich else FEWSHOT
    return (
        "You are an expert assistant solving a multiple-choice question about an image. "
        "You may use visual tools to inspect the image before answering. " + bias + "\n\n"
        + TOOL_SPEC.format(W=W, H=H, reason_instr=reason_instr) + "\n\n" + FORMAT_SPEC + "\n\n" + fewshot
    )


def build_user_text(question: str, options: list[str], nudge_key: str | None) -> str:
    letters = [chr(ord("A") + i) for i in range(len(options))]
    opt_lines = "\n".join(f"{l}. {o}" for l, o in zip(letters, options))
    text = f"Question: {question}\nOptions:\n{opt_lines}"
    if nudge_key:
        text += "\n\n" + NUDGE[nudge_key]
    return text


# --- parsing (emission -> turn) ------------------------------------------
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>\s*([A-Za-z])", re.DOTALL)


def normalize(text: str) -> str:
    """Re-add the closing tag consumed by the stop sequence."""
    if "<answer>" in text and "</answer>" not in text:
        text = text + "</answer>"
    if "<tool_call>" in text and "</tool_call>" not in text:
        text = text + "</tool_call>"
    return text


def _extract_thoughts(text: str, action_start):
    """Thoughts = <think> content if present, else the prose BEFORE the action.

    The teacher reliably reasons in plain prose before its <tool_call>/<answer> even
    when it omits the <think> tags, so the fallback still captures the hint.
    """
    m = THINK_RE.search(text)
    if m:
        return m.group(1).strip() or None
    pre = text[:action_start] if action_start is not None else text
    pre = re.sub(r"</?think>", "", pre).strip()
    return pre or None


def parse_turn(text: str):
    """Return one of:
      ("answer", letter, think) | ("tool", name, args, think) | ("malformed", reason, think)
    """
    ans = ANSWER_RE.search(text)
    call = TOOL_CALL_RE.search(text)
    if ans and (call is None or ans.start() < call.start()):
        return ("answer", ans.group(1).upper(), _extract_thoughts(text, ans.start()))
    if call is not None:
        think = _extract_thoughts(text, call.start())
        try:
            obj = json.loads(call.group(1))
        except Exception as e:
            return ("malformed", f"tool_call JSON error: {e}", think)
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception as e:
                return ("malformed", f"arguments JSON error: {e}", think)
        if not isinstance(args, dict):
            return ("malformed", "arguments not an object", think)
        return ("tool", name, args, think)
    return ("malformed", "no <tool_call> or <answer>", _extract_thoughts(text, None))


def _answer_letter(args):
    """Extract the option letter from a display_answers call's arguments."""
    ans = args.get("answers") if isinstance(args, dict) else None
    s = str(ans[0]) if isinstance(ans, (list, tuple)) and ans else (str(ans) if ans else "")
    m = re.search(r"[A-Za-z]", s)
    return m.group(0).upper() if m else None


# --- tool dispatch (faithful to live wiring) -----------------------------
# Qwen3-VL emits coordinates on a NORMALIZED 0-1000 scale (not pixels), so we map
# them to displayed pixels before running geometry. See:
# https://deepwiki.com/QwenLM/Qwen3-VL/5.2-spatial-understanding-and-2d-grounding
def _norm_bbox_to_px(bbox, W, H):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise tt.ToolError("bbox_2d must be a list of 4 numbers")
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        raise tt.ToolError("bbox_2d entries must be numeric")
    return [x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H]


def _norm_points_to_px(points, W, H):
    if not isinstance(points, (list, tuple)):
        raise tt.ToolError("points must be a list of [x, y] pairs")
    out = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise tt.ToolError("each point must be [x, y]")
        out.append([float(p[0]) / 1000 * W, float(p[1]) / 1000 * H])
    return out


def exec_tool(name, args, original, displayed, displayed_size, max_patches):
    W, H = displayed_size
    if name == "image_zoom_in_tool":
        if "bbox_2d" not in args:
            raise tt.ToolError("missing bbox_2d")
        bbox_px = _norm_bbox_to_px(args["bbox_2d"], W, H)
        return tt.zoom_in(original, bbox_px, displayed_size, max_patches["image_zoom_in_tool"])
    if name == "line_drawing_tool":
        if "points" not in args:
            raise tt.ToolError("missing points")
        pts_px = _norm_points_to_px(args["points"], W, H)
        return tt.draw_lines(displayed, pts_px, args.get("color", "red"),
                             args.get("width", 4), max_patches=max_patches["line_drawing_tool"])
    if name == "rotate_flip_tool":
        ops = args.get("operations") if args.get("operations") is not None else args.get("operation")
        if ops is None:
            raise tt.ToolError("missing operation")
        return tt.rotate_flip(displayed, ops, max_patches=max_patches["rotate_flip_tool"])
    raise tt.ToolError(f"unknown tool '{name}'")


# --- server I/O ----------------------------------------------------------
def image_part(img: Image.Image) -> dict:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


async def chat(client, url, model, messages, temperature, max_tokens, timeout):
    payload = {
        "model": model, "messages": messages, "temperature": temperature,
        "top_p": 0.8, "max_tokens": max_tokens, "stop": ["</tool_call>", "</answer>"],
    }
    r = await client.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    return normalize(msg.get("content") or "")


# --- one trajectory ------------------------------------------------------
async def run_one(client, q, variant, nudge_key, cfg, img_root):
    qid = q["id"]
    img_dir = img_root / qid
    img_dir.mkdir(parents=True, exist_ok=True)

    original = Image.open(q["image_path"]).convert("RGB")
    displayed, dmeta = tt.downscale_main(original, cfg["main_max_patches"])
    W, H = displayed.size
    main_path = img_dir / "main.png"
    displayed.save(main_path)

    system = build_system(W, H, push=(variant == "push"), rich=cfg.get("rich", False))
    user_text = build_user_text(q["question"], q["options"], nudge_key)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "text", "text": user_text}, image_part(displayed)]},
    ]

    turns, n_tool, final_letter, reason = [], 0, None, None
    for step in range(cfg["max_turns"]):
        try:
            text = await chat(client, cfg["url"], cfg["model"], messages,
                              cfg["temperature"], cfg["max_tokens"], cfg["timeout"])
        except Exception as e:
            reason = f"server error: {e}"
            break
        parsed = parse_turn(text)
        kind = parsed[0]
        think = parsed[-1]

        if kind == "malformed":
            turns.append({"action": "malformed", "thoughts": think, "reason": parsed[1],
                          "hint_present": False, "raw": text})
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content":
                             "Reply with exactly ONE <tool_call> JSON (call display_answers to finish)."})
            continue

        if kind == "answer":  # rare <answer>-tag fallback
            final_letter = parsed[1]
            turns.append({"action": "answer", "thoughts": think, "letter": final_letter,
                          "hint_present": bool(think), "raw": text})
            break

        # tool call — the "reason" arg is the inline hint
        name, args = parsed[1], parsed[2]
        hint = args.get("reason") if isinstance(args, dict) else None

        if name == "display_answers":
            final_letter = _answer_letter(args)
            turns.append({"action": "answer", "tool": "display_answers", "args": args,
                          "thoughts": hint, "letter": final_letter,
                          "hint_present": bool(hint), "raw": text})
            if final_letter is None:
                reason = "display_answers without a valid option letter"
            break

        if n_tool >= cfg["max_tool_calls"]:
            turns.append({"action": "tool_rejected", "tool": name, "args": args,
                          "thoughts": hint, "hint_present": bool(hint), "raw": text})
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content":
                             f"You have used your {cfg['max_tool_calls']} image-tool calls. Now call "
                             "display_answers with your answer letter."})
            continue
        try:
            shown, tmeta = exec_tool(name, args, original, displayed, (W, H), cfg["max_patches"])
        except tt.ToolError as e:
            turns.append({"action": "tool_error", "tool": name, "args": args, "error": str(e),
                          "thoughts": hint, "hint_present": bool(hint), "raw": text})
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content":
                             f"Tool error: {e}. Correct the call (0-1000 coords) or call display_answers."})
            continue
        n_tool += 1
        prod_path = img_dir / f"turn{step}_{name}.png"
        shown.save(prod_path)
        turns.append({"action": "tool", "tool": name, "args": args, "meta": tmeta,
                      "produced_image": str(prod_path.relative_to(img_root.parent)),
                      "thoughts": hint, "hint_present": bool(hint), "raw": text})
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": [
            {"type": "text", "text": f"Result of {name}:"}, image_part(shown),
            {"type": "text", "text": "Call one more image tool or call display_answers to finish."}]})

    if final_letter is None and reason is None:
        reason = "no display_answers within turn budget"
    tools_invoked = sorted({t["tool"] for t in turns if t["action"] == "tool"})
    correct = final_letter is not None and final_letter.upper() == q["answer_letter"].upper()
    # hints measured over CORE turns (real tool calls + the answer), not scaffolding nudges
    core = [t for t in turns if t["action"] in ("tool", "answer")]
    hints_ok = bool(core) and all(t.get("hint_present") for t in core)

    return {
        "id": qid, "source": q["source"], "qtype": q.get("qtype"),
        "bucket": q.get("_bucket"), "variant": variant, "nudge": nudge_key,
        "question": q["question"], "options": q["options"], "answer_letter": q["answer_letter"],
        "original_size": dmeta["original_size"], "displayed_size": dmeta["displayed_size"],
        "original_image_path": q["image_path"], "main_image": str(main_path.relative_to(img_root.parent)),
        "turns": turns, "n_tool_calls": n_tool, "tools_invoked": tools_invoked,
        "final_letter": final_letter, "correct": correct, "hints_present": hints_ok,
        "fail_reason": reason,
    }


# --- sampling ------------------------------------------------------------
def sample_pilot(rows, n, seed):
    """70/30: 0.25 push-zoom + 0.25 push-line + 0.20 push-rotate + remainder no-tool(neutral)."""
    rng = random.Random(seed)
    by_bucket = defaultdict(list)
    rotate_pool = []
    for r in rows:
        b = bucket_of(r.get("qtype", ""))
        r["_bucket"] = b
        by_bucket[b].append(r)
        if r["source"] == "sat" and r.get("qtype") in ROTATE_QTYPES:
            rotate_pool.append(r)

    n_zoom = round(0.25 * n)
    n_line = round(0.25 * n)
    n_rot = round(0.20 * n)
    n_neut = n - n_zoom - n_line - n_rot

    def take(pool, k):
        return rng.sample(pool, min(k, len(pool)))

    picks = []
    used = set()

    def add(items, variant, nudge):
        for r in items:
            if r["id"] in used:
                continue
            used.add(r["id"])
            picks.append((r, variant, nudge))

    add(take(by_bucket["zoom"], n_zoom), "push", "zoom")
    add(take(by_bucket["line"], n_line), "push", "line")
    add(take([r for r in rotate_pool if r["id"] not in used], n_rot), "push", "rotate")
    add(take([r for r in by_bucket["direct"] if r["id"] not in used], n_neut), "neutral", None)
    return picks


def sample_sweep(rows, n_sat_tool, n_gqa_tool, n_gqa_direct, seed, done_ids):
    """Routed over-generation for the full cold-start sweep (full_pool, frac>0 only).

    Routes every eligible row by `route()`; tool buckets (zoom/line) -> push variant + that
    tool's nudge; direct bucket (GQA only) -> neutral variant (no nudge). Skips done_ids
    (reuse pilot / resume). Draws separate over-generation targets per category.
    """
    rng = random.Random(seed)
    sat_tool, gqa_tool, gqa_direct = [], [], []
    for r in rows:
        if r["id"] in done_ids:
            continue
        b = route(r["source"], r.get("qtype"))
        r["_bucket"] = b
        if b == "direct":
            gqa_direct.append(r)          # SAT never routes to direct
        elif r["source"] == "sat":
            sat_tool.append(r)
        else:
            gqa_tool.append(r)

    def take(pool, k):
        return rng.sample(pool, min(k, len(pool)))

    picks = []
    for r in take(sat_tool, n_sat_tool):
        picks.append((r, "push", r["_bucket"]))      # nudge = zoom|line
    for r in take(gqa_tool, n_gqa_tool):
        picks.append((r, "push", r["_bucket"]))
    for r in take(gqa_direct, n_gqa_direct):
        picks.append((r, "neutral", None))
    rng.shuffle(picks)
    return picks


# --- main ----------------------------------------------------------------
def load_max_patches(tool_config_path):
    with open(tool_config_path) as f:
        cfg = yaml.safe_load(f)
    mp = {}
    for t in cfg["tools"]:
        name = t["tool_schema"]["function"]["name"]
        if "max_patches" in t.get("config", {}):
            mp[name] = int(t["config"]["max_patches"])
    return mp


async def amain(args):
    import httpx

    rows = [json.loads(l) for l in open(PROJECT_ROOT / args.input)]
    rows = [r for r in rows if (r.get("filter", {}).get("frac") or 0) > 0]  # cold-start eligibility: frac>0

    out = PROJECT_ROOT / args.out
    done_ids = set()
    for path in (args.reuse_from.split(",") if args.reuse_from else []):
        p = PROJECT_ROOT / path.strip()
        if p.exists():
            done_ids |= {json.loads(l)["id"] for l in open(p)}
    prior = []
    if args.resume and (out / "attempts.jsonl").exists():
        prior = [json.loads(l) for l in open(out / "attempts.jsonl")]
        done_ids |= {r["id"] for r in prior}

    if args.sweep:
        picks = sample_sweep(rows, args.n_sat_tool, args.n_gqa_tool, args.n_gqa_direct, args.seed, done_ids)
    else:
        picks = sample_pilot([r for r in rows if r["id"] not in done_ids], args.n, args.seed)
    print(f"Eligible {len(rows)} | skip(done) {len(done_ids)} | sampled {len(picks)} new "
          f"(variants={Counter(v for _, v, _ in picks)}, nudges={Counter(k for _, _, k in picks)})", flush=True)

    img_root = out / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    max_patches = load_max_patches(PROJECT_ROOT / args.tool_config)
    cfg = {
        "url": f"{args.server}/v1/chat/completions", "model": args.model,
        "temperature": args.temperature, "max_tokens": args.max_tokens, "timeout": args.timeout,
        "max_turns": args.max_turns, "max_tool_calls": args.max_tool_calls,
        "main_max_patches": args.main_max_patches, "max_patches": max_patches,
        "rich": args.rich,
    }
    if args.model is None:
        async with httpx.AsyncClient(trust_env=False) as c:
            r = await c.get(f"{args.server}/v1/models", timeout=30)
            cfg["model"] = r.json()["data"][0]["id"]
    print(f"Using served model: {cfg['model']}; tool max_patches={max_patches}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    start = time.time()

    # trust_env=False: ignore the container's SSL_CERT_FILE/proxy env (points at a
    # missing cafile); we only talk to localhost over plain HTTP.
    async with httpx.AsyncClient(trust_env=False) as client:
        async def guarded(q, v, k):
            async with sem:
                try:
                    return await run_one(client, q, v, k, cfg, img_root)
                except Exception as e:
                    return {"id": q["id"], "source": q["source"], "variant": v,
                            "fatal_error": repr(e), "correct": False, "final_letter": None}
        results = await asyncio.gather(*[guarded(q, v, k) for q, v, k in picks])

    # persist ALL attempts (resumed prior + new) + kept (correct) trajectories
    all_results = prior + results
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "attempts.jsonl", "w") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kept = [r for r in all_results if r.get("correct")]
    with open(out / "trajectories.jsonl", "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = compute_stats(all_results, picks, time.time() - start)
    with open(out / "pilot_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2), flush=True)
    print(f"\nWrote {len(all_results)} attempts ({len(results)} new + {len(prior)} resumed), "
          f"{len(kept)} kept -> {out}", flush=True)


def compute_stats(results, picks, elapsed):
    n = len(results)
    kept = [r for r in results if r.get("correct")]
    invoked = Counter()
    for r in kept:
        for t in r.get("tools_invoked", []):
            invoked[t] += 1
    tool_using = [r for r in kept if r.get("tools_invoked")]
    direct = [r for r in kept if not r.get("tools_invoked")]
    push = [r for r in results if r.get("variant") == "push"]
    push_invoked = [r for r in push if r.get("tools_invoked")]
    return {
        "n_attempts": n,
        "n_correct": len(kept),
        "correct_yield": round(len(kept) / n, 3) if n else 0,
        "kept_tool_using": len(tool_using),
        "kept_direct": len(direct),
        "tool_invocation_counts_in_kept": dict(invoked),
        "push_actual_tool_rate": round(len(push_invoked) / len(push), 3) if push else 0,
        "hints_present_rate_in_kept": round(
            sum(bool(r.get("hints_present")) for r in kept) / len(kept), 3) if kept else 0,
        "fail_reasons": dict(Counter(r.get("fail_reason") for r in results if not r.get("correct"))),
        "by_source": dict(Counter(r.get("source") for r in results)),
        "by_variant": dict(Counter(r.get("variant") for r in results)),
        "elapsed_sec": round(elapsed, 1),
    }


# --- parser self-test (no server) ----------------------------------------
def selftest():
    cases = [
        ("<think>too small, zoom.</think>\n<tool_call>{\"name\": \"image_zoom_in_tool\", "
         "\"arguments\": {\"bbox_2d\": [1,2,3,4]}}",  # closing tag stripped by stop
         ("tool", "image_zoom_in_tool")),
        ("<think>clear enough.</think>\n<answer>B", ("answer", "B")),
        ("<think>compare.</think>\n<tool_call>{\"name\": \"line_drawing_tool\", "
         "\"arguments\": {\"points\": [[1,1],[2,2]]}}</tool_call>", ("tool", "line_drawing_tool")),
        ("<think>no close</think>\n<answer>c</answer>", ("answer", "C")),
        ("<think>bad json.</think>\n<tool_call>{not json}", ("malformed", None)),
        ("just text no tags", ("malformed", None)),
    ]
    for text, expect in cases:
        p = parse_turn(normalize(text))
        assert p[0] == expect[0], f"{text!r} -> {p[0]} != {expect[0]}"
        if expect[0] == "tool":
            assert p[1] == expect[1], f"{text!r} -> {p[1]} != {expect[1]}"
        if expect[0] == "answer":
            assert p[1] == expect[1], f"{text!r} -> {p[1]} != {expect[1]}"
        print(f"  PASS {expect} <- {text[:48]!r}")
    # thoughts fallback: prose before the action (no <think> tags) is captured as the hint
    k, name, args, th = parse_turn(normalize(
        'The plate is small, I will zoom in.\n<tool_call>{"name": "image_zoom_in_tool", '
        '"arguments": {"bbox_2d": [1, 2, 3, 4]}}'))
    assert k == "tool" and name == "image_zoom_in_tool" and args["bbox_2d"] == [1, 2, 3, 4], (k, name, args)
    assert th == "The plate is small, I will zoom in.", repr(th)
    k, letter, th = parse_turn(normalize("It is clearly to the left.\n<answer>B</answer>"))
    assert k == "answer" and letter == "B" and th == "It is clearly to the left.", (k, letter, th)
    print("  PASS thoughts prose-fallback (tool + answer)")
    # build_system has NO literal double-brace (the FORMAT_SPEC bug we fixed)
    assert "{{" not in build_system(640, 480, push=True), "FORMAT_SPEC still has literal {{"
    print("  PASS no literal double-brace in system prompt")
    # Qwen 0-1000 normalized -> displayed pixels
    assert _norm_bbox_to_px([0, 500, 1000, 1000], 200, 400) == [0.0, 200.0, 200.0, 400.0]
    assert _norm_points_to_px([[500, 250], [1000, 1000]], 200, 400) == [[100.0, 100.0], [200.0, 400.0]]
    sys_txt = build_system(640, 480, push=True)
    assert "0-1000" in sys_txt and "display_answers" in sys_txt  # convention + exit tool present
    print("  PASS norm->px conversion + 0-1000 convention in prompt")
    # display_answers parsed as a tool call; letter extracted from its args
    k, name, args, th = parse_turn(normalize(
        '<tool_call>{"name": "display_answers", "arguments": {"answers": ["C"], "reason": "left of window"}}'))
    assert k == "tool" and name == "display_answers" and _answer_letter(args) == "C", (k, name, args)
    print("  PASS display_answers parse + letter extraction")
    # build_system/user smoke
    s = build_system(640, 480, push=True)
    assert "image_zoom_in_tool" in s and "display_answers" in s and "0-1000" in s
    u = build_user_text("Where is the cat?", ["left", "right"], "line")
    assert "A. left" in u and "B. right" in u and "alignment" in u
    print("  PASS build_system/build_user")
    assert route("sat", "spatial") == "line" and route("sat", "count") == "zoom" and route("sat", "other") == "zoom"
    assert route("gqa", "verify/rel") == "direct" and route("gqa", "logical/obj") == "direct" and route("gqa", "compare/attr") == "direct"
    assert route("gqa", "query/rel") == "line" and route("gqa", "query/attr") == "zoom" and route("gqa", "query/global") == "direct"
    assert route("gqa", "choose/rel") == "line" and route("gqa", "choose/global") == "direct" and route("gqa", "choose/attr") == "zoom"
    print("  PASS routing (sat/gqa qtype -> zoom/line/direct)")
    assert "DIRECTLY" in NEUTRAL_LINE and "do not use a tool" in NEUTRAL_LINE
    print("  PASS firmer neutral prompt")
    assert "two to three sentences" in build_system(640, 480, push=True, rich=True)
    assert "one short sentence" in build_system(640, 480, push=True, rich=False)
    print("  PASS rich/concise reason toggle")
    print("\nAll parser self-tests PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="run parser self-test (no server) and exit")
    ap.add_argument("--input", default="data_prep/pool/full_pool.jsonl")
    ap.add_argument("--tool-config", default="configs/vtool_rl_tool_config.yaml")
    ap.add_argument("--out", default="data_prep/coldstart_pilot")
    ap.add_argument("--n", type=int, default=100, help="pilot/smoke sample size (non-sweep mode)")
    ap.add_argument("--sweep", action="store_true", help="routed over-generation over full_pool (frac>0)")
    ap.add_argument("--n-sat-tool", type=int, default=1000)
    ap.add_argument("--n-gqa-tool", type=int, default=500)
    ap.add_argument("--n-gqa-direct", type=int, default=1500)
    ap.add_argument("--reuse-from", default=None,
                    help="comma-sep attempts.jsonl paths whose ids to SKIP (reuse, e.g. the pilot)")
    ap.add_argument("--resume", action="store_true",
                    help="append to existing out/attempts.jsonl and skip its ids")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--server", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default=None, help="served model id; default = query /v1/models")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--max-turns", type=int, default=5,
                    help="hard loop cap; >max-tool-calls so an answer turn always follows")
    ap.add_argument("--max-tool-calls", type=int, default=2)
    ap.add_argument("--main-max-patches", type=int, default=2048)
    ap.add_argument("--rich", action="store_true",
                    help="richer ReVPT-style 2-3 sentence reasons (default: concise 1 sentence)")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
